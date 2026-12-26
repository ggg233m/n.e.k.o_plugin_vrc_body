# -*- coding: utf-8 -*-
r"""G5-v5 独立 Web 测试台（研究用单文件工具）。

一个文件跑起来：标准库 http.server + 内嵌单页 HTML/CSS/JS，零前端构建、零 CDN。
左栏配任务板 / 提示词覆写 / 推理参数 / 采集源 / 输出与安全；
右栏看「真正送进模型的 448x256 画面」、动作叠加、解析结果、性能遥测与 VQA。

依赖边界
--------
* 零 torch / transformers：只用 标准库 + numpy + Pillow + 仓库既有纯 Python 模块；
* 唯一的必需核心是 g5_runtime（G5Runtime / ServerzProcess）；
* 输出桥 g5_output_bridge 与三个实机采集源（openvr / wgc / obs）都是**可选**：
  import 失败、缺依赖或系统拒绝时，只把那一路标记为不可用并给出 reason，
  HTTP 层永远返回合法 JSON，绝不 500。

配置热更新的语义（本文件唯一的隐式契约：history 行为必须可预测）
-------------------------------------------------------------
POST /api/config 大多数参数**就地改 G5Runtime 的属性**，但有一类必须重建对象：

* 软参数 temperature / max_tokens / timeout / top_k / image_format / jpeg_quality /
  yaw_table / pitch_table / forward_scale / vqa_* / hz / send_hold_ms / hmd_rate_hz：
  只改数值，**不动历史、不清前缀缓存**；
* 结构性参数 server_url / history_mode / n_history / max_turns / hist_img /
  append_hist_img / hist_action_mode：改完**强制清空历史**，响应里 history_reset=true
  并给出 reset_reason。理由：这些项都会直接改变下一步 messages 的前缀形状，旧历史
  必然让前缀缓存全废，留着只会让后续每一步都在错的缓存上算 —— 清空比「看起来连续」
  更可预测；
* `cadence_ms`（节拍 200/400）会改 system prompt 文本、yaw/pitch 表与动作码表，
  setattr 改不动 —— 走 `_REBUILD_KEYS` 分支**重建 runtime** 并清历史；重建后会把
  `old_rt.task / custom_objective / custom_system_prompt` 用 `set_task(reset_history=True)`
  原样搬过去并按新节拍重新渲染（2026-12-15 修：此前会静默把任务板清回 GOTO landmark=''）。

任务板（POST /api/task）的历史行为**不在这里重写**，直接沿用 G5Runtime.set_task 的
智能判定：只有渲染后的 system_prompt 逐字节变化才清历史（仅改 rem_dist 不清）。

运行
----
    python research/tools/g5_test_ui.py --host 127.0.0.1 --port 18200 --open

⚠️ 纪律：不留下后台常驻 serverz.exe。ServerzProcess 在进程退出（atexit）时会
taskkill /T /F 连子树一起收；同时会停掉闭环线程并 close 采集源。
"""
from __future__ import annotations

import argparse
import atexit
import base64
import binascii
import inspect
import io
import json
import math
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _entry in (str(_HERE), str(_REPO)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import g5_protocol as G5  # noqa: E402  （纯 numpy + 标准库，无 torch）
import g5_runtime as R  # noqa: E402

try:  # 桥接层由另一个代理并行交付，这里只当可选依赖用
    import g5_output_bridge as _bridge_mod  # noqa: E402
    BRIDGE_IMPORT_ERROR = None
except Exception as _exc:  # noqa: BLE001 - 任何失败都降级成「输出不可用」
    _bridge_mod = None
    BRIDGE_IMPORT_ERROR = "%s: %s" % (type(_exc).__name__, _exc)

POLICY_SIZE = R.POLICY_SIZE
SKILLS = tuple(G5.SKILLS)
HISTORY_MODES = tuple(R.HISTORY_MODES)
HIST_ACTION_MODES = tuple(R.HIST_ACTION_MODES)
X_DECODE_MODES = tuple(R.X_DECODE_MODES)
TABLE_KEYS = (-2, -1, 0, 1, 2)
MAX_LOG = 200
LOG_TAIL = 20
FRAME_JPEG_QUALITY = 88
MAX_UPLOAD_BYTES = 32 * 1024 * 1024

# 各采集源 route -> 需要的 import；缺哪个就只关掉哪一路
_SOURCE_IMPORTS = {
    "openvr": ("openvr", "backend.openvr_mirror"),
    "wgc": ("research.tools.wgc_capture",),
    "obs": ("research.tools.obs_capture",),
}

# ---------------------------------------------------------------- 小工具
class BadRequest(Exception):
    """HTTP 400：调用方给了非法输入（JSON 语法 / 类型 / 取值）。"""

def _now_stamp():
    t = time.time()
    return time.strftime("%H:%M:%S", time.localtime(t)) + ".%03d" % int((t % 1.0) * 1000)

def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)

def _need_dict(payload):
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise BadRequest("body 必须是 JSON 对象")
    return payload

def _as_bool(value, name):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off", ""):
            return False
    raise BadRequest("%s 必须是布尔值" % name)

def _as_float(value, name, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise BadRequest("%s 必须是数字" % name)
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise BadRequest("%s 必须是数字" % name)
    if not math.isfinite(v):
        raise BadRequest("%s 必须是有限数字" % name)
    if lo is not None and v < lo:
        raise BadRequest("%s 不能小于 %g" % (name, lo))
    if hi is not None and v > hi:
        raise BadRequest("%s 不能大于 %g" % (name, hi))
    return v

def _as_int(value, name, lo=None, hi=None):
    v = _as_float(value, name, lo, hi)
    iv = int(round(v))
    if abs(v - iv) > 1e-6:
        raise BadRequest("%s 必须是整数" % name)
    return iv

def _as_str(value, name, allow_empty=True):
    if not isinstance(value, str):
        raise BadRequest("%s 必须是字符串" % name)
    if not allow_empty and not value.strip():
        raise BadRequest("%s 不能为空" % name)
    return value

def _table_dict(value, name):
    """5 档标定表：接受 5 元素列表或 {-2..2: 度} 字典，返回 runtime 要的字典。"""
    if isinstance(value, dict):
        out = {}
        for k in TABLE_KEYS:
            if k in value:
                out[k] = _as_float(value[k], "%s[%d]" % (name, k), -90.0, 90.0)
            elif str(k) in value:
                out[k] = _as_float(value[str(k)], "%s[%d]" % (name, k), -90.0, 90.0)
            else:
                raise BadRequest("%s 缺少档位 %d（需要 -2..2 五档）" % (name, k))
        return out
    if isinstance(value, (list, tuple)):
        if len(value) != 5:
            raise BadRequest("%s 必须是 5 个数字（-2,-1,0,1,2 档）" % name)
        return {k: _as_float(v, "%s[%d]" % (name, k), -90.0, 90.0)
                for k, v in zip(TABLE_KEYS, value)}
    raise BadRequest("%s 必须是 5 个数字的列表或档位字典" % name)

def _try_import(module_name):
    """成功返回 None，失败返回一句 reason（不抛）。"""
    try:
        __import__(module_name)
        return None
    except Exception as exc:  # noqa: BLE001 - 缺依赖 / 系统不支持都算不可用
        return "%s: %s" % (type(exc).__name__, exc)

def source_availability():
    """各采集源当前是否可用 + reason。只 import，不建会话（建会话会占设备）。"""
    out = {}
    for kind, mods in _SOURCE_IMPORTS.items():
        reason = None
        for mod in mods:
            reason = _try_import(mod)
            if reason is not None:
                break
        out[kind] = dict(ok=reason is None, reason=reason)
    out["replay"] = dict(ok=True, reason=None)
    out["upload"] = dict(ok=True, reason=None)
    return out

def _policy_img(rgb):
    """全分辨率 RGB -> 448x256 policy 图（与训练/推理同几何）。"""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("画面必须是 (H, W, 3)，收到 %r" % (arr.shape,))
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    impl = getattr(R, "_to_policy_rgb", None)
    if impl is not None:
        return np.asarray(impl(arr, POLICY_SIZE))
    w, h = POLICY_SIZE
    content_h = min(h, int(round(w * 9 / 16)))
    content_h -= content_h % 2
    top = (h - content_h) // 2
    src_h, src_w = arr.shape[:2]
    crop_w = min(int(round(src_h * 16 / 9)), src_w)
    left = (src_w - crop_w) // 2
    im = Image.fromarray(arr[:, left:left + crop_w]).resize((w, content_h), Image.BILINEAR)
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[top:top + content_h] = np.asarray(im)
    return canvas

def _encode_jpeg(arr, quality=FRAME_JPEG_QUALITY):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(
        buf, format="JPEG", quality=int(quality))
    return buf.getvalue()

_PLACEHOLDER_CACHE = {}

def _placeholder_jpeg():
    """没有帧时给 img 一张确定的占位图（否则浏览器只会显示破图）。"""
    if "img" not in _PLACEHOLDER_CACHE:
        w, h = POLICY_SIZE
        img = Image.new("RGB", (w, h), (12, 14, 20))
        draw = ImageDraw.Draw(img)
        draw.rectangle([(0, 0), (w - 1, h - 1)], outline=(70, 78, 96))
        draw.text((w // 2 - 58, h // 2 - 6), "no frame yet", fill=(150, 158, 175))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        _PLACEHOLDER_CACHE["img"] = buf.getvalue()
    return _PLACEHOLDER_CACHE["img"]

def _decode_upload_payload(payload):
    """body -> RGB ndarray。接受 image / data / base64 字段（原始 base64 或 data URL）。"""
    raw = None
    for key in ("image", "data", "base64", "frame"):
        if key in payload:
            raw = payload[key]
            break
    if raw is None:
        raise BadRequest("缺少 image/data/base64 字段（base64 编码的图片）")
    if not isinstance(raw, str) or not raw.strip():
        raise BadRequest("image 必须是非空的 base64 字符串")
    text = raw.strip()
    if text.startswith("data:"):
        head, sep, tail = text.partition(",")
        if not sep:
            raise BadRequest("data URL 缺少逗号分隔的 base64 段")
        text = tail
    text = "".join(text.split())
    if len(text) > MAX_UPLOAD_BYTES:
        raise BadRequest("图片过大（base64 超过 %d 字节）" % MAX_UPLOAD_BYTES)
    try:
        blob = base64.b64decode(text, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise BadRequest("base64 解码失败: %s" % exc)
    if not blob:
        raise BadRequest("base64 解码为空")
    try:
        with Image.open(io.BytesIO(blob)) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8)
    except Exception as exc:  # noqa: BLE001 - Pillow 各种解码错误统一成 400
        raise BadRequest("不是可解码的图片: %s: %s" % (type(exc).__name__, exc))

# ---------------------------------------------------------------- 采集源
class FrameSource:
    """统一采集源接口：read() 返回 RGB ndarray 或 None；close() 幂等。"""

    kind = "none"
    label = "无"

    def read(self):
        raise NotImplementedError

    def close(self):
        return None

    def status(self):
        return {"kind": self.kind, "label": self.label, "ok": True}

class UploadSource(FrameSource):
    """单张上传图片（内容由 /api/upload 换掉）。"""

    kind = "upload"
    label = "单张图片上传"

    def __init__(self):
        self.frame = None

    def set_frame(self, rgb):
        self.frame = None if rgb is None else np.array(rgb, dtype=np.uint8, copy=True)

    def read(self):
        if self.frame is None:
            return None
        return np.array(self.frame, dtype=np.uint8, copy=True)

    def status(self):
        frame = self.frame
        return {"kind": self.kind, "label": self.label,
                "ok": frame is not None,
                "width": (int(frame.shape[1]) if frame is not None else 0),
                "height": (int(frame.shape[0]) if frame is not None else 0)}

class ReplaySource(FrameSource):
    """离线回放目录：按文件名排序后循环出图。"""

    kind = "replay"
    label = "离线回放目录"
    EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

    def __init__(self, path):
        directory = Path(str(path or "")).expanduser()
        if not directory.is_dir():
            raise RuntimeError("回放目录不存在: %s" % directory)
        files = sorted(p for p in directory.iterdir()
                       if p.is_file() and p.suffix.lower() in self.EXTS)
        if not files:
            raise RuntimeError("回放目录里没有图片文件: %s" % directory)
        self.dir = str(directory)
        self._files = files
        self._index = 0
        self._errors = 0

    def read(self):
        path = self._files[self._index % len(self._files)]
        self._index += 1
        try:
            with Image.open(path) as im:
                return np.array(im.convert("RGB"), dtype=np.uint8)
        except Exception as exc:  # noqa: BLE001
            self._errors += 1
            raise RuntimeError("读取 %s 失败: %s: %s"
                               % (path.name, type(exc).__name__, exc))

    def status(self):
        return {"kind": self.kind, "label": self.label, "ok": True,
                "dir": self.dir, "frames": len(self._files),
                "index": int(self._index), "errors": int(self._errors),
                "current": self._files[(self._index - 1) % len(self._files)].name}

class OpenVrSource(FrameSource):
    """SteamVR 合成器镜像纹理（左眼即玩家视线）。"""

    kind = "openvr"
    label = "SteamVR 镜像纹理"
    SIZE = (1280, 720)

    def __init__(self):
        import openvr  # 缺依赖时这里就抛，交给上层转成不可用 reason
        from backend.openvr_mirror import MirrorEye, create_device, read_stereo
        self._openvr = openvr
        self._read_stereo = read_stereo
        self._eyes = []
        self._system = openvr.init(openvr.VRApplication_Background)
        try:
            self._device, self._context = create_device()
            self._compositor = openvr.VRCompositor()
            for eye in (openvr.Eye_Left, openvr.Eye_Right):
                self._eyes.append(MirrorEye(self._compositor, self._device,
                                            self._context, eye))
        except Exception:
            self._release_eyes()
            try:
                openvr.shutdown()
            except Exception:
                pass
            raise

    def _release_eyes(self):
        for eye in self._eyes:
            try:
                eye.close()
            except Exception:
                pass
        self._eyes = []

    def read(self):
        left, _right = self._read_stereo(self._eyes[0], self._eyes[1], self.SIZE)
        if left is None:
            raise RuntimeError("合成器 Map 失败（SteamVR 可能没在出图）")
        return np.asarray(left)

    def close(self):
        self._release_eyes()
        try:
            self._openvr.shutdown()
        except Exception:
            pass

    def status(self):
        return {"kind": self.kind, "label": self.label, "ok": True,
                "size": list(self.SIZE)}

def _resolve_hwnd(target=""):
    """path 字段 -> 窗口句柄：纯数字当 hwnd；否则按标题片段找（VRChat 优先）。"""
    text = str(target or "").strip()
    if text.isdigit():
        return int(text)
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        found = []
        template = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _callback(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value
            if not text or text.lower() in title.lower():
                found.append((int(hwnd), title))
            return True

        user32.EnumWindows(template(_callback), 0)
        if not found:
            return 0
        for hwnd, title in found:
            if "vrchat" in title.lower():
                return hwnd
        return found[0][0]
    except Exception:  # noqa: BLE001 - 非 Windows 或 API 变化都只是找不到窗口
        return 0

class WgcSource(FrameSource):
    """Windows.Graphics.Capture：按窗口抓，被遮挡也有效（最小化除外）。"""

    kind = "wgc"
    label = "Windows 图形捕获"

    def __init__(self, target=""):
        from research.tools.wgc_capture import WgcSession, wgc_supported
        if not wgc_supported():
            raise RuntimeError("Windows.Graphics.Capture 在本机不受支持")
        hwnd = _resolve_hwnd(target)
        if not hwnd:
            raise RuntimeError("找不到窗口：%r（path 填 hwnd 数字或窗口标题片段）"
                               % (target,))
        self.hwnd = int(hwnd)
        self._session = WgcSession(int(hwnd), capture_cursor=False)

    def read(self):
        frame = self._session.read()
        if frame is None:
            raise RuntimeError("WGC 回读为空（窗口可能已最小化）")
        return np.asarray(frame)

    def close(self):
        try:
            self._session.close()
        except Exception:
            pass

    def status(self):
        return {"kind": self.kind, "label": self.label, "ok": True,
                "hwnd": int(self.hwnd)}

class ObsSource(FrameSource):
    """OBS 虚拟摄像头（OpenCV 采集，最新帧交接）。"""

    kind = "obs"
    label = "OBS 虚拟摄像头"

    def __init__(self, target=""):
        from research.tools.obs_capture import ObsVirtualCameraFrameSource
        text = str(target or "").strip()
        index = int(text) if text.lstrip("-").isdigit() else -1
        self._source = ObsVirtualCameraFrameSource(camera_index=index)

    def read(self):
        frame = self._source.read()
        if frame is None:
            info = dict(self._source.status() or {})
            raise RuntimeError("OBS 虚拟摄像头没有帧（%s）"
                               % (info.get("last_error") or "未连接"))
        return np.asarray(frame)

    def close(self):
        try:
            self._source.close()
        except Exception:
            pass

    def status(self):
        base = {"kind": self.kind, "label": self.label, "ok": True}
        try:
            base["transport"] = self._source.status()
        except Exception:
            pass
        return base

def build_source(kind, path=""):
    kind = str(kind or "").strip().lower()
    if kind == "openvr":
        return OpenVrSource()
    if kind == "wgc":
        return WgcSource(path)
    if kind == "obs":
        return ObsSource(path)
    if kind == "replay":
        return ReplaySource(path)
    if kind == "upload":
        return UploadSource()
    raise RuntimeError("未知采集源: %r（可选 openvr/wgc/obs/replay/upload）" % (kind,))

# ---------------------------------------------------------------- 输出桥兜底
class RecordOnlyBridge:
    """g5_output_bridge 不可用时的替身：接口齐全、只记录、永不真发。

    它存在的意义是让 UI 在桥接层还没交付 / 导入失败时**仍然能走完整条链路**，
    同时把「本该发出去的 action」原样显示出来（dry_run 语义）。
    """

    available = False

    def __init__(self, reason, **kwargs):
        self.reason = str(reason)
        self.kwargs = dict(kwargs)
        self.sent = 0
        self.last_action = None
        self.last_error = self.reason
        self._lock = threading.Lock()

    def send(self, action, hold_ms=200):
        with self._lock:
            self.sent += 1
            self.last_action = dict(action or {})
        return {"ok": False, "dry_run": True, "sent": False,
                "error": self.reason, "mocked": True}

    def emergency_stop(self):
        return {"ok": False, "error": self.reason, "mocked": True}

    def reset_pitch(self):
        return {"ok": False, "error": self.reason, "mocked": True}

    def set_dry_run(self, flag):
        return {"ok": False, "dry_run": True, "error": self.reason, "mocked": True}

    def resume(self):
        return {"ok": False, "error": self.reason, "mocked": True}

    def status(self):
        return {"available": False, "mode": "record-only", "dry_run": True,
                "sent": int(self.sent), "last_error": self.last_error,
                "reason": self.reason}

    def close(self):
        return None

def make_bridge(cfg):
    """按配置构造 OutputBridge；任何异常都降级成 RecordOnlyBridge。"""
    if _bridge_mod is None:
        reason = "g5_output_bridge 不可用: %s" % (BRIDGE_IMPORT_ERROR,)
        return RecordOnlyBridge(reason, mode=cfg["bridge_mode"]), reason

    core = {
        "mode": str(cfg["bridge_mode"]),
        "dry_run": bool(cfg["dry_run"]),
        "watchdog_timeout_s": float(cfg["watchdog_timeout_s"]),
        "watchdog_max_errors": int(cfg["watchdog_max_errors"]),
        "log_size": int(cfg["bridge_log_size"]),
    }
    # sink 关键字按 OutputBridge 的实际签名挑（direct -> DirectHmdOscSink，
    # backend -> BackendHttpSink），对不上的键不传，绝不猜。
    sink = {
        "hmd_host": "127.0.0.1",
        "hmd_port": int(cfg["hmd_port"]),
        "osc_host": str(cfg["osc_target"]),
        "osc_port": int(cfg["osc_port"]),
        "base_url": str(cfg["backend_url"]),
        # 2026-12-15 修：HMD 后台重发线程的频率是**独立**于推理循环的物理量。
        # 旧代码把推理帧率 cfg["hz"]（默认 4 Hz）当 rate_hz 传给 DirectHmdOscSink，
        # 于是 400ms 平滑插值只分到 ~1.6~2.5 个采样点，且空档里保留的是上一帧被
        # 别的发送端改过的姿态 -> 头被顶回去。
        #   * 推理 Hz（cfg["hz"]）    = 「多久决策一次」
        #   * HMD rate_hz（hmd_rate_hz）= 「多久把当前插值角推给驱动一次」
        # 两者必须彻底解耦；hmd_rate_hz 默认 60.0，范围 10~120。
        "rate_hz": float(cfg.get("hmd_rate_hz") or 60.0),
        # v7：让 HMD 在一拍内线性插值到位，避免 2.5Hz 下"跳一下再静止"的抽搐。
        # ⚠️ 只有 DirectHmdOscSink 接受 smooth_ms；BackendHttpSink 没有，
        # 故交给下面的签名过滤（sink 里多出的键不会被传）。
        "smooth_ms": float(cfg.get("cadence_ms") or 200),
    }
    # 只有 direct 模式才把 smooth_ms 递进去（backend sink 没有该参数）
    if str(cfg["bridge_mode"]) != "direct":
        sink.pop("smooth_ms", None)
    kwargs = dict(core)
    # ⚠️ OutputBridge 签名是 (*, mode, dry_run, ..., **sink_kwargs)，含 VAR_KEYWORD。
    # 旧逻辑「accepts_any 就一个 sink 键都不传」会让 hmd_port/rate_hz/smooth_ms 全部丢失。
    # 改为按**实际 sink 类**（direct -> DirectHmdOscSink / backend -> BackendHttpSink）
    # 的签名挑键，挑不到的丢弃，绝不猜。
    try:
        sink_cls = (_bridge_mod.DirectHmdOscSink
                    if str(cfg["bridge_mode"]) == "direct"
                    else _bridge_mod.BackendHttpSink)
        sink_names = set(inspect.signature(sink_cls).parameters)
        kwargs.update({k: v for k, v in sink.items() if k in sink_names})
    except (AttributeError, TypeError, ValueError):
        kwargs.update(sink)
    for attempt in (1, 2):
        try:
            return _bridge_mod.OutputBridge(**kwargs), None
        except TypeError:
            if attempt == 2:
                break
            # 签名对不上就退到只传 core（core 是接口约定里写死的部分）
            kwargs = dict(core)
        except Exception as exc:  # noqa: BLE001
            reason = "OutputBridge 构造失败: %s: %s" % (type(exc).__name__, exc)
            return RecordOnlyBridge(reason, **core), reason
    reason = "OutputBridge 的构造签名与约定不符（mode/dry_run/watchdog_*/log_size）"
    return RecordOnlyBridge(reason, **core), reason

# ---------------------------------------------------------------- 应用状态
DEFAULT_CONFIG = {
    "server_url": "http://127.0.0.1:18100",
    "history_mode": "batch_evict",
    # 2026-12-15（G6）严格 3+3 最高 6 帧循环：
    #   n_history=3 历史 + hist_img=3 历史图 + 当前帧 = 4~6 帧，max_turns=6 恰好封顶。
    #   max_turns 必须 > n_history（batch_evict 的硬约束），6 = 3+3 是紧的上界。
    #   Qwen3.5 DeltaNet 的批量淘汰重算仍在 ~245 ms 内（远低于 400 ms 块节拍）。
    #   用户随时可以在 UI 改成更大窗口 / append_only / stateless。
    "n_history": 3,
    "max_turns": 6,
    "hist_img": 3,
    # 历史动作三档：auto（一律 NOOP，含 LOOK_AT）/ noop（一律 NOOP）/ real（一律真实，仅对照）
    "hist_action_mode": "auto",
    "append_hist_img": True,
    "temperature": 0.0,
    "max_tokens": 160,
    # 室内前进速度倍率（2026-12-15）。W=6 -> forward_axis=1.0 时 VRChat 满轴
    # 2.67~4 m/s，400ms 一拍冲 1.1+ 米、室内一步怼墙；0.55 对齐
    # backend/navigator.py:111 的实机校准值（"navigator 默认 forward 0.55"）。
    # **软参数**：只乘 forward_axis，不清历史、不影响 stop 判定。
    "forward_scale": 0.55,
    # X 转向解码 + 左转先验校准 + 大转原地降速（2026-12-16，全为软参数、不清历史）：
    #   * x_decode_mode="map5"：条件触发式精确 5-bin 联合概率解码（消 BPE '>' 72.2% 池化右偏）；
    #   * neg_x_bias=0.23：补偿镜像实测中位 +0.23 nats 残余偏置（-265: 0:12 -> 6:5，对称度 83.3%）；
    #   * hard_turn_forward_scale=0.0：|x5|==2 (±24°/±12° 大幅扫视) 时原地转正再走，防画圈撞墙。
    "x_decode_mode": "map5",
    "neg_x_bias": float(R.DEFAULT_NEG_X_BIAS),
    "hard_turn_forward_scale": 0.0,
    "image_format": "jpeg",
    "jpeg_quality": 92,
    "timeout": 15.0,
    "top_k": 40,
    # v7：节拍 200/400ms。400 时 runtime 自动切 V7_YAW/PITCH_TABLE 与 v7 prompt，
    # 这里给表只是让 UI 首屏显示与节拍一致（用户可再手改）。
    "cadence_ms": 200,
    "yaw_table": dict(R.DEFAULT_YAW_TABLE),
    "pitch_table": dict(R.DEFAULT_PITCH_TABLE),
    "pitch_deadband_deg": float(R.DEFAULT_PITCH_DEADBAND_DEG),
    "pitch_soft_limit_deg": float(R.DEFAULT_PITCH_SOFT_LIMIT_DEG),
    # VQA 通道独立采样参数（与动作通道解耦，见 g5_runtime.ask_vqa）
    "vqa_temperature": 0.0,
    "vqa_presence_penalty": 1.0,
    "vqa_repeat_penalty": 1.1,
    "vqa_top_p": 0.8,
    "vqa_top_k": 20,
    # UI 侧
    "hz": 4.0,
    # 280 ms 覆盖 ~245 ms 的淘汰尖峰，移动衔接不卡顿（200 ms 会在淘汰那一拍掉速）
    "send_hold_ms": 280,
    # 输出桥
    "dry_run": True,
    "bridge_mode": "direct",
    "hmd_port": 39570,
    "osc_target": "127.0.0.1",
    "osc_port": 9000,
    "backend_url": "http://127.0.0.1:48912",
    "watchdog_timeout_s": 1.0,
    "watchdog_max_errors": 5,
    "bridge_log_size": 200,
    # HMD 后台重发线程的频率（与推理 hz 彻底解耦，见 make_bridge 注释）。
    # 60 是驱动期望的合成帧节奏：低于它，400ms 插值只剩几个采样点，
    # 空档里驱动保留的姿态还可能被别的发送端（探针、AnyaDance UI）改掉。
    "hmd_rate_hz": 60.0,
}

# 改了就要重建 bridge 的键（其余就地 setattr）
_BRIDGE_KEYS = ("bridge_mode", "hmd_port", "osc_target", "osc_port", "backend_url",
                "watchdog_timeout_s", "watchdog_max_errors", "bridge_log_size",
                "hmd_rate_hz")
# 改了就必须清历史的 runtime 键（会改变 messages 前缀形状）
# `hist_action_mode` 也在这里：它决定历史 assistant 轮写 NOOP 还是真实动作，
# 属于**已写入轮次的内容**。中途切换会让已有历史的动作语义与新模式不一致（前缀虽
# 逐字节稳定，但语义混杂），且无法回头重写已冻结的记录，所以按结构性参数处理。
_STRUCT_KEYS = ("server_url", "history_mode", "n_history", "max_turns",
                "hist_img", "append_hist_img", "hist_action_mode")
# cadence_ms 会改 system prompt 文本（200ms/33ms <-> 400ms/66ms）与 v7 目标改写，
# 属于"已写入轮次的内容"变化，必须清历史，故单独走结构性重建。
_REBUILD_KEYS = ("cadence_ms",)
# 纯软参数：只影响下一次 VQA 请求，**绝不**清动作历史。
_VQA_SOFT_KEYS = ("vqa_temperature", "vqa_presence_penalty", "vqa_repeat_penalty",
                  "vqa_top_p", "vqa_top_k")

class App:
    """全部可变状态都挂在这里，一把 RLock 罩住 runtime / bridge / source / log。"""

    def __init__(self, *, server_url=None, log_path=None):
        self._lock = threading.RLock()
        self._cfg = json.loads(json.dumps(DEFAULT_CONFIG))
        if server_url:
            self._cfg["server_url"] = str(server_url)
        self._bridge = None
        self._bridge_reason = None
        self._source = UploadSource()
        self._source_info = {"kind": "upload", "label": self._source.label,
                             "path": "", "error": None, "switched_at": _now_stamp()}
        self._cur_policy = None
        self._cur_size = (0, 0)
        self._frame_stamp = 0.0
        self._rt = None
        self._serverz = None
        self._serverz_log = log_path
        self._log = deque(maxlen=MAX_LOG)
        self._last_action = None
        self._last_step = None
        self._loop_thread = None
        self._loop_stop = threading.Event()
        self._loop_errors = 0
        self._loop_steps = 0
        self._loop_started_at = None
        self._warmup = {}
        self._sources = source_availability()
        self._rt = self._make_runtime()
        self._bridge, self._bridge_reason = make_bridge(self._cfg)

    # ------------------------------------------------------------ 构造 / 关闭
    def _make_runtime(self):
        cfg = self._cfg
        return R.G5Runtime(
            server_url=cfg["server_url"],
            history_mode=cfg["history_mode"],
            n_history=int(cfg["n_history"]),
            max_turns=int(cfg["max_turns"]),
            hist_img=int(cfg["hist_img"]),
            hist_action_mode=str(cfg["hist_action_mode"]),
            append_hist_img=bool(cfg["append_hist_img"]),
            temperature=float(cfg["temperature"]),
            max_tokens=int(cfg["max_tokens"]),
            image_format=str(cfg["image_format"]),
            jpeg_quality=int(cfg["jpeg_quality"]),
            timeout=float(cfg["timeout"]),
            top_k=int(cfg["top_k"]),
            cadence_ms=int(cfg["cadence_ms"]),
            yaw_table={int(k): float(v) for k, v in cfg["yaw_table"].items()},
            pitch_table={int(k): float(v) for k, v in cfg["pitch_table"].items()},
            pitch_deadband_deg=float(cfg["pitch_deadband_deg"]),
            pitch_soft_limit_deg=float(cfg["pitch_soft_limit_deg"]),
            vqa_temperature=float(cfg["vqa_temperature"]),
            vqa_presence_penalty=float(cfg["vqa_presence_penalty"]),
            vqa_repeat_penalty=float(cfg["vqa_repeat_penalty"]),
            vqa_top_p=float(cfg["vqa_top_p"]),
            vqa_top_k=int(cfg["vqa_top_k"]),
            forward_scale=float(cfg.get("forward_scale", 1.0)),
            x_decode_mode=str(cfg.get("x_decode_mode", "greedy")),
            neg_x_bias=float(cfg.get("neg_x_bias", 0.0)),
            hard_turn_forward_scale=float(cfg.get("hard_turn_forward_scale", 1.0)),
        )

    def shutdown(self):
        """停闭环线程 -> 关采集源 -> 关桥 -> 收 serverz 进程。幂等。"""
        try:
            self.loop_stop()
        except Exception:  # noqa: BLE001
            pass
        with self._lock:
            bridge, self._bridge = self._bridge, None
            source, self._source = self._source, None
            serverz, self._serverz = self._serverz, None
        for obj, name in ((bridge, "bridge"), (source, "source"), (serverz, "serverz")):
            if obj is None:
                continue
            try:
                closer = getattr(obj, "stop", None) or getattr(obj, "close", None)
                if closer is not None:
                    closer()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------ 配置
    def config(self):
        """配置快照。标定表**保持 int 键**（JSON 里会变成字符串，但内存里必须是 int，
        否则 lookups 会全部 miss、yaw/pitch 静默变 0）。"""
        with self._lock:
            cfg = json.loads(json.dumps(self._cfg))
            yaw = {int(k): float(v) for k, v in self._cfg["yaw_table"].items()}
            pitch = {int(k): float(v) for k, v in self._cfg["pitch_table"].items()}
            cfg["yaw_table"] = {str(k): v for k, v in yaw.items()}
            cfg["pitch_table"] = {str(k): v for k, v in pitch.items()}
            cfg["yaw_table_list"] = [yaw[k] for k in TABLE_KEYS]
            cfg["pitch_table_list"] = [pitch[k] for k in TABLE_KEYS]
            return cfg

    def update_config(self, payload):
        """两遍式配置更新：先**全部校验**，再统一落地。

        为什么要两遍：单遍「边解析边写」在一次请求里包含互相约束的字段时（例如
        n_history=6 与 max_turns=8 同时给，字典序上 n_history 先到）会因为读到旧值而
        误报 400，而且中途抛错会留下改了一半的状态。这里先构 pending，全部通过才 apply。

        落地分三类（见模块 docstring 的契约）：
          * 软参数：只改数值，历史与前缀缓存不动；
          * 结构性参数：改完**强制清空历史**（会改变 messages 前缀形状）；
          * 输出桥参数：按新配置**重建** OutputBridge（旧的就地 close）。
        """
        payload = _need_dict(payload)
        pending = {}
        skipped = []
        bridge_changed = False
        with self._lock:
            cfg = self._cfg
            # ---------------- 第一遍：校验 + 收集 ----------------
            for key, value in payload.items():
                if key in ("hz", "temperature", "timeout", "pitch_deadband_deg",
                           "pitch_soft_limit_deg", "forward_scale",
                           "neg_x_bias", "hard_turn_forward_scale"):
                    hi = {"hz": 30.0, "temperature": 2.0, "timeout": 600.0,
                          "pitch_deadband_deg": 20.0, "pitch_soft_limit_deg": 89.0,
                          "forward_scale": 1.0,
                          "neg_x_bias": 2.0,
                          "hard_turn_forward_scale": 1.0}[key]
                    lo = {"hz": 0.2, "temperature": 0.0, "timeout": 1.0,
                          "pitch_deadband_deg": 0.0, "pitch_soft_limit_deg": 0.0,
                          "forward_scale": 0.1,
                          "neg_x_bias": -2.0,
                          "hard_turn_forward_scale": 0.0}[key]
                    pending[key] = _as_float(value, key, lo, hi)
                elif key == "x_decode_mode":
                    v = _as_str(value, key, allow_empty=False).strip().lower()
                    if v not in X_DECODE_MODES:
                        raise BadRequest("x_decode_mode 必须是 %s 之一" % (X_DECODE_MODES,))
                    pending[key] = v
                elif key in ("max_tokens", "top_k", "jpeg_quality", "send_hold_ms"):
                    lo, hi = {"max_tokens": (1, 4096), "top_k": (1, 1000),
                              "jpeg_quality": (30, 100), "send_hold_ms": (0, 5000)}[key]
                    pending[key] = _as_int(value, key, lo, hi)
                elif key == "cadence_ms":
                    v = _as_int(value, key, 200, 400)
                    if v not in (200, 400):
                        raise BadRequest("cadence_ms 只能是 200 或 400")
                    pending[key] = v
                elif key == "image_format":
                    v = _as_str(value, key).strip().lower()
                    if v not in ("jpeg", "png"):
                        raise BadRequest("image_format 只能是 jpeg 或 png")
                    pending[key] = v
                elif key in ("yaw_table", "pitch_table"):
                    pending[key] = _table_dict(value, key)
                elif key == "server_url":
                    v = _as_str(value, key, allow_empty=False).strip().rstrip("/")
                    if not (v.startswith("http://") or v.startswith("https://")):
                        raise BadRequest("server_url 必须以 http:// 或 https:// 开头")
                    pending[key] = v
                elif key == "history_mode":
                    v = _as_str(value, key).strip()
                    if v not in HISTORY_MODES:
                        raise BadRequest("history_mode 必须是 %s 之一" % (HISTORY_MODES,))
                    pending[key] = v
                elif key == "n_history":
                    pending[key] = _as_int(value, key, 0, 64)
                elif key == "max_turns":
                    pending[key] = _as_int(value, key, 1, 256)
                elif key == "hist_img":
                    pending[key] = _as_int(value, key, -1, 64)
                elif key == "append_hist_img":
                    pending[key] = _as_bool(value, key)
                elif key == "hist_action_mode":
                    v = _as_str(value, key, allow_empty=False).strip().lower()
                    if v not in HIST_ACTION_MODES:
                        raise BadRequest("hist_action_mode 必须是 %s 之一" % (HIST_ACTION_MODES,))
                    pending[key] = v
                elif key in _VQA_SOFT_KEYS:
                    # VQA 采样软参数：只影响下一次 ask_vqa，**不**清动作历史。
                    if key == "vqa_top_k":
                        pending[key] = _as_int(value, key, 1, 1000)
                    else:
                        lo, hi = {"vqa_temperature": (0.0, 2.0),
                                  "vqa_presence_penalty": (-2.0, 2.0),
                                  "vqa_repeat_penalty": (0.0, 2.0),
                                  "vqa_top_p": (0.0, 1.0)}[key]
                        pending[key] = _as_float(value, key, lo, hi)
                elif key == "dry_run":
                    pending[key] = _as_bool(value, key)
                elif key in _BRIDGE_KEYS:
                    if key == "bridge_mode":
                        v = _as_str(value, key).strip().lower()
                        if v not in ("direct", "backend"):
                            raise BadRequest("bridge_mode 只能是 direct 或 backend")
                    elif key in ("hmd_port", "osc_port"):
                        v = _as_int(value, key, 1, 65535)
                    elif key in ("osc_target", "backend_url"):
                        v = _as_str(value, key, allow_empty=False).strip().rstrip("/")
                        if key == "backend_url" and not (
                                v.startswith("http://") or v.startswith("https://")):
                            raise BadRequest("backend_url 必须以 http:// 或 https:// 开头")
                    elif key == "watchdog_max_errors":
                        v = _as_int(value, key, 1, 1000)
                    elif key == "bridge_log_size":
                        v = _as_int(value, key, 10, 10000)
                    elif key == "hmd_rate_hz":
                        # 硬件重发频率：10~120 Hz（低于 10 还不如不跑线程）
                        v = _as_float(value, key, 10.0, 120.0)
                    else:
                        v = _as_float(value, key, 0.05, 60.0)
                    pending[key] = v
                    bridge_changed = True
                else:
                    skipped.append(key)

            # 组合约束：合并后的**最终值**上判定，而不是逐字段看旧值
            merged_mode = pending.get("history_mode", cfg["history_mode"])
            merged_n = pending.get("n_history", int(cfg["n_history"]))
            merged_turns = pending.get("max_turns", int(cfg["max_turns"]))
            if merged_mode == "batch_evict" and merged_turns <= merged_n:
                raise BadRequest("batch_evict 要求 max_turns (%d) > n_history (%d)"
                                 % (merged_turns, merged_n))

            # ---------------- 第二遍：落地 ----------------
            applied = {}
            struct_changed = []
            for key, v in pending.items():
                cfg[key] = v
                applied[key] = ([float(v[k]) for k in TABLE_KEYS]
                                if isinstance(v, dict) else v)
                if key in ("yaw_table", "pitch_table"):
                    setattr(self._rt, key, dict(v))
                elif key in ("hz", "send_hold_ms", "dry_run", "bridge_mode",
                             "hmd_port", "osc_port", "osc_target", "backend_url",
                             "watchdog_timeout_s", "watchdog_max_errors",
                             "bridge_log_size", "hmd_rate_hz"):
                    pass  # 只进 cfg：由闭环线程 / bridge 自己读
                elif key == "server_url":
                    self._rt.server_url = v
                    host, port, scheme, base = G5_urllib_parse(v)
                    self._rt._host = host
                    self._rt._port = port
                    self._rt._scheme = scheme
                    self._rt._base_path = base
                    # 连接键变了，旧 keep-alive 连接必须丢，否则会对着老地址说话
                    try:
                        self._rt._close_conn()
                    except Exception:  # noqa: BLE001
                        pass
                    struct_changed.append(key)
                elif key in _STRUCT_KEYS:
                    setattr(self._rt, key, v)
                    struct_changed.append(key)
                elif key in _REBUILD_KEYS:
                    # 节拍变了：表/prompt/编码全换，最稳的是重建 runtime（历史随之清空）
                    struct_changed.append(key)
                else:
                    setattr(self._rt, key, v)

            # 节拍变了：重建 runtime（cadence 决定表/prompt/编码，setattr 改不动）
            if any(k in _REBUILD_KEYS for k in pending):
                old_rt = self._rt
                self._rt = self._make_runtime()
                # ⚠️ 2026-12-15 修：重建后必须把**任务板与自定义提示词**原样搬过来。
                # G5Runtime 构造出来的默认任务板是 GOTO landmark=""，直接丢会导致
                # 「已设好 GOTO 灯柱 -> 切 400ms 节拍 -> 地标无声变空」。
                # 用 set_task(reset_history=True) 让它按**新 cadence_ms** 重新渲染
                # system prompt（200ms/33ms <-> 400ms/66ms 的节拍文本与 v7 目标改写
                # 都发生在 build_system_prompt 里，不是 copy 旧 _sys_prompt）。
                try:
                    self._rt.set_task(
                        old_rt.task,
                        custom_objective=old_rt.custom_objective,
                        custom_system_prompt=old_rt.custom_system_prompt,
                        reset_history=True,
                    )
                except Exception:  # noqa: BLE001 - 任务板恢复失败不能把配置更新整条打崩
                    pass
                try:
                    old_rt.close()
                except Exception:  # noqa: BLE001
                    pass
                # 节拍变了，bridge 的保持时长与平滑也要跟着变
                bridge_changed = True

            if "dry_run" in pending and self._bridge is not None:
                try:
                    self._bridge.set_dry_run(bool(pending["dry_run"]))
                except Exception as exc:  # noqa: BLE001
                    self._bridge_reason = "%s: %s" % (type(exc).__name__, exc)

            if bridge_changed:
                old_bridge = self._bridge
                self._bridge, self._bridge_reason = make_bridge(cfg)
                if old_bridge is not None:
                    try:
                        old_bridge.close()
                    except Exception:  # noqa: BLE001
                        pass

            history_reset = False
            if struct_changed:
                self._rt.reset_history()
                history_reset = True
            out = {
                "ok": True,
                "applied": applied,
                "skipped": skipped,
                "structural_keys": struct_changed,
                "history_reset": history_reset,
                "history_len": len(self._rt.hist),
                "config": self.config(),
            }
            if struct_changed:
                out["reset_reason"] = (", ".join(sorted(set(struct_changed)))
                                       + " 会改变 messages 前缀形状，旧历史已清空")
            return out


    # ------------------------------------------------------------ 任务板 / 提示词
    def _task_from_payload(self, payload):
        task_now = self._rt.task
        skill = payload.get("skill", None)
        if skill is None:
            skill = task_now.skill
        else:
            skill = _as_str(skill, "skill").strip().upper()
            if skill not in SKILLS:
                raise BadRequest("skill 必须是 %s 之一" % (SKILLS,))
        landmark = payload.get("landmark", None)
        if landmark is None:
            landmark = task_now.landmark
        else:
            landmark = _as_str(landmark, "landmark")
        side = payload.get("side", None)
        if side is None:
            side = task_now.side
        else:
            side = _as_str(side, "side").strip().lower()
            if side not in ("", "left", "right"):
                raise BadRequest('side 只能是 "" / left / right')
        if "rem_dist" in payload:
            raw = payload["rem_dist"]
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                rem_dist = None
            else:
                rem_dist = _as_float(raw, "rem_dist", 0.0, 10000.0)
        else:
            rem_dist = task_now.rem_dist
        return G5.Task(skill=skill, landmark=landmark, side=side, rem_dist=rem_dist)

    def _custom_from_payload(self, payload, *, for_preview):
        """custom_objective / custom_system_prompt 的取值语义（与 set_task 一致）。

        * 字段缺席 -> None（set_task 语义 = 保持现状；预览语义 = 沿用当前值）
        * 空串 ""  -> 恢复默认（清除覆写）
        """
        out = {"custom_objective": None, "custom_system_prompt": None}
        for key in out:
            if key in payload:
                value = payload[key]
                if value is None:
                    out[key] = None
                else:
                    out[key] = _as_str(value, key)
        return out

    def set_task(self, payload):
        payload = _need_dict(payload)
        with self._lock:
            task = self._task_from_payload(payload)
            custom = self._custom_from_payload(payload, for_preview=False)
            if "reset_history" in payload and payload["reset_history"] is not None:
                reset_history = _as_bool(payload["reset_history"], "reset_history")
            else:
                reset_history = None
            res = self._rt.set_task(
                task,
                custom_objective=custom["custom_objective"],
                custom_system_prompt=custom["custom_system_prompt"],
                reset_history=reset_history,
            )
            res["preview"] = self._rt.preview_prompt()
            res["history_len"] = len(self._rt.hist)
            return res

    def preview(self, payload):
        """不落地的渲染：临时 Task + 当前覆写（可被 body 覆盖）+ build_system_prompt。"""
        payload = _need_dict(payload)
        with self._lock:
            task = self._task_from_payload(payload)
            custom = self._custom_from_payload(payload, for_preview=True)
            objective = (custom["custom_objective"] if custom["custom_objective"] is not None
                         else self._rt.custom_objective)
            system_override = (custom["custom_system_prompt"]
                               if custom["custom_system_prompt"] is not None
                               else self._rt.custom_system_prompt)
            objective = (str(objective).strip() or None) if objective else None
            system_override = (str(system_override) or None) if system_override else None
            try:
                system_prompt = R.build_system_prompt(
                    task, custom_objective=objective,
                    custom_system_prompt=system_override)
            except Exception as exc:  # noqa: BLE001 - 官方模板缺文件等
                raise BadRequest("渲染 system prompt 失败: %s: %s"
                                 % (type(exc).__name__, exc))
            return {
                "ok": True,
                "system_prompt": system_prompt,
                "user_text": G5.user_text_for(task),
                "task": {"skill": task.skill, "landmark": task.landmark,
                         "side": task.side, "rem_dist": task.rem_dist},
                "custom_objective": objective,
                "custom_system_prompt": system_override,
                "active_system_prompt": self._rt._sys_prompt,
                "differs_from_active": bool(system_prompt != self._rt._sys_prompt),
                "history_len": len(self._rt.hist),
            }

    def reset_history(self):
        with self._lock:
            self._rt.reset_history()
            return {"ok": True, "history_len": len(self._rt.hist),
                    "resets": int(self._rt.n_resets)}

    # ------------------------------------------------------------ 采集源
    def set_source(self, payload):
        payload = _need_dict(payload)
        kind = _as_str(payload.get("kind", "upload"), "kind").strip().lower()
        path = payload.get("path", "")
        if path is None:
            path = ""
        path = _as_str(path, "path")
        with self._lock:
            old = self._source
            try:
                new_source = build_source(kind, path)
            except Exception as exc:  # noqa: BLE001 - 依赖缺失 / 窗口找不到都只是不可用
                reason = "%s: %s" % (type(exc).__name__, exc)
                self._source_info["error"] = reason
                self._sources = source_availability()
                return {"ok": False, "error": reason, "kind": kind,
                        "source": self._source_status()}
            self._source = new_source
            self._source_info = {"kind": new_source.kind, "label": new_source.label,
                                 "path": path, "error": None,
                                 "switched_at": _now_stamp()}
            if old is not None and old is not new_source:
                try:
                    old.close()
                except Exception:  # noqa: BLE001
                    pass
            return {"ok": True, "kind": new_source.kind,
                    "source": self._source_status()}

    def _source_status(self):
        src = self._source
        info = dict(self._source_info)
        if src is None:
            info.update({"ok": False, "error": info.get("error") or "采集源已关闭"})
            return info
        try:
            info.update(dict(src.status() or {}))
        except Exception as exc:  # noqa: BLE001
            info["status_error"] = "%s: %s" % (type(exc).__name__, exc)
        info["frame_age_ms"] = (None if not self._frame_stamp else
                                round((time.time() - self._frame_stamp) * 1000.0, 1))
        info["frame_size"] = list(self._cur_size)
        return info

    def _grab_locked(self):
        """抓一帧 -> policy 图。返回 (policy_img, error)。调用方必须持锁。"""
        src = self._source
        if src is None:
            return None, "采集源已关闭"
        try:
            rgb = src.read()
        except Exception as exc:  # noqa: BLE001
            return None, "%s: %s" % (type(exc).__name__, exc)
        if rgb is None:
            return None, "采集源没有返回画面（kind=%s）" % (getattr(src, "kind", "?"),)
        arr = np.asarray(rgb)
        try:
            policy = _policy_img(arr)
        except Exception as exc:  # noqa: BLE001
            return None, "画面转 policy 尺寸失败: %s: %s" % (type(exc).__name__, exc)
        self._cur_policy = policy
        self._cur_size = (int(arr.shape[1]), int(arr.shape[0]))
        self._frame_stamp = time.time()
        return policy, None

    def grab_frame(self):
        with self._lock:
            policy, error = self._grab_locked()
            out = {"ok": error is None, "error": error,
                   "width": self._cur_size[0], "height": self._cur_size[1],
                   "policy_width": POLICY_SIZE[0], "policy_height": POLICY_SIZE[1],
                   "source": self._source_info.get("kind"),
                   "age_ms": (None if not self._frame_stamp else
                              round((time.time() - self._frame_stamp) * 1000.0, 1))}
            if not out["ok"] and self._cur_policy is not None:
                out["cached"] = True
            return out

    def set_upload(self, payload):
        rgb = _decode_upload_payload(_need_dict(payload))
        with self._lock:
            old = self._source
            new_source = UploadSource()
            new_source.set_frame(rgb)
            self._source = new_source
            self._source_info = {"kind": "upload", "label": new_source.label,
                                 "path": "", "error": None,
                                 "switched_at": _now_stamp()}
            if old is not None and old is not new_source:
                try:
                    old.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                self._cur_policy = _policy_img(rgb)
                self._cur_size = (int(rgb.shape[1]), int(rgb.shape[0]))
                self._frame_stamp = time.time()
            except Exception:  # noqa: BLE001 - 预览失败不影响上传本身
                pass
            return {"ok": True, "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                    "source": self._source_status()}

    def frame_jpeg(self):
        with self._lock:
            policy = self._cur_policy
        if policy is None:
            return _placeholder_jpeg()
        try:
            return _encode_jpeg(policy)
        except Exception:  # noqa: BLE001
            return _placeholder_jpeg()

    # ------------------------------------------------------------ 单步 / 闭环
    def _effective_hold_ms(self):
        """下发保持时长：绝不短于一个节拍，否则后半拍会被后续中性帧顶掉。

        200ms 档位沿用旧的 send_hold_ms（默认 280，覆盖 ~245ms 淘汰尖峰）；
        400ms 档位取 max(send_hold_ms, cadence+20)，默认给 420。
        """
        base = int(self._cfg["send_hold_ms"])
        cad = int(self._cfg.get("cadence_ms") or 200)
        if cad <= 200:
            return base
        return max(base, cad + 20)

    def _action_dict(self, result):
        """推理结果 -> 桥接层要的动作字典（字段名与 runtime 的物理量同义）。

        2026-12-15：`forward_scale`（UI 默认 0.55，对齐 navigator 实机校准）在
        **runtime._physics() 里乘一次**，这里只做透传 + 记录 `forward_scale_applied`，
        绝不二次相乘（双重缩放会让 0.55 变成 0.3025）。
        `result["forward_axis"]` 已是缩放后的值；`raw_forward_axis` 是缩放前的值，
        两者都写进 sent_action / 日志，排查时能一眼看出是不是被缩放坑了。
        0.0 仍为 0.0；stop 判定在 runtime 里按原始按键完成，不受缩放影响。
        """
        scale = float(self._cfg.get("forward_scale", 1.0) or 1.0)
        return {
            "forward_axis": float(result.get("forward_axis") or 0.0),
            "raw_forward_axis": float(result.get("raw_forward_axis",
                                          result.get("forward_axis") or 0.0)),
            "forward_scale_applied": scale,
            "strafe_axis": float(result.get("strafe_axis") or 0.0),
            "yaw_deg": float(result.get("yaw_deg") or 0.0),
            "correction_deg": float(result.get("correction_deg") or 0.0),
            "pitch_deg": float(result.get("pitch_deg") or 0.0),
            "backward": bool(result.get("backward")),
            "stop": bool(result.get("stop")),
            "x5": int(result.get("x5") or 0),
            "y5": int(result.get("y5") or 0),
            "w_groups": int(result.get("w_groups") or 0),
            "keys": list(result.get("keys") or []),
            "action_text": str(result.get("action_text") or ""),
        }

    def step(self, *, send=True, source="manual"):
        with self._lock:
            t0 = time.perf_counter()
            policy, error = self._grab_locked()
            if policy is None:
                entry = {"ts": _now_stamp(), "src": source, "ok": False,
                         "error": error, "source": self._source_info.get("kind")}
                self._log.append(entry)
                return {"ok": False, "error": error, "action": None,
                        "telemetry": self._telemetry(), "log_entry": entry}
            result = self._rt.act(policy, preprocessed=True)
            action = self._action_dict(result)
            send_result = None
            if send and self._bridge is not None:
                try:
                    send_result = self._bridge.send(
                        action, hold_ms=int(self._effective_hold_ms()))
                except Exception as exc:  # noqa: BLE001 - 桥接层异常不能打断环
                    send_result = {"ok": False,
                                   "error": "%s: %s" % (type(exc).__name__, exc)}
            dt = (time.perf_counter() - t0) * 1000.0
            entry = {
                "ts": _now_stamp(),
                "ts_epoch": round(time.time(), 3),
                "src": source,
                "ok": bool(result.get("error") is None),
                "error": result.get("error"),
                "source": self._source_info.get("kind"),
                "action_text": result.get("action_text"),
                "think": (result.get("think") or "")[:600],
                "x_mille": result.get("x_mille"),
                "y_mille": result.get("y_mille"),
                "x5": result.get("x5"),
                "y5": result.get("y5"),
                "w_groups": result.get("w_groups"),
                "keys": result.get("keys"),
                "yaw_deg": result.get("yaw_deg"),
                "correction_deg": result.get("correction_deg"),
                "pitch_deg": result.get("pitch_deg"),
                "forward_axis": result.get("forward_axis"),
                "raw_forward_axis": result.get("raw_forward_axis", result.get("forward_axis")),
                "forward_scale_applied": action.get("forward_scale_applied"),
                "forward_axis_sent": action.get("forward_axis"),
                "hard_turn_damped": bool(result.get("hard_turn_damped")),
                "x_decode_mode": result.get("x_decode_mode"),
                "map5_probed": bool(result.get("map5_probed")),
                "map5_flipped": bool(result.get("map5_flipped")),
                "map5_greedy_x": result.get("map5_greedy_x"),
                "strafe_axis": result.get("strafe_axis"),
                "stop": result.get("stop"),
                "latency_ms": result.get("latency_ms"),
                "cache_n": result.get("cache_n"),
                "prompt_n": result.get("prompt_n"),
                "history_len": result.get("history_len"),
                "parsed": result.get("parsed"),
                "dry_run": bool(self._cfg["dry_run"]),
                "sent": (send_result or {}).get("ok"),
                "send_error": (send_result or {}).get("error"),
                "wall_ms": round(dt, 1),
            }
            self._log.append(entry)
            self._last_action = result
            self._last_step = entry
            return {
                "ok": bool(result.get("error") is None),
                "action": result,
                "sent_action": action,
                "send": send_result,
                "telemetry": self._telemetry(),
                "log_entry": entry,
                "wall_ms": round(dt, 1),
            }

    def _telemetry(self):
        stats = self._rt.stats()
        return {
            "stats": stats,
            "last_action": self._last_action,
            "bridge": self.bridge_status(),
            "serverz": self.serverz_status(),
            "loop": self.loop_status(),
            "frame_age_ms": (None if not self._frame_stamp else
                             round((time.time() - self._frame_stamp) * 1000.0, 1)),
            "history_len": len(self._rt.hist),
        }

    def ask_vqa(self, payload):
        payload = _need_dict(payload)
        question = payload.get("question", payload.get("q", ""))
        question = _as_str(question, "question", allow_empty=False).strip()
        max_tokens = payload.get("max_tokens", 160)
        max_tokens = _as_int(max_tokens, "max_tokens", 1, 2048)
        with self._lock:
            policy = self._cur_policy
            if policy is None:
                policy, error = self._grab_locked()
                if policy is None:
                    return {"ok": False, "error": "没有可用画面：%s" % (error,)}
            res = self._rt.ask_vqa(policy, question, preprocessed=True,
                                   max_tokens=max_tokens)
            res["ok"] = bool(res.get("error") is None)
            return res

    # ------------------------------------------------------------ 闭环线程
    def loop_status(self):
        thread = self._loop_thread
        return {"running": bool(thread is not None and thread.is_alive()),
                "hz": float(self._cfg["hz"]),
                "steps": int(self._loop_steps),
                "errors": int(self._loop_errors),
                "started_at": self._loop_started_at}

    def _loop_body(self):
        while not self._loop_stop.is_set():
            t0 = time.perf_counter()
            try:
                with self._lock:
                    hz = float(self._cfg["hz"])
                out = self.step(send=True, source="loop")
                if out.get("ok"):
                    self._loop_steps += 1
                else:
                    self._loop_errors += 1
            except Exception:  # noqa: BLE001 - 单步炸掉不能带走整个线程
                self._loop_errors += 1
            dt = time.perf_counter() - t0
            try:
                hz = float(self._cfg["hz"])
            except (TypeError, ValueError):
                hz = 4.0
            wait = max(0.0, (1.0 / max(0.2, hz)) - dt)
            self._loop_stop.wait(wait)

    def loop_start(self, payload):
        payload = _need_dict(payload)
        with self._lock:
            thread = self._loop_thread
            if thread is not None and thread.is_alive():
                return {"ok": True, "already": True, "loop": self.loop_status()}
            if "hz" in payload:
                self._cfg["hz"] = _as_float(payload["hz"], "hz", 0.2, 30.0)
            self._loop_stop = threading.Event()
            self._loop_steps = 0
            self._loop_errors = 0
            self._loop_started_at = time.time()
            thread = threading.Thread(target=self._loop_body, name="g5-loop", daemon=True)
            self._loop_thread = thread
        thread.start()
        return {"ok": True, "already": False, "loop": self.loop_status()}

    def loop_stop(self):
        with self._lock:
            thread = self._loop_thread
            self._loop_thread = None
            self._loop_stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
            still = thread.is_alive()
        else:
            still = False
        return {"ok": True, "still_running": bool(still)}

    # ------------------------------------------------------------ 输出与安全
    def bridge_status(self):
        bridge = self._bridge
        if bridge is None:
            return {"available": False, "error": "输出桥已关闭"}
        try:
            status = dict(bridge.status() or {})
        except Exception as exc:  # noqa: BLE001
            status = {"error": "%s: %s" % (type(exc).__name__, exc)}
        status.setdefault("available", bool(getattr(bridge, "available", True)))
        status["dry_run"] = bool(self._cfg["dry_run"])
        status["mode"] = self._cfg["bridge_mode"]
        if self._bridge_reason:
            status["reason"] = self._bridge_reason
        return status

    def bridge_call(self, name):
        bridge = self._bridge
        if bridge is None:
            return {"ok": False, "error": "输出桥已关闭"}
        try:
            fn = getattr(bridge, name, None)
            if fn is None:
                return {"ok": False, "error": "输出桥没有 %s()（版本不符）" % (name,)}
            res = fn()
            if not isinstance(res, dict):
                res = {"ok": True, "result": res}
            res.setdefault("ok", True)
            return res
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}

    def set_dry_run(self, payload):
        payload = _need_dict(payload)
        if "dry_run" not in payload:
            raise BadRequest("缺少 dry_run 字段")
        flag = _as_bool(payload["dry_run"], "dry_run")
        with self._lock:
            self._cfg["dry_run"] = flag
            bridge = self._bridge
            if bridge is not None:
                try:
                    outcome = bridge.set_dry_run(flag)
                except Exception as exc:  # noqa: BLE001
                    outcome = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
            else:
                outcome = {"ok": False, "error": "输出桥已关闭"}
            if not isinstance(outcome, dict):
                outcome = {"ok": True, "result": outcome}
            out = {"ok": True, "dry_run": flag, "bridge": outcome,
                   "bridge_status": self.bridge_status()}
            return out

    # ------------------------------------------------------------ serverz
    def _server_url_parts(self):
        import urllib.parse as _u
        u = _u.urlparse(str(self._cfg["server_url"]))
        port = int(u.port or (443 if u.scheme == "https" else 80))
        return (u.hostname or "127.0.0.1"), port, (u.scheme or "http").lower(), (u.path or "").rstrip("/")

    def serverz_status(self):
        proc = self._serverz
        if proc is None:
            _host, port, _scheme, _base = self._server_url_parts()
            return {"running": False, "pid": None, "port": port,
                    "managed": False, "last_error": None,
                    "model": None, "mmproj": None}
        try:
            status = dict(proc.status() or {})
        except Exception as exc:  # noqa: BLE001
            return {"running": False, "pid": None, "managed": True,
                    "last_error": "%s: %s" % (type(exc).__name__, exc)}
        status["managed"] = True
        # 实际使用的 mmproj（proc.status() 里已有完整路径）；再给一个短名便于前端显示
        if not status.get("mmproj"):
            status["mmproj"] = getattr(proc, "mmproj", None)
        try:
            status["mmproj_name"] = Path(str(status["mmproj"])).name if status.get("mmproj") else None
        except Exception:  # noqa: BLE001
            status["mmproj_name"] = None
        return status

    def serverz_start(self, payload):
        payload = _need_dict(payload)
        _host, port, _scheme, _base = self._server_url_parts()
        model = payload.get("model") or payload.get("gguf") or str(R.DEFAULT_MODEL_GGUF)
        # 2026-12-15 修：显式给了 mmproj 就用它；没给则按所选模型前缀自动匹配
        # 同目录的 <prefix>-mmproj-q8.gguf（g5v7-q8_0 -> g5v7-mmproj-q8），
        # 找不到才回退 DEFAULT_MMPROJ_GGUF。回显 matched 便于排查错配。
        mmproj, mmproj_matched = _resolve_mmproj_for_model(
            model, payload.get("mmproj") or None)
        ctx = _as_int(payload.get("ctx", 8192), "ctx", 512, 131072)
        exe = str(payload.get("exe") or R.INFERZERO_EXE)
        with self._lock:
            if self._serverz is not None and self._serverz.running:
                return {"ok": True, "already": True, "serverz": self.serverz_status(), "mmproj": self.serverz_status().get("mmproj")}
            self._serverz = R.ServerzProcess(
                model=model, mmproj=mmproj, port=port, ctx=ctx, exe=exe,
                log_path=self._serverz_log)
            res = self._serverz.start()
            res["serverz"] = self.serverz_status()
            res["port"] = port
            res["mmproj"] = mmproj
            res["mmproj_matched"] = bool(mmproj_matched)
            return res

    def serverz_stop(self):
        with self._lock:
            proc, self._serverz = self._serverz, None
        if proc is None:
            return {"ok": True, "already": True, "serverz": self.serverz_status()}
        res = proc.stop()
        res["serverz"] = self.serverz_status()
        return res

    def health(self):
        with self._lock:
            res = self._rt.health()
        res.setdefault("ok", False)
        return res

    def warmup(self):
        with self._lock:
            res = self._rt.warmup()
            self._warmup = dict(res)
        return res

    # ------------------------------------------------------------ 状态汇总
    def log_tail(self, limit=LOG_TAIL):
        with self._lock:
            items = list(self._log)
        limit = max(1, min(int(limit), MAX_LOG))
        return {"ok": True, "count": len(items), "items": items[-limit:]}

    def state(self):
        with self._lock:
            serverz = self.serverz_status()
            out = {
                "ok": True,
                "server_time": _now_stamp(),
                "config": self.config(),
                "preview_prompt": self._rt.preview_prompt(),
                "stats": self._rt.stats(),
                "bridge": self.bridge_status(),
                "collector": self._source_status(),
                "sources": self._sources,
                "source_availability": source_availability(),
                "serverz": serverz,
                "dry_run": bool(self._cfg["dry_run"]),
                "loop": self.loop_status(),
                "last_action": self._last_action,
                "log": list(self._log)[-LOG_TAIL:],
                "log_count": len(self._log),
                "warmup": self._warmup,
                "gguf_options": self.gguf_options(),
                "bridge_import_error": BRIDGE_IMPORT_ERROR,
                "skills": list(SKILLS),
                "history_modes": list(HISTORY_MODES),
                "hist_action_modes": list(HIST_ACTION_MODES),
                "x_decode_modes": list(X_DECODE_MODES),
                "policy_size": list(POLICY_SIZE),
                "default_tables": {
                    "yaw": [float(R.DEFAULT_YAW_TABLE[k]) for k in TABLE_KEYS],
                    "pitch": [float(R.DEFAULT_PITCH_TABLE[k]) for k in TABLE_KEYS],
                },
                "paths": {
                    "repo": str(_REPO),
                    "model_gguf": str(R.DEFAULT_MODEL_GGUF),
                    "mmproj_gguf": str(R.DEFAULT_MMPROJ_GGUF),
                    "serverz_exe": str(R.INFERZERO_EXE),
                },
            }
            return out

    def gguf_options(self):
        directory = Path(getattr(R, "DEFAULT_GGUF_DIR", _REPO / "tools" / "llama.cpp" / "gguf"))
        out = []
        try:
            if directory.is_dir():
                out = sorted(p.name for p in directory.glob("*.gguf"))
        except OSError:
            out = []
        # 默认权重永远排第一，浏览器才会预选中它（g5v5-q8_0.gguf）
        default = Path(R.DEFAULT_MODEL_GGUF).name
        out = [name for name in out if name != default]
        return [default] + out

def _model_prefix_for_mmproj(model_name):
    """从 GGUF 文件名抽取模型前缀，供 mmproj 自动匹配用。

    例：g5v7-q8_0.gguf / g5v7-pure-q4k.gguf / g5v7-q4k-outq8.gguf / g5v7-f16.gguf
    / g5v7-mmproj-q8.gguf -> 全部是 'g5v7'。

    规则：取第一个 '-' 之前的部分；没有 '-' 就去掉 '.gguf' 后整段。
    返回小写比较用（实际匹配按文件名大小写敏感，但同一目录内一致）。
    """
    name = str(model_name or "")
    base = Path(name).name
    low = base.lower()
    if low.endswith(".gguf"):
        base = base[:-5]
    for sep in ("-", "."):
        if sep in base:
            head = base.split(sep, 1)[0]
            if head:
                return head
    return base


def _resolve_mmproj_for_model(model_path, explicit_mmproj=None):
    """给所选模型 GGUF 自动匹配同名 mmproj（2026-12-15 修）。

    之前 serverz_start 永远回退 ``R.DEFAULT_MMPROJ_GGUF``（g5v5-mmproj-q8.gguf），
    选了 g5v7-q8_0.gguf 也会拿 g5v5 的视觉投影去配 -> 要么加载失败要么静默错配。

    解析顺序：
      1. ``explicit_mmproj`` 非空（用户显式指定）-> **原样用它**，绝不覆盖；
      2. 取 ``model_path`` 文件名前缀，检查同目录下 ``<prefix>-mmproj-q8.gguf``；
      3. 同目录再退一步：``<prefix>-mmproj.gguf``（有的模型只导了非 q8 版）；
      4. 前缀里带版本后缀（如 g5v7-f16）匹配不到时，试 ``<首段>-mmproj-q8.gguf``；
      5. 都没有 -> 回退 ``R.DEFAULT_MMPROJ_GGUF``。

    返回 ``(mmproj_path: str, matched: bool)`` —— matched=False 表示走了回退，
    调用方应把这件事报出来（否则用户选 g5v7 却用了 g5v5 的 mmproj 都查不到）。
    """
    if explicit_mmproj:
        return str(explicit_mmproj), True
    model = Path(str(model_path or ""))
    directory = model.parent if str(model.parent) not in ("", ".") else Path(".")
    prefix = _model_prefix_for_mmproj(model.name)
    candidates = []
    if prefix:
        candidates.append("%s-mmproj-q8.gguf" % prefix)
        candidates.append("%s-mmproj.gguf" % prefix)
    for cand in candidates:
        try:
            p = directory / cand
            if p.is_file():
                return str(p), True
        except OSError:
            continue
    return str(R.DEFAULT_MMPROJ_GGUF), False


def G5_urllib_parse(url):
    """server_url -> (host, port, scheme, base_path)：只改属性时用来同步连接键。"""
    import urllib.parse as _u
    u = _u.urlparse(str(url))
    port = int(u.port or (443 if u.scheme == "https" else 80))
    return (u.hostname or "127.0.0.1", port, (u.scheme or "http").lower(),
            (u.path or "").rstrip("/"))

# ---------------------------------------------------------------- 单页 HTML
HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>G5-v5 测试台</title>
<style>
:root {
  --bg: #090b10;
  --panel: rgba(22, 25, 34, 0.86);
  --line: rgba(255, 255, 255, 0.09);
  --text: #f3f5fb;
  --muted: #969eaf;
  --cyan: #5de4df;
  --violet: #9b8cff;
  --danger: #ff6b7d;
  --warning: #f2bd5b;
  --success: #6de5a5;
  font-family: Inter, "Segoe UI", "Microsoft YaHei UI", sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  min-height: 100vh;
  color: var(--text);
  background:
    radial-gradient(circle at 8% 0%, rgba(93, 228, 223, 0.12), transparent 32rem),
    radial-gradient(circle at 92% 10%, rgba(155, 140, 255, 0.12), transparent 28rem),
    var(--bg);
}
button, input, select, textarea { font: inherit; }
button { cursor: pointer; }
code { color: var(--cyan); }
.hidden { display: none !important; }
.muted { color: var(--muted); }
.shell { width: min(1760px, calc(100% - 28px)); margin: 0 auto; padding: 20px 0 60px; }
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 18px; margin-bottom: 14px; }
.topbar h1 { margin: 0; font-size: clamp(20px, 2.2vw, 30px); letter-spacing: -0.02em; }
.eyebrow { margin: 0 0 6px; color: var(--cyan); font-size: 11px; font-weight: 800; letter-spacing: 0.18em; }
.layout { display: grid; grid-template-columns: minmax(380px, 0.82fr) minmax(0, 1.35fr); gap: 14px; align-items: start; }
.col { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
.panel { border: 1px solid var(--line); background: var(--panel); border-radius: 14px; padding: 15px 16px; box-shadow: 0 18px 60px rgba(0,0,0,.22); }
.panel h2 { margin: 0 0 12px; font-size: 15px; letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px; }
.panel h2 small { font-weight: 500; color: var(--muted); font-size: 11px; }
.row { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-bottom: 9px; }
.row.one { grid-template-columns: 1fr; }
.row.three { grid-template-columns: 1fr 1fr 1fr; }
    .row.four { grid-template-columns: 1fr 1fr 1fr 1fr; }
label.field { display: flex; flex-direction: column; gap: 4px; font-size: 11px; color: var(--muted); }
input[type=text], input[type=number], select, textarea {
  width: 100%; padding: 7px 9px; color: var(--text);
  background: rgba(8, 10, 15, 0.72); border: 1px solid var(--line);
  border-radius: 8px; outline: none;
}
input:focus, select:focus, textarea:focus { border-color: rgba(93,228,223,.45); }
textarea { min-height: 92px; resize: vertical; font-family: Consolas, monospace; font-size: 12px; }
.button { min-height: 33px; padding: 7px 12px; border: 1px solid transparent; border-radius: 9px; color: var(--text); background: #252a38; font-weight: 700; font-size: 13px; }
.button:hover { filter: brightness(1.12); }
.button:disabled { cursor: not-allowed; opacity: .42; }
.button.primary { color: #071012; background: var(--cyan); }
.button.secondary { border-color: var(--line); background: rgba(255,255,255,.055); }
.button.danger { color: #fff; background: #b9364c; }
.button.violet { color: #100a25; background: var(--violet); }
.button.estop { color: #fff; background: #d81b3f; border: 2px solid #ff5c78; font-size: 15px; font-weight: 900; letter-spacing: .16em; min-height: 46px; width: 100%; }
.button.estop:hover { background: #f02449; }
.buttons { display: flex; flex-wrap: wrap; gap: 8px; }
.skills { display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; margin-bottom: 10px; }
.skill { padding: 9px 4px; border-radius: 9px; border: 1px solid var(--line); background: rgba(8,10,15,.6); color: var(--muted); font-weight: 750; font-size: 12px; }
.skill.active { color: #071012; background: var(--cyan); border-color: var(--cyan); }
.badge { display: inline-flex; align-items: center; min-height: 24px; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 750; color: var(--muted); background: rgba(255,255,255,.06); border: 1px solid var(--line); }
.badge.ok { color: var(--success); background: rgba(109,229,165,.09); border-color: rgba(109,229,165,.25); }
.badge.bad { color: var(--danger); background: rgba(255,107,125,.09); border-color: rgba(255,107,125,.25); }
.badge.warn { color: var(--warning); background: rgba(242,189,91,.09); border-color: rgba(242,189,91,.32); }
.stage { position: relative; border-radius: 12px; border: 1px solid var(--line); background: #06070a; overflow: hidden; aspect-ratio: 448 / 256; }
.stage img { width: 100%; height: 100%; object-fit: contain; display: block; }
.overlay { position: absolute; inset: 0; pointer-events: none; }
.center-ring { position: absolute; left: 50%; top: 50%; width: 14px; height: 14px; margin: -7px 0 0 -7px; border: 1px solid rgba(93,228,223,.55); border-radius: 50%; }
.arrow { position: absolute; }
.arrow.h { left: 50%; top: 50%; height: 7px; width: 0; border-radius: 4px; transform-origin: 0 50%; background: linear-gradient(90deg, rgba(93,228,223,.15), rgba(93,228,223,.95)); transition: width .12s linear, transform .12s linear; }
.arrow.h.neg { background: linear-gradient(90deg, rgba(155,140,255,.95), rgba(155,140,255,.15)); }
.arrow.v { left: 50%; top: 50%; width: 7px; height: 0; border-radius: 4px; transform-origin: 50% 0; background: linear-gradient(180deg, rgba(242,189,91,.15), rgba(242,189,91,.95)); transition: height .12s linear, transform .12s linear; }
.arrow.v.neg { background: linear-gradient(180deg, rgba(242,189,91,.95), rgba(242,189,91,.15)); transform-origin: 50% 0; }
.arrow-cap { position: absolute; font-size: 10px; font-weight: 800; letter-spacing: .1em; color: rgba(255,255,255,.86); text-shadow: 0 1px 3px #000; }
#capX { left: 50%; top: calc(50% + 12px); transform: translateX(-50%); }
#capY { left: 50%; top: calc(50% - 22px); transform: translateX(-50%); }
.wbar { position: absolute; left: 12px; right: 12px; bottom: 12px; height: 9px; border-radius: 6px; background: rgba(255,255,255,.12); overflow: hidden; border: 1px solid rgba(255,255,255,.14); }
.wbar i { display: block; height: 100%; width: 0; background: linear-gradient(90deg, #2f8f7c, #6de5a5); transition: width .12s linear; }
.wlabel { position: absolute; left: 12px; bottom: 25px; font-size: 10px; font-weight: 750; color: rgba(255,255,255,.8); text-shadow: 0 1px 3px #000; }
.stopbadge { position: absolute; right: 12px; top: 12px; padding: 5px 12px; border-radius: 7px; background: rgba(216,27,63,.92); color: #fff; font-weight: 900; letter-spacing: .18em; font-size: 13px; border: 1px solid #ff5c78; }
.kv { display: grid; grid-template-columns: minmax(112px, .48fr) 1fr; gap: 6px 12px; font-size: 12px; }
.kv dt { color: var(--muted); }
.kv dd { margin: 0; text-align: right; overflow-wrap: anywhere; font-family: Consolas, monospace; }
.metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; }
.metric { border: 1px solid var(--line); border-radius: 10px; padding: 9px 11px; background: rgba(8,10,15,.5); }
.metric span { display: block; color: var(--muted); font-size: 10px; margin-bottom: 3px; }
.metric strong { font-size: 16px; font-family: Consolas, monospace; }
.think { max-height: 130px; overflow: auto; margin: 10px 0 0; padding: 10px; border-radius: 9px; background: #090b10; border: 1px solid var(--line); white-space: pre-wrap; word-break: break-word; color: #b8c2d6; font-size: 12px; font-family: Consolas, monospace; }
.table-wrap { overflow: auto; max-height: 260px; margin-top: 10px; border: 1px solid var(--line); border-radius: 9px; }
table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--line); text-align: left; white-space: nowrap; }
th { position: sticky; top: 0; color: var(--muted); background: #10131b; font-weight: 650; z-index: 1; }
td.mono { font-family: Consolas, monospace; color: var(--cyan); }
td.err { color: var(--danger); }
.notice { margin-top: 9px; padding: 8px 10px; border-radius: 9px; border: 1px solid var(--line); background: rgba(255,255,255,.035); font-size: 11.5px; color: var(--muted); overflow-wrap: anywhere; }
.notice.warn { color: var(--warning); border-color: rgba(242,189,91,.32); background: rgba(242,189,91,.08); }
.notice.bad { color: var(--danger); border-color: rgba(255,107,125,.3); background: rgba(255,107,125,.08); }
.notice.ok { color: var(--success); border-color: rgba(109,229,165,.25); background: rgba(109,229,165,.07); }
.seg { display: flex; gap: 6px; margin-bottom: 9px; }
.seg label { flex: 1; display: flex; align-items: center; justify-content: center; gap: 5px; padding: 6px 4px; border: 1px solid var(--line); border-radius: 8px; font-size: 11.5px; color: var(--muted); background: rgba(8,10,15,.5); cursor: pointer; }
.seg input { accent-color: var(--cyan); }
.seg label:has(input:checked) { color: var(--cyan); border-color: rgba(93,228,223,.5); background: rgba(93,228,223,.09); }
.prompt-box { max-height: 190px; overflow: auto; margin: 8px 0 0; padding: 10px; border-radius: 9px; border: 1px solid var(--line); background: #090b10; font-family: Consolas, monospace; font-size: 11.5px; white-space: pre-wrap; word-break: break-word; color: #b8c2d6; }
.chead { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin: 10px 0 4px; font-size: 11px; color: var(--muted); }
.srcnote { font-size: 11px; color: var(--muted); margin-top: 6px; overflow-wrap: anywhere; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div>
      <p class="eyebrow">G5-V5 / INFERZERO / VRCHAT</p>
      <h1>G5-v5 独立测试台</h1>
    </div>
    <div class="buttons">
      <span id="badgeLoop" class="badge">闭环 停止</span>
      <span id="badgeDry" class="badge warn">DRY-RUN</span>
      <span id="badgeBridge" class="badge">桥接 —</span>
      <span id="badgeModel" class="badge">模型 —</span>
      <button id="btnRefresh" class="button secondary">刷新状态</button>
    </div>
  </header>

  <div class="layout">
    <!-- ==================== 左栏：配置 ==================== -->
    <div class="col">

      <section class="panel">
        <h2>1 · 模型服务 <small>serverz.exe / inferzero</small></h2>
        <div class="row one">
          <label class="field">服务地址 URL
            <input id="inpServerUrl" type="text" placeholder="http://127.0.0.1:18100">
          </label>
        </div>
        <div class="row">
          <label class="field">GGUF 权重
            <select id="selGguf"></select>
          </label>
          <label class="field">推理 ctx
            <input id="inpCtx" type="number" value="8192" min="512" step="512">
          </label>
        </div>
        <div class="buttons">
          <button id="btnHealth" class="button secondary">健康检查</button>
          <button id="btnWarmup" class="button secondary">Warmup</button>
          <button id="btnServerzStart" class="button primary">拉起 serverz</button>
          <button id="btnServerzStop" class="button danger">停止 serverz</button>
        </div>
        <div id="serverzNote" class="notice">serverz 状态未知</div>
      </section>

      <section class="panel">
        <h2>2 · 任务板 <small>skill / landmark / side / rem_dist</small></h2>
        <div id="skillGrid" class="skills"></div>
        <div class="row">
          <label class="field">landmark
            <input id="inpLandmark" type="text" placeholder="tent / sign / lantern">
          </label>
          <label class="field">side (PASS_BY)
            <select id="selSide">
              <option value="">(空)</option>
              <option value="left">left</option>
              <option value="right">right</option>
            </select>
          </label>
        </div>
        <div class="row">
          <label class="field">rem_dist (米，可空)
            <input id="inpRemDist" type="number" step="0.1" min="0" placeholder="留空 = 不提">
          </label>
          <div class="buttons" style="align-items:flex-end;display:flex">
            <button id="btnApplyTask" class="button primary" style="width:100%">应用任务板</button>
          </div>
        </div>
      </section>

      <section class="panel">
        <h2>3 · 提示词覆写 <small>三层优先级</small></h2>
        <div class="seg">
          <label><input type="radio" name="pmode" value="standard" checked>标准模板</label>
          <label><input type="radio" name="pmode" value="objective">自定义 Objective</label>
          <label><input type="radio" name="pmode" value="system">完全自定义 System</label>
        </div>
        <textarea id="inpCustom" placeholder="选中「自定义 Objective」或「完全自定义 System」后在这里填写"></textarea>
        <div class="buttons" style="margin-top:9px">
          <button id="btnApplyPrompt" class="button primary">应用提示词</button>
          <button id="btnResetPrompt" class="button secondary">恢复默认</button>
          <button id="btnResetHistory" class="button secondary">重置历史缓存</button>
        </div>
        <div class="chead"><span>最终 system_prompt</span><span id="promptMeta" class="muted"></span></div>
        <div id="outSystem" class="prompt-box">—</div>
        <div class="chead"><span>user 轮文本</span></div>
        <div id="outUser" class="prompt-box" style="max-height:70px">—</div>
      </section>

      <section class="panel">
        <h2>4 · 推理参数 <small>就地生效</small></h2>
        <div class="row four">
          <label class="field">temperature
            <input id="inpTemp" type="number" step="0.1" min="0" max="2" value="0.0">
          </label>
          <label class="field">max_tokens
            <input id="inpMaxTokens" type="number" min="1" step="1" value="160">
          </label>
          <label class="field">Hz
            <input id="inpHz" type="number" min="0.2" max="30" step="0.5" value="4">
          </label>
          <label class="field">cadence_ms（节拍）
            <select id="selCadence">
              <option value="200">200（v1–v6 旧协议）</option>
              <option value="400">400（v7：66.7ms×6，历史 2.0s）</option>
            </select>
          </label>
        </div>
        <div class="row three">
          <label class="field">history_mode
            <select id="selHistoryMode"></select>
          </label>
          <label class="field">n_history
            <input id="inpNHistory" type="number" min="0" step="1" value="3">
          </label>
          <label class="field">max_turns
            <input id="inpMaxTurns" type="number" min="1" step="1" value="8">
          </label>
        </div>
        <div class="row">
          <label class="field">hist_action_mode（历史动作怎么填）
            <select id="selHistActionMode"></select>
          </label>
          <label class="field">send_hold_ms（摇杆保持时长）
            <input id="inpSendHold" type="number" min="0" max="5000" step="10" value="280">
          </label>
        </div>
        <div class="row three">
          <label class="field">forward_scale（前进倍率，软参数）
            <input id="inpForwardScale" type="number" min="0.1" max="1.0" step="0.05" value="0.55">
          </label>
          <label class="field">hard_turn_forward_scale（大转 |x5|=2 前进倍率）
            <input id="inpHardTurnFwdScale" type="number" min="0.0" max="1.0" step="0.05" value="0.0">
          </label>
          <label class="field">hmd_rate_hz（HMD 重发帧率）
            <input id="inpHmdRateHz" type="number" min="10" max="120" step="5" value="60">
          </label>
        </div>
        <div class="row">
          <label class="field">x_decode_mode（转向解码，软参数）
            <select id="selXDecodeMode"></select>
          </label>
          <label class="field">neg_x_bias（左转先验补偿 nats，软参数）
            <input id="inpNegXBias" type="number" min="-2.0" max="2.0" step="0.01" value="0.23">
          </label>
        </div>
        <div id="xDecodeNote" class="notice">
          map5（默认，适用 G6 等空 &lt;think&gt; 模型）：条件触发式精确 5-Bin MAP，仅当 &gt;/&gt;- 竞争时发 1 次缓存探针；
          neg_x_bias=0.23 补齐镜像实测右倾偏置；hard_turn_forward_scale=0.0 让 ±24° 大幅扫视先原地转正再走。
          需要生成思考链时切回 greedy。三项均为软参数，修改不清历史。
        </div>
        <div id="forwardScaleNote" class="notice">
          forward_scale：W=6 时 forward_axis=1.0 会按 VRChat 满轴 2.67~4 m/s 冲出去，
          室内一步过冲怼墙。默认 0.55 对齐 navigator 实机校准。只缩放前进分量，
          0 仍为 0、stop 判定不变、不清历史。hmd_rate_hz 是 HMD 后台重发线程频率，
          与推理 Hz 无关（推理 hz 只决定多久决策一次）。
        </div>
        <div id="historyModeNote" class="notice">
          history_mode：batch_evict（默认，分批淘汰，稳态前缀 100% 命中）/ append_only（到顶清空）
          / sliding（左填充窗口，仅对照）/ stateless（0 历史，每步只发 system + 当前帧）。
          下拉选项由后端 /api/state 的 history_modes 填充，因此 stateless 也在其中。
        </div>
        <div id="histActionNote" class="notice">
          auto：所有技能历史动作一律写 NOOP（防自回归抄袭锁死，含 LOOK_AT）；
          noop：一律 NOOP（留图抹动作，最抗抄袭，与 auto 等价）；
          real：一律保留真实动作（原行为，仅对照实验用）。
          切换属结构性改动，会清空历史。
        </div>
        <div class="row">
          <label class="field">yaw_deg 五档 (-2..2)
            <input id="inpYawTable" type="text" placeholder="-12,-5,0,5,12">
          </label>
          <label class="field">pitch_deg 五档 (-2..2)
            <input id="inpPitchTable" type="text" placeholder="-10,-4,0,4,10">
          </label>
        </div>
        <div class="buttons">
          <button id="btnApplyParams" class="button primary">应用参数</button>
          <button id="btnResetTables" class="button secondary">恢复默认标定</button>
        </div>
        <div id="paramsNote" class="notice">结构性参数（URL / history_mode / hist_action_mode / n_history / max_turns / hist_img / append_hist_img）改动会清空历史；软参数就地生效。</div>
      </section>

      <section class="panel">
        <h2>5 · 输入源 <small>实机 / 回放 / 上传</small></h2>
        <div class="seg">
          <label><input type="radio" name="srckind" value="openvr" checked>OpenVR</label>
          <label><input type="radio" name="srckind" value="wgc">WGC</label>
          <label><input type="radio" name="srckind" value="obs">OBS</label>
        </div>
        <div class="seg">
          <label><input type="radio" name="srckind" value="replay">回放目录</label>
          <label><input type="radio" name="srckind" value="upload">单张上传</label>
        </div>
        <div class="row one">
          <label class="field">path（回放目录 / WGC 窗口标题或 hwnd / OBS 摄像头序号）
            <input id="inpSourcePath" type="text" placeholder="例如 data\frames 或 VRChat 或 0">
          </label>
        </div>
        <div class="buttons">
          <button id="btnApplySource" class="button primary">切换采集源</button>
          <button id="btnGrabFrame" class="button secondary">抓一帧</button>
          <label class="button secondary" style="display:inline-flex;align-items:center;justify-content:center">上传图片<input id="inpUpload" type="file" accept="image/*" style="display:none"></label>
        </div>
        <div id="sourceNote" class="srcnote">采集源状态未知</div>
      </section>

      <section class="panel">
        <h2>6 · 输出与安全 <small>桥接 / HMD / OSC</small></h2>
        <div class="seg">
          <label><input type="checkbox" id="chkDryRun" checked>Dry-Run</label>
          <label><input type="checkbox" id="chkNoSend">不发送（只推理）</label>
        </div>
        <div class="row three">
          <label class="field">HMD 模式
            <select id="selBridgeMode">
              <option value="direct">直连 AnyaDance UDP</option>
              <option value="backend">转发主服务</option>
            </select>
          </label>
          <label class="field">HMD 端口
            <input id="inpHmdPort" type="number" min="1" max="65535" value="39570">
          </label>
          <label class="field">OSC 端口
            <input id="inpOscPort" type="number" min="1" max="65535" value="9000">
          </label>
        </div>
        <div class="row">
          <label class="field">OSC 目标
            <input id="inpOscTarget" type="text" value="127.0.0.1">
          </label>
          <label class="field">主服务 URL（backend 模式）
            <input id="inpBackendUrl" type="text" value="http://127.0.0.1:48912">
          </label>
        </div>
        <div class="buttons" style="margin-bottom:9px">
          <button id="btnApplyOutput" class="button primary">应用输出配置</button>
          <button id="btnPitchReset" class="button secondary">视角回平</button>
        </div>
        <button id="btnEstop" class="button estop">E-STOP</button>
        <div class="buttons" style="margin-top:9px">
          <button id="btnLoopStart" class="button primary">开始闭环</button>
          <button id="btnLoopStop" class="button secondary">暂停闭环</button>
          <button id="btnStep" class="button violet">单步推理</button>
        </div>
        <div id="outputNote" class="notice">桥接状态未知</div>
      </section>
    </div>

    <!-- ==================== 右栏：监控 ==================== -->
    <div class="col">
      <section class="panel">
        <h2>当前送入模型的画面 <small>448x256 policy</small></h2>
        <div class="stage">
          <img id="frameImg" alt="当前帧" src="/api/frame.jpg">
          <div class="overlay">
            <div class="center-ring"></div>
            <div id="arrowX" class="arrow h"></div>
            <div id="arrowY" class="arrow v"></div>
            <div id="capX" class="arrow-cap">X 0.0</div>
            <div id="capY" class="arrow-cap">Y 0.0</div>
            <div id="wbar" class="wbar"><i id="wfill"></i></div>
            <div id="wlabel" class="wlabel">W 0/6</div>
            <div id="stopBadge" class="stopbadge hidden">STOP</div>
          </div>
        </div>
        <div class="metrics" style="margin-top:11px">
          <div class="metric"><span>帧源</span><strong id="mFrameSource">—</strong></div>
          <div class="metric"><span>帧龄</span><strong id="mFrameAge">—</strong></div>
          <div class="metric"><span>闭环</span><strong id="mLoop">—</strong></div>
          <div class="metric"><span>安全</span><strong id="mSafety">—</strong></div>
        </div>
      </section>

      <section class="panel">
        <h2>最新输出解析 <small>action_text / 物理量</small></h2>
        <div class="kv">
          <dt>action_text</dt><dd id="oAction">—</dd>
          <dt>x_mille / y_mille</dt><dd id="oMille">—</dd>
          <dt>x5 / y5</dt><dd id="oX5">—</dd>
          <dt>w_groups</dt><dd id="oW">—</dd>
          <dt>keys</dt><dd id="oKeys">—</dd>
          <dt>yaw_deg / correction</dt><dd id="oYaw">—</dd>
          <dt>pitch_deg / OSC Vertical</dt><dd id="oPitch">—</dd>
          <dt>forward / strafe</dt><dd id="oAxis">—</dd>
          <dt>parsed</dt><dd id="oParsed">—</dd>
          <dt>latency</dt><dd id="oLatency">—</dd>
        </div>
        <div class="chead"><span>think 原文</span><span id="thinkLen" class="muted"></span></div>
        <div id="oThink" class="think">—</div>
      </section>

      <section class="panel">
        <h2>性能遥测 <small>latency / cache</small></h2>
        <div class="metrics">
          <div class="metric"><span>p50 ms</span><strong id="mP50">—</strong></div>
          <div class="metric"><span>p95 ms</span><strong id="mP95">—</strong></div>
          <div class="metric"><span>max ms</span><strong id="mMax">—</strong></div>
          <div class="metric"><span>n</span><strong id="mN">—</strong></div>
          <div class="metric"><span>history_len</span><strong id="mHist">—</strong></div>
          <div class="metric"><span>evictions</span><strong id="mEvict">—</strong></div>
          <div class="metric"><span>cache 命中</span><strong id="mCache">—</strong></div>
          <div class="metric"><span>prompt_n / cache_n</span><strong id="mTok">—</strong></div>
        </div>
        <div class="chead"><span>最近动作日志</span><span id="logMeta" class="muted"></span></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>时间</th><th>源</th><th>action_text</th><th>x5/y5</th><th>W</th><th>yaw</th><th>pitch</th><th>ms</th><th>hist</th><th>发送</th></tr></thead>
            <tbody id="logBody"><tr><td colspan="10" class="muted">暂无记录</td></tr></tbody>
          </table>
        </div>
      </section>

      <section class="panel">
        <h2>VQA 提问 <small>单轮，无历史</small></h2>
        <div class="row one">
          <label class="field">问题
            <input id="inpVqa" type="text" placeholder="Is the path ahead blocked? Which side is more open?">
          </label>
        </div>
        <div class="row four">
          <label class="field">vqa_temperature
            <input id="inpVqaTemp" type="number" step="0.1" min="0" max="2" value="0.0">
          </label>
          <label class="field">presence_penalty
            <input id="inpVqaPresence" type="number" step="0.1" min="-2" max="2" value="1.0">
          </label>
          <label class="field">repeat_penalty
            <input id="inpVqaRepeat" type="number" step="0.05" min="0" max="2" value="1.1">
          </label>
          <label class="field">top_p / top_k
            <span style="display:flex;gap:6px">
              <input id="inpVqaTopP" type="number" step="0.05" min="0" max="1" value="0.8">
              <input id="inpVqaTopK" type="number" step="1" min="1" max="1000" value="20">
            </span>
          </label>
        </div>
        <div class="buttons">
          <button id="btnVqa" class="button primary">发送 VQA</button>
          <button id="btnApplyVqa" class="button secondary">应用 VQA 采样参数</button>
        </div>
        <div id="vqaCfgNote" class="notice">VQA 采样参数与动作通道完全独立：改它们不清动作历史，也不影响 act() 的硬约定采样。temperature=0 时仍会传 presence/repeat 惩罚（防中文复读）。</div>
        <div id="vqaNote" class="notice">—</div>
        <div id="vqaRaw" class="prompt-box" style="max-height:120px"></div>
      </section>
    </div>
  </div>
</div>
"""

HTML_JS = r"""
(function () {
  "use strict";
  var $ = function (id) { return document.getElementById(id); };
  var state = { config: null, loop: null, bridge: null };
  var tablesReady = false;

  function post(path, body) {
    return fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {})
    }).then(function (r) {
      return r.json().catch(function () { return { ok: false, error: "HTTP " + r.status }; })
        .then(function (j) { return { status: r.status, data: j }; });
    });
  }
  function get(path) {
    return fetch(path).then(function (r) { return r.json(); });
  }
  function say(el, text, kind) {
    var node = $(el);
    if (!node) { return; }
    node.textContent = text;
    node.className = "notice" + (kind ? " " + kind : "");
  }
  function fmt(v, digits) {
    if (v === null || v === undefined || v === "") { return "—"; }
    if (typeof v === "number") {
      return digits === undefined ? String(v) : v.toFixed(digits);
    }
    return String(v);
  }
  function badge(el, text, kind) {
    var node = $(el);
    if (!node) { return; }
    node.textContent = text;
    node.className = "badge" + (kind ? " " + kind : "");
  }

  // ------------------------------------------------------------ 初始化
  function buildSelects(st) {
    if (!tablesReady) {
      var grid = $("skillGrid");
      grid.innerHTML = "";
      (st.skills || ["GOTO", "FOLLOW_PATH", "PASS_BY", "LOOK_AT", "STOP", "EXPLORE"]).forEach(function (s) {
        var b = document.createElement("button");
        b.className = "skill";
        b.textContent = s;
        b.dataset.skill = s;
        b.addEventListener("click", function () { pickSkill(s); });
        grid.appendChild(b);
      });
      var hm = $("selHistoryMode");
      hm.innerHTML = "";
      (st.history_modes || ["append_only", "batch_evict", "sliding"]).forEach(function (m) {
        var o = document.createElement("option");
        o.value = m; o.textContent = m;
        hm.appendChild(o);
      });
      var ham = $("selHistActionMode");
      ham.innerHTML = "";
      (st.hist_action_modes || ["auto", "noop", "real"]).forEach(function (m) {
        var o = document.createElement("option");
        o.value = m;
        o.textContent = ({ auto: "auto（一律 NOOP，含 LOOK_AT）",
                          noop: "noop（全留图 + 动作置 NOOP）",
                          real: "real（保留真实历史动作）" })[m] || m;
        ham.appendChild(o);
      });
      var xdm = $("selXDecodeMode");
      if (xdm) {
        xdm.innerHTML = "";
        (st.x_decode_modes || ["greedy", "map5"]).forEach(function (m) {
          var o = document.createElement("option");
          o.value = m;
          o.textContent = ({ map5: "map5（条件式精确 5-Bin MAP）",
                            greedy: "greedy（原版单次贪心）" })[m] || m;
          xdm.appendChild(o);
        });
      }
      var gg = $("selGguf");
      gg.innerHTML = "";
      (st.gguf_options || []).forEach(function (g) {
        var o = document.createElement("option");
        o.value = g; o.textContent = g;
        gg.appendChild(o);
      });
      tablesReady = true;
    }
  }

  function applyState(st) {
    state = st;
    var cfg = st.config || {};
    state.config = cfg;
    state.loop = st.loop;
    state.bridge = st.bridge;
    if ($("inpServerUrl") !== document.activeElement) { $("inpServerUrl").value = cfg.server_url || ""; }
    if ($("inpTemp") !== document.activeElement) { $("inpTemp").value = cfg.temperature; }
    if ($("inpMaxTokens") !== document.activeElement) { $("inpMaxTokens").value = cfg.max_tokens; }
    if ($("inpHz") !== document.activeElement) { $("inpHz").value = cfg.hz; }
    if ($("inpNHistory") !== document.activeElement) { $("inpNHistory").value = cfg.n_history; }
    if ($("inpMaxTurns") !== document.activeElement) { $("inpMaxTurns").value = cfg.max_turns; }
    $("selHistoryMode").value = cfg.history_mode || "batch_evict";
    $("selHistActionMode").value = cfg.hist_action_mode || "auto";
    if ($("inpSendHold") !== document.activeElement) { $("inpSendHold").value = cfg.send_hold_ms; }
    if ($("inpForwardScale") !== document.activeElement) { $("inpForwardScale").value = cfg.forward_scale; }
    if ($("inpHardTurnFwdScale") && $("inpHardTurnFwdScale") !== document.activeElement) {
      $("inpHardTurnFwdScale").value = cfg.hard_turn_forward_scale;
    }
    if ($("selXDecodeMode") && cfg.x_decode_mode) {
      $("selXDecodeMode").value = cfg.x_decode_mode;
    }
    if ($("inpNegXBias") && $("inpNegXBias") !== document.activeElement) {
      $("inpNegXBias").value = cfg.neg_x_bias;
    }
    if ($("inpHmdRateHz") !== document.activeElement) { $("inpHmdRateHz").value = cfg.hmd_rate_hz; }
    if ($("selCadence") && cfg.cadence_ms !== undefined) {
      $("selCadence").value = String(cfg.cadence_ms);
    }
    if ($("inpVqaTemp") !== document.activeElement) { $("inpVqaTemp").value = cfg.vqa_temperature; }
    if ($("inpVqaPresence") !== document.activeElement) { $("inpVqaPresence").value = cfg.vqa_presence_penalty; }
    if ($("inpVqaRepeat") !== document.activeElement) { $("inpVqaRepeat").value = cfg.vqa_repeat_penalty; }
    if ($("inpVqaTopP") !== document.activeElement) { $("inpVqaTopP").value = cfg.vqa_top_p; }
    if ($("inpVqaTopK") !== document.activeElement) { $("inpVqaTopK").value = cfg.vqa_top_k; }
    if ($("inpYawTable") !== document.activeElement && cfg.yaw_table_list) {
      $("inpYawTable").value = cfg.yaw_table_list.join(",");
    }
    if ($("inpPitchTable") !== document.activeElement && cfg.pitch_table_list) {
      $("inpPitchTable").value = cfg.pitch_table_list.join(",");
    }
    $("chkDryRun").checked = !!cfg.dry_run;
    $("selBridgeMode").value = cfg.bridge_mode || "direct";
    if ($("inpHmdPort") !== document.activeElement) { $("inpHmdPort").value = cfg.hmd_port; }
    if ($("inpOscPort") !== document.activeElement) { $("inpOscPort").value = cfg.osc_port; }
    if ($("inpOscTarget") !== document.activeElement) { $("inpOscTarget").value = cfg.osc_target; }
    if ($("inpBackendUrl") !== document.activeElement) { $("inpBackendUrl").value = cfg.backend_url; }

    var pv = st.preview_prompt || {};
    var task = pv.task || {};
    document.querySelectorAll("#skillGrid .skill").forEach(function (b) {
      b.classList.toggle("active", b.dataset.skill === task.skill);
    });
    if ($("inpLandmark") !== document.activeElement) { $("inpLandmark").value = task.landmark || ""; }
    if ($("selSide") !== document.activeElement) { $("selSide").value = task.side || ""; }
    if ($("inpRemDist") !== document.activeElement) {
      $("inpRemDist").value = (task.rem_dist === null || task.rem_dist === undefined) ? "" : task.rem_dist;
    }
    $("outSystem").textContent = pv.system_prompt || "—";
    $("outUser").textContent = pv.user_text || "—";
    $("promptMeta").textContent = "history=" + fmt(pv.history_len) +
      "  objective=" + (pv.custom_objective ? "自定义" : "标准") +
      "  system=" + (pv.custom_system_prompt ? "自定义" : "标准");

    // 遥测
    var s = st.stats || {};
    $("mP50").textContent = fmt(s.p50, 1);
    $("mP95").textContent = fmt(s.p95, 1);
    $("mMax").textContent = fmt(s.max, 1);
    $("mN").textContent = fmt(s.n);
    $("mHist").textContent = fmt(s.history_len);
    $("mEvict").textContent = fmt(s.evictions);
    $("mCache").textContent = (s.cache_hit_rate === null || s.cache_hit_rate === undefined)
      ? "—" : (100 * s.cache_hit_rate).toFixed(1) + "%";
    var la = st.last_action || {};
    $("mTok").textContent = fmt(la.prompt_n) + " / " + fmt(la.cache_n);

    var col = st.collector || {};
    $("mFrameSource").textContent = (col.kind || "—");
    $("mFrameAge").textContent = (col.frame_age_ms === null || col.frame_age_ms === undefined)
      ? "—" : Math.round(col.frame_age_ms) + "ms";

    var loop = st.loop || {};
    badge("badgeLoop", loop.running ? "闭环 运行 " + (loop.hz || 0) + "Hz" : "闭环 停止",
      loop.running ? "ok" : "");
    $("mLoop").textContent = loop.running ? (loop.steps + " 步") : "停止";

    var bridge = st.bridge || {};
    var bridgeOk = bridge.available !== false;
    badge("badgeBridge", "桥接 " + (bridgeOk ? (bridge.mode || "ok") : "不可用"),
      bridgeOk ? "ok" : "bad");
    badge("badgeDry", cfg.dry_run ? "DRY-RUN" : "实机输出", cfg.dry_run ? "warn" : "bad");
    $("mSafety").textContent = cfg.dry_run ? "dry" : "LIVE";
    $("mSafety").style.color = cfg.dry_run ? "var(--warning)" : "var(--danger)";

    say("outputNote", "桥接: mode=" + fmt(bridge.mode) + "  dry_run=" + bridge.dry_run +
      "  sent=" + fmt(bridge.sent) + (bridge.reason ? ("  注意: " + bridge.reason) : ""),
      bridgeOk ? "" : "warn");
    // 与 HTML 里的静态提示保持同一份文案：漏列 hist_action_mode 会让人以为它是软参数。
    say("paramsNote", "结构性参数（URL / history_mode / hist_action_mode / n_history / max_turns / hist_img / append_hist_img）改动会清空历史；软参数（温度、VQA 采样等）就地生效。",
      "");

    var sz = st.serverz || {};
    var md = st.paths || {};
    badge("badgeModel", "模型 " + (sz.running ? ("运行 pid " + sz.pid) : "未托管"),
      sz.running ? "ok" : "");
    say("serverz", "", "");
    var note = "serverz: " + (sz.running ? ("运行中 pid=" + sz.pid + " 端口 " + sz.port)
      : ("未由本页托管（端口 " + fmt(sz.port) + "）"));
    if (sz.last_error) { note += "  最近错误: " + sz.last_error; }
    if (sz.model) { note += "  权重: " + String(sz.model).split(/[\\/]/).pop(); }
    else if (md.model_gguf) { note += "  默认权重: " + String(md.model_gguf).split(/[\\/]/).pop(); }
    say("serverzNote", note, sz.running ? "ok" : "");

    var src = st.collector || {};
    var avail = st.source_availability || {};
    var srcNote = "采集源: " + (src.kind || "?") + (src.label ? ("  " + src.label) : "");
    if (src.error) { srcNote += "  错误: " + src.error; }
    if (src.dir) { srcNote += "  目录: " + src.dir + " (" + fmt(src.frames) + " 帧)"; }
    if (src.width) { srcNote += "  原始尺寸 " + src.width + "x" + src.height; }
    say("sourceNote", srcNote, src.error ? "bad" : "");

    var last = st.last_action;
    if (last) { renderAction(last); }
    renderLog(st.log || []);
    updateFrame();
  }

  function updateFrame() {
    var img = $("frameImg");
    img.src = "/api/frame.jpg?t=" + Date.now();
  }

  // ------------------------------------------------------------ 动作可视化
  function renderAction(a) {
    $("oAction").textContent = a.action_text || "—";
    $("oMille").textContent = fmt(a.x_mille, 1) + " / " + fmt(a.y_mille, 1);
    $("oX5").textContent = fmt(a.x5) + " / " + fmt(a.y5);
    $("oW").textContent = fmt(a.w_groups) + " / 6";
    $("oKeys").textContent = (a.keys && a.keys.length) ? a.keys.join(" ") : "(无)";
    $("oYaw").textContent = fmt(a.yaw_deg, 1) + "° / " + fmt(a.correction_deg, 1) + "°";
    $("oPitch").textContent = fmt(a.pitch_deg, 1) + "° / " + fmt(a.pitch_deg, 1);
    $("oAxis").textContent = fmt(a.forward_axis, 2) + " / " + fmt(a.strafe_axis, 2) +
      (a.backward ? "  (backward)" : "");
    $("oParsed").textContent = (a.parsed ? "ok" : "未解析") +
      "  strict=" + (a.parsed_strict ? "是" : "否") + "  lenient=" + (a.parsed_lenient ? "是" : "否");
    $("oLatency").textContent = fmt(a.latency_ms, 1) + " ms  cache_n=" + fmt(a.cache_n) +
      "  prompt_n=" + fmt(a.prompt_n);
    var think = a.think || "";
    $("oThink").textContent = think || "(空)";
    $("thinkLen").textContent = think.length + " 字符";

    var stage = document.querySelector(".stage");
    var w = stage ? stage.clientWidth : 448;
    var h = stage ? stage.clientHeight : 256;
    var xm = Number(a.x_mille || 0);
    var ym = Number(a.y_mille || 0);
    var ax = $("arrowX");
    var pct = Math.min(40, Math.abs(xm) / 160 * 26);
    ax.style.width = (w * pct / 100).toFixed(1) + "px";
    ax.style.transform = xm < 0 ? "rotate(180deg)" : "rotate(0deg)";
    ax.className = "arrow h" + (xm < 0 ? " neg" : "");
    var ay = $("arrowY");
    var pctY = Math.min(34, Math.abs(ym) / 160 * 24);
    ay.style.height = (h * pctY / 100).toFixed(1) + "px";
    ay.style.transform = ym < 0 ? "rotate(180deg)" : "rotate(0deg)";
    ay.className = "arrow v" + (ym < 0 ? " neg" : "");
    $("capX").textContent = "X " + xm.toFixed(1);
    $("capY").textContent = "Y " + ym.toFixed(1) + (ym === 0 ? "" : (ym < 0 ? " ↑抬头" : " ↓低头"));

    var wg = Number(a.w_groups || 0);
    $("wfill").style.width = Math.max(0, Math.min(100, wg / 6 * 100)) + "%";
    $("wlabel").textContent = "W " + wg + "/6";
    $("stopBadge").classList.toggle("hidden", !a.stop);
  }

  function renderLog(items) {
    var body = $("logBody");
    $("logMeta").textContent = items.length ? (items.length + " 条（最近在下）") : "";
    if (!items.length) {
      body.innerHTML = "<tr><td colspan=\"10\" class=\"muted\">暂无记录</td></tr>";
      return;
    }
    var rows = items.slice().reverse().map(function (it) {
      return "<tr>" +
        "<td class=\"mono\">" + escapeHtml(it.ts) + "</td>" +
        "<td>" + escapeHtml(it.src || "") + "</td>" +
        "<td class=\"mono" + (it.error ? " err" : "") + "\">" +
          escapeHtml(it.error ? ("ERR " + it.error) : (it.action_text || "")) + "</td>" +
        "<td>" + fmt(it.x5) + "/" + fmt(it.y5) + "</td>" +
        "<td>" + fmt(it.w_groups) + "</td>" +
        "<td>" + fmt(it.yaw_deg, 1) + "</td>" +
        "<td>" + fmt(it.pitch_deg, 1) + "</td>" +
        "<td>" + fmt(it.latency_ms, 0) + "</td>" +
        "<td>" + fmt(it.history_len) + "</td>" +
        "<td>" + (it.sent === null || it.sent === undefined ? "—" : (it.sent ? "ok" : "×")) + "</td>" +
        "</tr>";
    });
    body.innerHTML = rows.join("");
  }

  function escapeHtml(v) {
    return String(v === null || v === undefined ? "" : v)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ------------------------------------------------------------ 交互
  var pendingSkill = null;
  function pickSkill(s) {
    pendingSkill = s;
    document.querySelectorAll("#skillGrid .skill").forEach(function (b) {
      b.classList.toggle("active", b.dataset.skill === s);
    });
    applyTask(false);
  }

  function taskBody() {
    var body = {
      skill: pendingSkill || (state.preview_prompt && state.preview_prompt.task
        ? state.preview_prompt.task.skill : "GOTO"),
      landmark: $("inpLandmark").value,
      side: $("selSide").value
    };
    var rem = $("inpRemDist").value.trim();
    body.rem_dist = rem === "" ? null : Number(rem);
    return body;
  }

  function promptFields(body) {
    var mode = document.querySelector("input[name=pmode]:checked").value;
    var text = $("inpCustom").value;
    if (mode === "objective") {
      body.custom_objective = text;
      body.custom_system_prompt = "";
    } else if (mode === "system") {
      body.custom_system_prompt = text;
      body.custom_objective = "";
    } else {
      body.custom_objective = "";
      body.custom_system_prompt = "";
    }
    return body;
  }

  function applyTask(alsoPrompt) {
    var body = taskBody();
    post("/api/task", body).then(function (r) {
      if (r.status !== 200 || !r.data.ok) {
        say("sourceNote", "任务板应用失败: " + (r.data.error || r.status), "bad");
      }
      return refresh();
    }).catch(function (e) { say("sourceNote", "任务板请求失败: " + e, "bad"); });
  }

  function preview() {
    var body = promptFields(taskBody());
    return post("/api/preview", body).then(function (r) {
      if (r.data && r.data.system_prompt) {
        $("outSystem").textContent = r.data.system_prompt;
        $("outUser").textContent = r.data.user_text || "—";
        $("promptMeta").textContent = r.data.differs_from_active
          ? "预览（与当前生效不同）" : "预览（与当前生效一致）";
      } else if (r.data && r.data.error) {
        $("outSystem").textContent = "预览失败: " + r.data.error;
      }
    });
  }

  function refresh() {
    return get("/api/state").then(function (st) {
      buildSelects(st);
      applyState(st);
    }).catch(function () {
      badge("badgeModel", "模型 连接失败", "bad");
    });
  }

  // 绑定
  $("btnRefresh").addEventListener("click", refresh);
  $("btnHealth").addEventListener("click", function () {
    post("/api/health", {}).then(function (r) {
      var d = r.data || {};
      say("serverzNote", d.ok ? ("健康检查通过: " + fmt(d.url) + "  status=" + fmt(d.status))
        : ("健康检查失败: " + fmt(d.error) + "  (" + fmt(d.url) + ")"), d.ok ? "ok" : "bad");
    });
  });
  $("btnWarmup").addEventListener("click", function () {
    say("serverzNote", "Warmup 中…（首帧 ViT 会慢一点）", "warn");
    post("/api/warmup", {}).then(function (r) {
      var d = r.data || {};
      say("serverzNote", d.ok ? ("Warmup 完成 " + fmt(d.latency_ms, 0) + " ms")
        : ("Warmup 失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  $("btnServerzStart").addEventListener("click", function () {
    say("serverzNote", "正在拉起 serverz.exe…", "warn");
    post("/api/serverz/start", {
      model: "tools/llama.cpp/gguf/" + $("selGguf").value,
      ctx: Number($("inpCtx").value || 8192)
    }).then(function (r) {
      var d = r.data || {};
      say("serverzNote", d.ok ? ("serverz 已启动 pid=" + fmt(d.pid) + "（模型加载需要时间，先点健康检查）")
        : ("启动失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  $("btnServerzStop").addEventListener("click", function () {
    post("/api/serverz/stop", {}).then(function (r) {
      var d = r.data || {};
      say("serverzNote", d.ok ? "serverz 已停止" : ("停止失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });

  $("btnApplyTask").addEventListener("click", function () { applyTask(false); });
  $("btnApplyPrompt").addEventListener("click", function () {
    var body = promptFields(taskBody());
    post("/api/task", body).then(function (r) {
      var d = r.data || {};
      say("paramsNote", d.ok
        ? ("提示词已应用（system 变化=" + (d.system_prompt_changed ? "是" : "否") +
           " 历史已清=" + (d.history_reset ? "是" : "否") + "）")
        : ("应用失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  $("btnResetPrompt").addEventListener("click", function () {
    document.querySelector("input[name=pmode][value=standard]").checked = true;
    $("inpCustom").value = "";
    var body = taskBody();
    body.custom_objective = "";
    body.custom_system_prompt = "";
    post("/api/task", body).then(function () { refresh(); preview(); });
  });
  $("btnResetHistory").addEventListener("click", function () {
    post("/api/reset_history", {}).then(function (r) {
      var d = r.data || {};
      say("paramsNote", d.ok ? ("历史已清空，当前 history_len=" + fmt(d.history_len))
        : ("重置失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  document.querySelectorAll("input[name=pmode]").forEach(function (r) {
    r.addEventListener("change", preview);
  });
  $("inpCustom").addEventListener("input", function () {
    clearTimeout(window.__prevTimer);
    window.__prevTimer = setTimeout(preview, 400);
  });

  // 节拍切换 -> 自动填对应的 yaw/pitch 表（用户仍可再手改）
  var CADENCE_TABLES = {
    "200": { yaw: "-12,-5,0,5,12", pitch: "-10,-4,0,4,10" },
    "400": { yaw: "-24,-8,0,8,24", pitch: "-15,-6,0,6,15" }
  };
  if ($("selCadence")) {
    $("selCadence").addEventListener("change", function () {
      var t = CADENCE_TABLES[$("selCadence").value];
      if (t) {
        $("inpYawTable").value = t.yaw;
        $("inpPitchTable").value = t.pitch;
      }
    });
  }

  $("btnApplyParams").addEventListener("click", function () {
    var body = {
      temperature: Number($("inpTemp").value),
      max_tokens: Number($("inpMaxTokens").value),
      hz: Number($("inpHz").value),
      history_mode: $("selHistoryMode").value,
      hist_action_mode: $("selHistActionMode").value,
      n_history: Number($("inpNHistory").value),
      max_turns: Number($("inpMaxTurns").value),
      send_hold_ms: Number($("inpSendHold").value),
      forward_scale: Number($("inpForwardScale").value),
      hard_turn_forward_scale: Number($("inpHardTurnFwdScale").value),
      x_decode_mode: $("selXDecodeMode").value,
      neg_x_bias: Number($("inpNegXBias").value),
      hmd_rate_hz: Number($("inpHmdRateHz").value),
    cadence_ms: Number($("selCadence").value),
      yaw_table: $("inpYawTable").value.split(",").map(Number),
      pitch_table: $("inpPitchTable").value.split(",").map(Number)
    };
    post("/api/config", body).then(function (r) {
      var d = r.data || {};
      if (r.status !== 200 || !d.ok) {
        say("paramsNote", "参数应用失败: " + fmt(d.error), "bad");
      } else {
        say("paramsNote", "参数已应用" + (d.history_reset ? ("；" + (d.reset_reason || "历史已清空")) : "；历史保持不变"),
          "ok");
      }
      refresh();
    });
  });
  $("btnResetTables").addEventListener("click", function () {
    var def = (state.default_tables || { yaw: [-12, -5, 0, 5, 12], pitch: [-10, -4, 0, 4, 10] });
    $("inpYawTable").value = def.yaw.join(",");
    $("inpPitchTable").value = def.pitch.join(",");
    post("/api/config", { yaw_table: def.yaw, pitch_table: def.pitch }).then(function () { refresh(); });
  });

  $("btnApplySource").addEventListener("click", function () {
    var kind = document.querySelector("input[name=srckind]:checked").value;
    post("/api/source", { kind: kind, path: $("inpSourcePath").value })
      .then(function (r) {
        var d = r.data || {};
        say("sourceNote", d.ok ? ("采集源已切换到 " + fmt(d.kind)) : ("切换失败: " + fmt(d.error)),
          d.ok ? "ok" : "bad");
        refresh();
      });
  });
  $("btnGrabFrame").addEventListener("click", function () {
    post("/api/frame", {}).then(function (r) {
      var d = r.data || {};
      say("sourceNote", d.ok
        ? ("抓到一帧 " + fmt(d.width) + "x" + fmt(d.height) + "  源=" + fmt(d.source))
        : ("抓帧失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  $("inpUpload").addEventListener("change", function () {
    var file = this.files && this.files[0];
    if (!file) { return; }
    var reader = new FileReader();
    reader.onload = function () {
      var dataUrl = String(reader.result || "");
      post("/api/upload", { image: dataUrl }).then(function (r) {
        var d = r.data || {};
        say("sourceNote", d.ok ? ("已上传 " + fmt(d.width) + "x" + fmt(d.height))
          : ("上传失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
        refresh();
      });
    };
    reader.readAsDataURL(file);
  });

  $("chkDryRun").addEventListener("change", function () {
    post("/api/dry_run", { dry_run: this.checked }).then(function () { refresh(); });
  });
  $("btnApplyOutput").addEventListener("click", function () {
    post("/api/config", {
      bridge_mode: $("selBridgeMode").value,
      hmd_port: Number($("inpHmdPort").value),
      osc_port: Number($("inpOscPort").value),
      osc_target: $("inpOscTarget").value,
      backend_url: $("inpBackendUrl").value
    }).then(function (r) {
      var d = r.data || {};
      say("outputNote", d.ok ? "输出配置已应用（桥接已按新参数重建）"
        : ("应用失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  $("btnPitchReset").addEventListener("click", function () {
    post("/api/pitch_reset", {}).then(function (r) {
      var d = r.data || {};
      say("outputNote", d.ok ? "视角已回平" : ("回平失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  $("btnEstop").addEventListener("click", function () {
    post("/api/estop", {}).then(function (r) {
      var d = r.data || {};
      say("outputNote", d.ok ? "E-STOP 已触发（全部动作归零）"
        : ("E-STOP 调用失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  $("btnLoopStart").addEventListener("click", function () {
    post("/api/loop/start", { hz: Number($("inpHz").value) }).then(function (r) {
      var d = r.data || {};
      say("outputNote", d.ok ? ("闭环已启动 " + fmt((d.loop || {}).hz) + " Hz")
        : ("启动失败: " + fmt(d.error)), d.ok ? "ok" : "bad");
      refresh();
    });
  });
  $("btnLoopStop").addEventListener("click", function () {
    post("/api/loop/stop", {}).then(function () { refresh(); });
  });
  $("btnStep").addEventListener("click", function () {
    var noSend = $("chkNoSend").checked;
    post("/api/step", { send: !noSend }).then(function (r) {
      var d = r.data || {};
      if (d.log_entry && d.log_entry.error) {
        say("outputNote", "单步失败: " + d.log_entry.error, "bad");
      } else if (d.action) {
        say("outputNote", "单步完成 " + fmt(d.wall_ms, 0) + " ms" +
          (noSend ? "（仅推理）" : ""), "ok");
        renderAction(d.action);
      }
      refresh();
    });
  });

  $("btnApplyVqa").addEventListener("click", function () {
    var cfg = state.config || {};
    post("/api/config", {
      vqa_temperature: Number($("inpVqaTemp").value),
      vqa_presence_penalty: Number($("inpVqaPresence").value),
      vqa_repeat_penalty: Number($("inpVqaRepeat").value),
      vqa_top_p: Number($("inpVqaTopP").value),
      vqa_top_k: Number($("inpVqaTopK").value)
    }).then(function (r) {
      var d = r.data || {};
      if (!d.ok) { say("vqaCfgNote", "应用失败: " + fmt(d.error || r.error), "bad"); return; }
      say("vqaCfgNote", "VQA 采样参数已生效（history_reset=" + fmt(d.history_reset) + "，应为 false）", "ok");
      refresh();
    });
  });

  $("btnVqa").addEventListener("click", function () {
    var q = $("inpVqa").value.trim();
    if (!q) { say("vqaNote", "请先填写问题", "warn"); return; }
    say("vqaNote", "VQA 推理中…", "warn");
    post("/api/vqa", { question: q }).then(function (r) {
      var d = r.data || {};
      if (!d.ok) {
        say("vqaNote", "VQA 失败: " + fmt(d.error), "bad");
        $("vqaRaw").textContent = "";
        return;
      }
      say("vqaNote", "answer: " + fmt(d.answer) + "   side=" + fmt(d.pred_side) +
        "   latency=" + fmt(d.latency_ms, 0) + " ms" +
        (d.action_leak ? "   ⚠ 动作泄漏" : ""), d.action_leak ? "warn" : "ok");
      $("vqaRaw").textContent = d.raw || "";
    });
  });

  // 定时轮询
  refresh();
  setInterval(refresh, 1500);
  setInterval(updateFrame, 2000);
  window.addEventListener("resize", function () {
    if (state.last_action) { renderAction(state.last_action); }
  });
})();
"""

HTML_PAGE = HTML_PAGE + "\n<script>\n" + HTML_JS + "\n</script>\n</body>\n</html>\n"

_HTML_BYTES = HTML_PAGE.encode("utf-8")

# ---------------------------------------------------------------- HTTP 层
_NO_CACHE = "no-store, no-cache, must-revalidate, max-age=0"

class Handler(BaseHTTPRequestHandler):
    """极简路由：只认表里列出的路径，别的都 404。"""

    server_version = "G5TestUI/1.0"
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------ 基础
    def log_message(self, fmt, *args):  # noqa: A003 - 保持签名
        if self.path and self.path.startswith("/api/"):
            return  # 轮询太多，别刷屏
        sys.stderr.write("[g5testui] %s - %s\n" % (self.address_string(), fmt % args))

    @property
    def app(self):
        return self.server.app

    def _send(self, status, body, content_type, extra=None):
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", _NO_CACHE)
        self.send_header("Pragma", "no-cache")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status, payload):
        # ensure_ascii=True: 纯 ASCII 响应，控制台里中文是转义，浏览器照常解码。
        body = json.dumps(payload, ensure_ascii=True, default=_json_default).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status, message, **extra):
        payload = {"ok": False, "error": str(message)}
        payload.update(extra)
        self._json(status, payload)

    def _read_json(self):
        length = self.headers.get("Content-Length")
        if not length:
            return {}
        try:
            total = int(length)
        except (TypeError, ValueError):
            raise BadRequest("Content-Length 非法")
        if total < 0 or total > 256 * 1024 * 1024:
            raise BadRequest("body 过大或长度非法: %d" % total)
        raw = self.rfile.read(total)
        if not raw:
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except UnicodeDecodeError:
            raise BadRequest("body 必须是 UTF-8")
        except json.JSONDecodeError as exc:
            raise BadRequest("JSON 解析失败: %s" % exc)
        if not isinstance(payload, dict):
            raise BadRequest("body 必须是 JSON 对象")
        return payload

    # ------------------------------------------------------------ GET
    def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler 约定
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html", "/ui"):
                self._send(200, _HTML_BYTES, "text/html; charset=utf-8")
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            elif path == "/api/state":
                self._json(200, self.app.state())
            elif path == "/api/frame.jpg":
                self._send(200, self.app.frame_jpeg(), "image/jpeg",
                           extra={"X-Frame-Time": "%.3f" % time.time()})
            elif path == "/api/log":
                self._json(200, self.app.log_tail(LOG_TAIL))
            elif path == "/api/health":
                self._json(200, self.app.health())
            else:
                self._error(404, "未知路径: %s" % path)
        except BadRequest as exc:
            self._error(400, exc)
        except Exception as exc:  # noqa: BLE001 - 兜底，别让浏览器看到裸栈
            traceback.print_exc()
            self._error(500, "%s: %s" % (type(exc).__name__, exc))

    # ------------------------------------------------------------ POST
    def do_POST(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json()
            self._route(path, payload)
        except BadRequest as exc:
            self._error(400, exc)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(500, "%s: %s" % (type(exc).__name__, exc))

    def _route(self, path, payload):
        app = self.app
        if path == "/api/config":
            self._json(200, app.update_config(payload))
        elif path == "/api/task":
            self._json(200, app.set_task(payload))
        elif path == "/api/preview":
            self._json(200, app.preview(payload))
        elif path == "/api/reset_history":
            self._json(200, app.reset_history())
        elif path == "/api/health":
            self._json(200, app.health())
        elif path == "/api/warmup":
            self._json(200, app.warmup())
        elif path == "/api/serverz/start":
            self._json(200, app.serverz_start(payload))
        elif path == "/api/serverz/stop":
            self._json(200, app.serverz_stop())
        elif path == "/api/source":
            res = app.set_source(payload)
            self._json(200 if res.get("ok") else 400, res)
        elif path == "/api/upload":
            res = app.set_upload(payload)
            self._json(200, res)
        elif path == "/api/frame":
            self._json(200, app.grab_frame())
        elif path == "/api/step":
            res = app.step(send=_as_bool(payload.get("send", True), "send") if "send" in payload else True,
                           source="manual")
            self._json(200, res)
        elif path == "/api/loop/start":
            self._json(200, app.loop_start(payload))
        elif path == "/api/loop/stop":
            self._json(200, app.loop_stop())
        elif path == "/api/vqa":
            self._json(200, app.ask_vqa(payload))
        elif path == "/api/estop":
            self._json(200, app.bridge_call("emergency_stop"))
        elif path == "/api/pitch_reset":
            self._json(200, app.bridge_call("reset_pitch"))
        elif path == "/api/dry_run":
            self._json(200, app.set_dry_run(payload))
        elif path in ("/api/shutdown", "/api/stop"):
            self._json(200, {"ok": True, "stopping": True})
            threading.Thread(target=self.server.shutdown, name="g5-shutdown",
                             daemon=True).start()
        else:
            self._error(404, "未知路径: %s" % path)

class AppServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, app):
        super().__init__(address, handler)
        self.app = app

# ---------------------------------------------------------------- 入口
def build_app(*, server_url=None, log_path=None):
    return App(server_url=server_url, log_path=log_path)

def serve(*, host="127.0.0.1", port=18200, server_url=None, open_browser=False,
          log_path=None, quiet=False):
    app = build_app(server_url=server_url, log_path=log_path)
    try:
        httpd = AppServer((host, int(port)), Handler, app)
    except OSError as exc:
        app.shutdown()
        raise SystemExit("端口 %s:%s 绑定失败: %s" % (host, port, exc))
    bound_port = httpd.server_address[1]

    def _cleanup():
        app.shutdown()
        try:
            httpd.server_close()
        except Exception:  # noqa: BLE001
            pass

    atexit.register(_cleanup)
    url = "http://%s:%d/" % (host, bound_port)
    if not quiet:
        sys.stderr.write("[g5testui] 服务已启动: %s\n" % url)
        sys.stderr.write("[g5testui] 输出桥: %s\n"
                         % ("可用" if _bridge_mod is not None
                            else ("不可用（%s）" % (BRIDGE_IMPORT_ERROR,))))
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        _cleanup()
        try:
            atexit.unregister(_cleanup)
        except Exception:  # noqa: BLE001
            pass
    return 0

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="G5-v5 独立 Web 测试台（单文件，纯标准库 http.server）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18200)
    parser.add_argument("--server-url", default=None,
                        help="inferzero 服务地址，默认 http://127.0.0.1:18100")
    parser.add_argument("--open", action="store_true", help="启动后用浏览器打开")
    parser.add_argument("--log", default=None, help="serverz.exe 日志路径")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    return serve(host=args.host, port=args.port, server_url=args.server_url,
                 open_browser=bool(args.open), log_path=args.log, quiet=args.quiet)

if __name__ == "__main__":
    raise SystemExit(main())

