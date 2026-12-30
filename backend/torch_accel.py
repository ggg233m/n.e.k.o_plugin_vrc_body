# -*- coding: utf-8 -*-
"""LAS2 的 torch 设备抽象：NVIDIA CUDA / Intel XPU 二选一，两边走同一条推理路径。

为什么单独一个模块
------------------
``stereo_backend``（推理）与 ``las2_aoti``（编包）都要回答同样几个问题：用哪块卡、
显存上限给多少、哪些报错代表设备上下文已经坏了。写两份就会漂。

⚠️ **顶层不得 import torch**：主后端（``.venv``）没有 torch，也会 import 本模块来回答
「``.venv_las`` 里装的是哪种 torch」（见 :func:`installed_device_type`）。

环境变量
--------
* ``NEKO_LAS_DEVICE``：``auto``（默认）/ ``cuda`` / ``cuda:1`` / ``xpu`` / ``xpu:0`` / ``cpu``。
  ``auto`` = 有 CUDA 用 CUDA，否则 XPU。``cpu`` 只给测试用（一帧几秒），auto 永远不会选它。
* ``NEKO_LAS_MEM_GB``：单进程显存上限（GB，默认 4.2）；``0`` = 不限。
* ``NEKO_LAS_XPU_MEM_FRACTION``：XPU 上的旧变量，继续有效（只作用于 XPU）。
"""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import sys
import threading
from dataclasses import dataclass
from typing import Any

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE_TYPES = ("cuda", "xpu", "cpu")

# LAS2 自己占约 2.3 GB（1080 档，XPU 实测）；4.2 GB 是原来 A770 16 GB × 0.25 的绝对值。
# 必须按绝对值给而不是沿用 0.25 这个比例：8 GB 卡上 0.25 = 2 GB，比模型本身还小，必 OOM。
DEFAULT_MEM_GB = 4.2
# 小显存卡上的比例上限：剩下的要留给 VRChat / SteamVR。
MAX_MEM_FRACTION = 0.8

# 命中这些子串 = 设备上下文已损坏或显存耗尽，worker 必须关掉重来，留着只会白占显存。
_FATAL_TOKENS = (
    # 两边通用
    "out of memory", "device_lost", "device lost",
    # Intel Level-Zero
    "ur_result_error_", "level_zero",
    # NVIDIA：torch 的 RuntimeError / AcceleratorError 都带 "CUDA error: ..."
    "cuda error", "cudnn error", "cuda_error_", "cudnn_status_", "gpu is lost",
    "unable to find an engine to execute",
)


@dataclass(frozen=True)
class AccelDevice:
    type: str
    index: int = 0

    def __str__(self) -> str:
        return self.type if self.type == "cpu" else f"{self.type}:{self.index}"


def requested_device() -> AccelDevice | None:
    """解析 ``NEKO_LAS_DEVICE``；``auto`` / 未设返回 None，写错直接抛（别悄悄换卡）。"""
    raw = (os.environ.get("NEKO_LAS_DEVICE") or "auto").strip().lower()
    if raw in ("", "auto"):
        return None
    kind, sep, idx = raw.partition(":")
    if kind not in DEVICE_TYPES or (sep and not (idx.isascii() and idx.isdigit())) or (kind == "cpu" and sep):
        raise ValueError(
            f"NEKO_LAS_DEVICE={raw!r} 无效（可选 auto / cuda / cuda:N / xpu / xpu:N / cpu）")
    return AccelDevice(kind, int(idx) if sep else 0)


# ---- 不 import torch 的探测（主后端用）-------------------------------------------
_FLAVOR_LOCK = threading.Lock()
_FLAVOR_CACHE: dict[tuple[str, int], tuple[str | None, str | None, str | None]] = {}
_CUDA_CAPS_PROBED = False
_CUDA_CAPS_CACHE: tuple[str, ...] = ()


def site_packages_of(python_exe: str) -> list[str]:
    """由解释器路径推 site-packages（venv 布局；Windows ``Lib``、POSIX ``lib/pythonX.Y``）。"""
    python_exe = shutil.which(python_exe) or python_exe
    root = os.path.dirname(os.path.dirname(os.path.abspath(python_exe)))
    out = [os.path.join(root, "Lib", "site-packages"),
           # 非 venv 的 Windows 安装：python.exe 直接在根目录
           os.path.join(os.path.dirname(os.path.abspath(python_exe)), "Lib", "site-packages")]
    lib = os.path.join(root, "lib")
    try:
        out.extend(os.path.join(lib, n, "site-packages")
                   for n in sorted(os.listdir(lib)) if n.startswith("python"))
    except OSError:
        pass
    return [p for p in dict.fromkeys(out) if os.path.isdir(p)]


def _torch_info(python_exe: str) -> tuple[str | None, str | None, str | None]:
    """读目标解释器的 ``torch/version.py``：``(设备类型, 工具链版本, torch 版本)``，没装就全是 None。

    不起子进程、不 import torch：状态接口会被 UI 反复轮询，而 ``import torch`` 要好几秒。
    """
    for sp in site_packages_of(python_exe):
        path = os.path.join(sp, "torch", "version.py")
        try:
            key = (path, os.stat(path).st_mtime_ns)
        except OSError:
            continue
        with _FLAVOR_LOCK:
            if key in _FLAVOR_CACHE:
                return _FLAVOR_CACHE[key]
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError:
            continue
        def value(name: str, text: str = text) -> str | None:
            m = re.search(rf"^{name}\b[^=\n]*=\s*['\"]([^'\"]+)['\"]", text, re.M)
            return m.group(1) if m else None

        kind = next((k for k in ("cuda", "xpu") if value(k)), None)
        res = (kind, value(kind) if kind else None, value("__version__"))
        with _FLAVOR_LOCK:
            _FLAVOR_CACHE[key] = res
        return res
    return None, None, None


def torch_build_of(python_exe: str) -> tuple[str | None, str | None]:
    """目标解释器里 torch 的 ``(设备类型, 工具链版本)``，如 ``("cuda", "13.0")``。"""
    return _torch_info(python_exe)[:2]


def torch_version_of(python_exe: str) -> str | None:
    """目标解释器里 torch 的完整版本，如 ``"2.14.1+cu130"``；没装或读不出就是 None。"""
    return _torch_info(python_exe)[2]


def las2_python() -> str:
    """LAS2 / 编包子进程用哪个解释器：``NEKO_LAS_PYTHON`` > ``.venv_las`` > 当前解释器。"""
    explicit = os.environ.get("NEKO_LAS_PYTHON")
    if explicit:
        return shutil.which(explicit) or explicit
    for rel in (os.path.join(".venv_las", "Scripts", "python.exe"),
                os.path.join(".venv_las", "bin", "python")):
        cand = os.path.join(PROJECT_DIR, rel)
        if os.path.isfile(cand):
            return cand
    return sys.executable


def nvidia_present() -> bool:
    """这台机器有没有 NVIDIA 驱动（只看驱动文件，不调用它）。"""
    if os.name == "nt":
        root = os.environ.get("SystemRoot", r"C:\Windows")
        return os.path.isfile(os.path.join(root, "System32", "nvcuda.dll"))
    return os.path.exists("/proc/driver/nvidia/version") or shutil.which("nvidia-smi") is not None


def _probe_cuda_caps() -> tuple[str, ...]:
    """用 ``nvidia-smi`` 一次性读出各 N 卡的 SM 架构（如 ``sm_86``）；不可用时返回空元组。"""
    global _CUDA_CAPS_PROBED, _CUDA_CAPS_CACHE
    with _FLAVOR_LOCK:
        if _CUDA_CAPS_PROBED:
            return _CUDA_CAPS_CACHE
    caps: list[str] = []
    smi = shutil.which("nvidia-smi")
    if smi and nvidia_present():
        import subprocess
        kw: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 5.0}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"], **kw)
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = line.strip().split(".")
                    if len(parts) == 2 and all(p.isascii() and p.isdigit() for p in parts):
                        caps.append(f"sm_{int(parts[0])}{int(parts[1])}")
                    else:
                        # 保留占位，避免 [N/A] 等不可解析行导致后续物理 GPU 序号错位。
                        caps.append("")
        except Exception:  # noqa: BLE001 - 探测失败不影响状态查询
            pass
    res = tuple(caps)
    if not all(res) or not res:
        return res  # 驱动暂不可用或部分卡未就绪，允许下次重试。
    with _FLAVOR_LOCK:
        _CUDA_CAPS_CACHE = res
        _CUDA_CAPS_PROBED = True
    return res


def _visible_cuda_physical_index(logical_idx: int, total: int) -> int | None:
    """按 ``CUDA_VISIBLE_DEVICES`` 把逻辑卡号映成物理卡号；无法可靠映射时返回 None。"""
    if logical_idx < 0:
        return None
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return logical_idx if logical_idx < total else None
    raw = raw.strip()
    if not raw:
        return None
    phys_list: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not (tok.isascii() and tok.isdigit()):
            # 含 UUID / MIG / 负数 / 非法项时不猜测物理序号，交由运行时 torch 实测架构。
            return None
        try:
            pid = int(tok)
        except ValueError:
            return None
        if not (0 <= pid < total) or pid in seen:
            return None
        seen.add(pid)
        phys_list.append(pid)
    return phys_list[logical_idx] if logical_idx < len(phys_list) else None


def cuda_device_arch(index: int | None = None) -> str | None:
    """主后端视角（不 import torch）获取目标 CUDA 设备的 SM 架构（如 ``sm_86``）。"""
    order = (os.environ.get("CUDA_DEVICE_ORDER") or "PCI_BUS_ID").strip().upper()
    if order != "PCI_BUS_ID":
        return None
    if index is None:
        try:
            req = requested_device()
        except ValueError:
            return None
        if req is not None and req.type != "cuda":
            return None
        idx = req.index if req is not None else 0
    else:
        idx = int(index)
    caps = _probe_cuda_caps()
    phys = _visible_cuda_physical_index(idx, len(caps))
    arch = caps[phys] if phys is not None and phys < len(caps) else ""
    return arch or None


def installed_device_type(python_exe: str | None = None) -> str:
    """主后端视角的设备类型（选工具链 / 找 ``.pt2`` 包用）：显式指定 > torch 构建 > 有没有 N 卡。"""
    try:
        req = requested_device()
    except ValueError:
        req = None                       # 写错的值由子进程如实报，状态接口不能因此 500
    if req is not None:
        return req.type
    kind, _ver = torch_build_of(python_exe or las2_python())
    if kind is not None:
        return kind
    return "cuda" if nvidia_present() else "xpu"


# ---- 以下只在装了 torch 的子进程里调用 -------------------------------------------
def _api(torch: Any, kind: str) -> Any:
    return getattr(torch, kind, None)


def _available(torch: Any, kind: str) -> bool:
    if kind == "cpu":
        return True
    api = _api(torch, kind)
    try:
        return bool(api is not None and api.is_available())
    except Exception:  # noqa: BLE001 - 驱动坏了也按「没有」处理
        return False


def resolve_device(torch: Any) -> AccelDevice:
    """选定实际用的设备；没有可用加速器就抛（调用方据此退回 SGBM，绝不悄悄落到 CPU）。"""
    req = requested_device()
    if req is not None:
        if not _available(torch, req.type):
            raise RuntimeError(
                f"NEKO_LAS_DEVICE={req} 不可用（torch {torch.__version__}，"
                f"torch.{req.type}.is_available() is False）")
        if req.type != "cpu":
            count = int(_api(torch, req.type).device_count())
            if req.index >= count:
                raise RuntimeError(f"NEKO_LAS_DEVICE={req} 超出范围：只有 {count} 块 {req.type} 设备")
        return req
    for kind in ("cuda", "xpu"):
        if _available(torch, kind):
            return AccelDevice(kind, 0)
    raise RuntimeError(
        "LAS2 backend needs an NVIDIA CUDA or Intel XPU device "
        f"(torch {torch.__version__}: cuda={_available(torch, 'cuda')}, xpu={_available(torch, 'xpu')})")


def memory_fraction(dev: AccelDevice, total_bytes: int) -> float | None:
    """单进程显存上限（占整卡比例）；None = 不限。"""
    if dev.type == "cpu" or total_bytes <= 0:
        return None
    if dev.type == "xpu":
        legacy = os.environ.get("NEKO_LAS_XPU_MEM_FRACTION")
        if legacy is not None:
            try:
                frac = float(legacy)
            except ValueError:
                frac = 0.25
            return frac if 0.0 < frac <= 1.0 else None
    try:
        cap_gb = float(os.environ.get("NEKO_LAS_MEM_GB") or DEFAULT_MEM_GB)
    except ValueError:
        cap_gb = DEFAULT_MEM_GB
    if cap_gb <= 0.0:
        return None
    return min(MAX_MEM_FRACTION, cap_gb * 1e9 / float(total_bytes))


def setup_device(torch: Any, dev: AccelDevice) -> Any:
    """设成当前设备 + 限显存 + 开该后端的固定尺寸优化，返回 ``torch.device``。

    ``set_device`` 不能省：``torch.compile`` 的内核与 AOTI 都按**当前设备**取流，只把张量
    搬到 ``cuda:1`` 而当前设备还是 0，多卡机器上会跨卡。
    """
    if dev.type == "cpu":
        return torch.device("cpu")
    api = _api(torch, dev.type)
    api.set_device(dev.index)
    try:
        total = int(api.get_device_properties(dev.index).total_memory)
        frac = memory_fraction(dev, total)
        if frac is not None:
            api.set_per_process_memory_fraction(frac, dev.index)
    except Exception:  # noqa: BLE001 - 限额是保护不是前提；旧版 torch 没有就算了
        pass
    if dev.type == "cuda":
        # 输入尺寸会话内不变：让 cuDNN 首帧选一次最快的卷积实现（首帧算在预热里）。
        torch.backends.cudnn.benchmark = True
    return torch.device(dev.type, dev.index)


def device_scope(torch: Any, dev: AccelDevice) -> Any:
    """把**当前线程**的当前设备切到 ``dev``。

    当前设备是线程局部的：worker 在主线程 ``set_device``、却在预热线程里跑首帧，用第二块卡时
    那个线程看到的还是 0 号卡。0 号卡本来就是默认值，不必每帧切。
    """
    if dev.type == "cpu" or dev.index == 0:
        return contextlib.nullcontext()
    return _api(torch, dev.type).device(dev.index)


def synchronize(torch: Any, dev: AccelDevice) -> None:
    if dev.type != "cpu":
        _api(torch, dev.type).synchronize(dev.index)


def device_name(torch: Any, dev: AccelDevice) -> str:
    if dev.type == "cpu":
        return "CPU"
    try:
        return str(_api(torch, dev.type).get_device_name(dev.index))
    except Exception:  # noqa: BLE001 - 只是展示用
        return str(dev)


def device_arch(torch: Any, dev: AccelDevice) -> str | None:
    """返回与 AOTI 产物绑定的 GPU 架构标识（CUDA 为 ``sm_86`` 等；XPU SPIR-V 便携、CPU 无，返回 None）。"""
    if dev.type != "cuda":
        return None
    try:
        major, minor = _api(torch, "cuda").get_device_capability(dev.index)
        return f"sm_{int(major)}{int(minor)}"
    except Exception:  # noqa: BLE001 - 拿不到时不强行阻断
        return None


def compile_blocker(dev: AccelDevice, torch: Any = None) -> str | None:
    """``torch.compile`` 在这台机器上注定失败的原因；None = 可以试。

    CUDA + Windows 的官方 torch 轮子**不带 Triton**（要另装 ``triton-windows``）。缺它时
    Inductor 会先跑完图捕获才报错，白等几十秒；这里先查一眼，直接走 eager。
    XPU 的轮子自带 Triton，不拦。
    """
    if (os.environ.get("NEKO_LAS_COMPILE") or "1").strip().lower() in ("0", "false", "off", "no"):
        return "disabled_by_env(NEKO_LAS_COMPILE=0)"
    if dev.type != "cuda":
        return None
    import importlib.util
    arch = device_arch(torch, dev) if torch is not None else cuda_device_arch(dev.index)
    if arch and int(arch[3:]) < 70:
        return f"triton_unsupported_arch({arch})"
    spec = importlib.util.find_spec("triton")
    if spec is None or not spec.origin or not os.path.isfile(spec.origin):
        return "triton_missing（Windows 上 pip install triton-windows，版本须与 torch 对应）"
    return None


def is_fatal_error(text: str) -> bool:
    low = str(text or "").lower()
    return any(tok in low for tok in _FATAL_TOKENS)
