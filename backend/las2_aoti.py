# -*- coding: utf-8 -*-
"""LAS2-M AOTInductor（.pt2）加速包管理：按补齐尺寸缓存、启动优先加载、按钮按需后台编译。

设计原则（策略 1）
------------------
1. **运行时零编译器依赖、零阻塞**：
   * LAS2 子进程启动时，若目标补齐尺寸（32 倍数，如 606×1080 → 608×1088）已有对应权重与
     PyTorch 版本的 ``.pt2``，直接用 ``torch._C._aoti.AOTIModelPackageLoader`` 加载并推理；
     无需 ``icx-cl``/MSVC/oneAPI，无需拉起 16 个 Inductor ``spawn`` 进程（省下 ~6.9 GB 峰值内存
     与 1–3 min 编译池开销），实测重启从 126–292 s 降至 ~60 s、全链路单帧 58–68 ms → ~44 ms。
   * 若没有匹配 ``.pt2``、或 PyTorch 版本/权重哈希变化、或加载失败，无痛回退现有 ``torch.compile``。
2. **构建只在用户显式点击按钮时后台执行**：
   * XPU 构建一次约 10 min（调用 Intel oneAPI ``icx-cl`` 打包标准 ``.spv`` 版 ``.pt2``，无需猴子补丁，
     兼容驱动小版本升级），以 ``BELOW_NORMAL_PRIORITY_CLASS`` + Job Object（父死随灭）在独立子进程跑。
   * 先写入 ``<stem>.tmp_<pid>.pt2`` 并做结构化双目精度自检（vs eager，``mae < 0.5 px``），通过后再
     ``os.replace`` 原子替换目标 ``.pt2`` 与 ``.json`` 元数据，中途打断不会留下损坏包。

3. **CUDA 与 XPU 的包互不通用**：包名和元数据都带设备类型，同一目录可以并存。
   ⚠️ Windows + CUDA 的编包链（CUDA Toolkit + clang-cl + triton-windows）**尚未在真机验证**，按实验特性对待；
   不编包也能用，运行时会走 ``torch.compile`` 或 eager。

⚠️ 模块隔离约束（见 ``tests/test_stereo_backend.py::ImportIsolationTest``）：
主后端（``.venv``，Py3.12）没有 ``torch`` / ``timm``，所以本模块**顶层严禁 import torch / timm /
las2_model**；一切 torch 相关导入均限制在子进程/加载函数内部。
"""
from __future__ import annotations

import atexit
import collections
import contextlib
import datetime
import hashlib
import json
import os
import signal
import shutil
import subprocess as _subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

from .torch_accel import (
    AccelDevice, cuda_device_arch, device_arch, device_name, installed_device_type, las2_python,
    resolve_device, setup_device, site_packages_of, synchronize, torch_build_of, torch_version_of,
)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAS2_CKPT = os.path.join(PROJECT_DIR, "las_ckpt", "LAS2_M.pth")
AOTI_FORMAT_TAG = "aoti_spv_v1"                 # XPU：标准 SPIR-V 包（旧包继续有效）
_FORMAT_TAGS = {"xpu": AOTI_FORMAT_TAG, "cuda": "aoti_cuda_v1", "cpu": "aoti_cpu_v1"}

# 策略进程专属 XPU 变量（不得漏进 LAS2 / AOTI 子进程，避免 Level-Zero V2 跨进程冲突）。
_XPU_POLICY_ONLY_ENV = (
    "SYCL_UR_USE_LEVEL_ZERO_V2",
    "UR_LOADER_USE_LEVEL_ZERO_V2",
    "UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS",
    "UR_L0_USE_RELAXED_ALLOCATION_LIMITS",
)

# 权重指纹缓存：(path, mtime_ns, size) -> (sha256_full, sha256_8)
_CKPT_HASH_LOCK = threading.Lock()
_CKPT_HASH_CACHE: dict[tuple[str, int, int], tuple[str, str]] = {}

# oneAPI setvars.bat 环境抓取缓存（一次 ~10–13 s，进程生命周期内只抓一次）
_ONEAPI_ENV_LOCK = threading.Lock()
_ONEAPI_ENV_CACHE: dict[str, dict[str, str]] = {}

# 后台按需构建状态（串行：同一时间只允许一个构建子进程）
_BUILD_LOCK = threading.Lock()
# 只缓存工具链探测结果，受 _BUILD_LOCK 保护。包、权重和构建进度仍逐次检查。
_TOOLCHAIN_TTL_S = 30.0
_TOOLCHAIN_CACHE: tuple[tuple[str | None, ...], float, tuple[str, ...]] | None = None
_BUILD_STATE: dict[str, Any] = {
    "state": "idle",       # idle / building / ready / failed
    "stage": None,         # env / loading / exporting / compiling / verifying / done
    "shape": None,
    "padded_shape": None,
    "started": None,
    "done": None,
    "pid": None,
    "error": None,
    "result_path": None,
    "size_mb": None,
    "mae": None,
    "log": [],
    "python_exe": None,    # 这次构建用的解释器：只有问的是同一个解释器，才把上面这些报给它
}
_BUILD_PROC: Any = None
_BUILD_JOB: Any = None
_BUILD_THREAD: threading.Thread | None = None
_BUILD_STOP = threading.Event()
# 编包总时长的下限：调用方给得再短也至少等这么久。
_BUILD_MIN_TIMEOUT_S = 60.0


def format_tag(device_type: str) -> str:
    return _FORMAT_TAGS[device_type]


def compile_threads(python_exe: str | None = None) -> int:
    """Inductor 编译池进程数。每个 ``spawn`` 进程约吃 430 MB 内存（16 个 ~6.9 GB，XPU 实测）。

    XPU 维持原来的 16；CUDA 按核数取且不超过 8，给 VRChat 留内存。
    """
    if installed_device_type(python_exe) != "cuda":
        return 16
    return max(1, min(8, os.cpu_count() or 4))


def padded_shape(shape_hw: tuple[int, int]) -> tuple[int, int]:
    """LAS2 网络要求长宽为 32 的倍数；不同原图只要补齐到同一尺寸即可共用同一份 .pt2。"""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"invalid stereo shape: {shape_hw!r}")
    return h + ((-h) % 32), w + ((-w) % 32)


def aoti_dir() -> str:
    """存放 .pt2 与 .json 元数据的目录（默认落在已 gitignore 的 `_tc_inductor_314/aoti`）。"""
    override = os.environ.get("NEKO_LAS_AOTI_DIR")
    if override:
        return os.path.abspath(override)
    cache_root = os.environ.get("TORCHINDUCTOR_CACHE_DIR") or os.path.join(PROJECT_DIR, "_tc_inductor_314")
    return os.path.join(cache_root, "aoti")


def aoti_tmp_dir() -> str:
    """给 AOTIModelPackageLoader 与 Inductor 用的临时目录（避开空间紧张的 C 盘与仓库根目录）。"""
    override = os.environ.get("NEKO_LAS_TMP_DIR")
    if override:
        return os.path.abspath(override)
    return os.path.join(aoti_dir(), "_tmp")


def cleanup_aoti_tmp(max_age_s: float = 0.0) -> int:
    """尽最大努力清理历史残留的 AOTI 解包临时子目录（Windows 上已加载 DLL 退出后才能删掉）。"""
    tmp = aoti_tmp_dir()
    if not os.path.isdir(tmp):
        return 0
    removed = 0
    now = time.time()
    try:
        entries = os.listdir(tmp)
    except OSError:
        return 0
    for name in entries:
        path = os.path.join(tmp, name)
        try:
            if max_age_s > 0.0 and (now - os.stat(path).st_mtime) < max_age_s:
                continue
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.unlink(path)
            if not os.path.exists(path):
                removed += 1
        except OSError:
            pass
    return removed


def ckpt_fingerprint(ckpt_path: str | None = None) -> tuple[str, str] | None:
    """计算权重文件的 SHA-256 指纹，按 (path, mtime_ns, size) 缓存在进程内。"""
    path = os.path.abspath(ckpt_path or LAS2_CKPT)
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, int(st.st_mtime_ns), int(st.st_size))
    with _CKPT_HASH_LOCK:
        cached = _CKPT_HASH_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    except OSError:
        return None
    full = h.hexdigest()
    res = (full, full[:8])
    with _CKPT_HASH_LOCK:
        _CKPT_HASH_CACHE.clear()
        _CKPT_HASH_CACHE[key] = res
    return res


def aoti_package_path(
    shape_hw: tuple[int, int],
    *,
    ckpt_path: str | None = None,
    device_type: str | None = None,
    arch: str | None = None,
) -> tuple[str, str]:
    """返回 ``(pt2_path, meta_json_path)``，按设备类型、补齐尺寸与权重前 8 位哈希命名。

    XPU 的包名保持原样（不带设备段），升级后不必重编。
    """
    kind = device_type or installed_device_type()
    prefix = "las2_m_" if kind == "xpu" else f"las2_m_{kind}_"
    hp, wp = padded_shape(shape_hw)
    fp = ckpt_fingerprint(ckpt_path)
    tag = fp[1] if fp is not None else "nockpt"
    if kind == "cuda":
        arch = cuda_device_arch() if arch is None else arch
        if arch:
            tag += f"_{arch}"
    stem = os.path.join(aoti_dir(), f"{prefix}{hp}x{wp}_{tag}")
    return stem + ".pt2", stem + ".json"


def inspect_aoti_package(
    shape_hw: tuple[int, int],
    *,
    ckpt_path: str | None = None,
    expected_torch_version: str | None = None,
    device_type: str | None = None,
    expected_device_arch: str | None = None,
) -> dict[str, Any]:
    """纯标准库检查指定尺寸的 .pt2 加速包是否存在且元数据自洽（主后端无 torch 亦可调用）。"""
    hp, wp = padded_shape(shape_hw)
    fp = ckpt_fingerprint(ckpt_path)
    kind = device_type or installed_device_type()
    want_format = format_tag(kind)
    if kind == "cuda" and not expected_device_arch:
        expected_device_arch = cuda_device_arch()
    pt2_path, meta_path = aoti_package_path(
        shape_hw, ckpt_path=ckpt_path, device_type=kind, arch=expected_device_arch or "",
    )
    if kind == "cuda" and expected_device_arch and not os.path.isfile(pt2_path):
        # 兼容旧的无架构后缀包，仍须按元数据逐项校验。
        legacy = aoti_package_path(shape_hw, ckpt_path=ckpt_path, device_type=kind, arch="")
        if os.path.isfile(legacy[0]):
            pt2_path, meta_path = legacy
    out: dict[str, Any] = {
        "exists": False,
        "valid": False,
        "stale_reason": None,
        "device_type": kind,
        "device_arch": None,
        "path": pt2_path,
        "meta_path": meta_path,
        "shape": [int(shape_hw[0]), int(shape_hw[1])],
        "padded_shape": [hp, wp],
        "size_mb": None,
        "built_at": None,
        "build_s": None,
        "torch_version": None,
        "format": None,
        "mae": None,
    }
    if not os.path.isfile(pt2_path):
        return out
    try:
        sz = os.path.getsize(pt2_path)
    except OSError:
        return out
    if sz <= 0:
        out["stale_reason"] = "empty_pt2_file"
        return out
    out["exists"] = True
    out["size_mb"] = round(sz / (1024 * 1024), 2)

    meta: dict[str, Any] = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                meta = raw
        except (OSError, ValueError):
            out["stale_reason"] = "corrupt_metadata"
            return out
    if not meta:
        out["stale_reason"] = "missing_metadata" if not os.path.isfile(meta_path) else "corrupt_metadata"
        return out
    out["built_at"] = meta.get("built_at")
    out["build_s"] = meta.get("build_s")
    out["torch_version"] = meta.get("torch_version")
    out["format"] = meta.get("format")
    out["mae"] = meta.get("mae")
    out["device_arch"] = meta.get("device_arch")

    if kind == "cuda" and (not expected_device_arch or not meta.get("device_arch")):
        out["stale_reason"] = "device_arch_unknown" if not expected_device_arch else "device_arch_missing"
        return out
    meta_ps = meta.get("padded_shape")
    if meta_ps is not None and meta_ps != [hp, wp]:
        out["stale_reason"] = f"shape_mismatch({meta_ps}!={[hp, wp]})"
        return out
    if fp is not None and meta.get("ckpt_sha256") and meta.get("ckpt_sha256") != fp[0]:
        out["stale_reason"] = "ckpt_changed"
        return out
    if meta.get("format") and meta.get("format") != want_format:
        out["stale_reason"] = f"format_mismatch({meta.get('format')}!={want_format})"
        return out
    if expected_torch_version and meta.get("torch_version") and meta.get("torch_version") != expected_torch_version:
        out["stale_reason"] = f"torch_version_mismatch({meta.get('torch_version')}!={expected_torch_version})"
        return out
    if expected_device_arch and meta.get("device_arch") and meta.get("device_arch") != expected_device_arch:
        out["stale_reason"] = f"device_arch_mismatch({meta.get('device_arch')}!={expected_device_arch})"
        return out
    out["valid"] = True
    return out


# ---- Windows 工具链环境抓取（修掉 list 传参给 cmd /c 导致双引号被转义的问题）-----------
def merge_env_case_insensitive(env: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """把 updates 合并进 env；Windows 下按大小写无关覆盖，避免同时出现 Path 与 PATH 两个键。"""
    if os.name != "nt":
        env.update(updates)
        return env
    upper_map = {k.upper(): k for k in list(env.keys())}
    for key, val in updates.items():
        ku = key.upper()
        old_key = upper_map.get(ku)
        if old_key is not None and old_key != ku:
            env.pop(old_key, None)
        env[ku] = val
        upper_map[ku] = ku
    return env


def capture_bat_env(
    bat_path: str,
    keep_keys: tuple[str, ...],
    *,
    extra_env: dict[str, str] | None = None,
    timeout_s: float = 90.0,
) -> dict[str, str]:
    """在 Windows 下执行 ``call "<bat>" && set`` 并提取指定键（大写归一化）。

    ⚠️ 必须传**整串命令行字符串**给 ``subprocess.run``，不能传 ``["cmd", "/c", 'call "..."']``：
    Python 的 ``list2cmdline`` 会把内部 ``"`` 转义成 ``\\"``，而 ``cmd.exe`` 不认反斜杠转义，
    会把 ``\\"C:\\Program Files\\...\\"`` 当成不存在的命令直接 rc=1 静默失败。
    """
    if os.name != "nt" or not bat_path or not os.path.isfile(bat_path):
        return {}
    keep = {k.upper() for k in keep_keys}
    base_env = dict(os.environ)
    if extra_env:
        merge_env_case_insensitive(base_env, extra_env)
    # cmd /c 外层再套一层引号：cmd 会剥掉首尾这对引号，内部 call "path" 保持完整可执行。
    cmd = f'cmd /c "call "{bat_path}" >nul 2>&1 && set"'
    try:
        proc = _subprocess.run(
            cmd,
            capture_output=True,
            timeout=max(5.0, float(timeout_s)),
            env=base_env,
        )
    except Exception:  # noqa: BLE001 - 工具链探测失败不该阻断主流程
        return {}
    if proc.returncode != 0 or not proc.stdout:
        return {}
    text = proc.stdout.decode("utf-8", "replace")
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key and key.upper() in keep:
            out[key.upper()] = value
    return out


def find_oneapi_setvars() -> str | None:
    """定位 Intel oneAPI ``setvars.bat``（AOTInductor XPU 编译需要 ``icx-cl`` + LevelZeroSDK）。"""
    if os.name != "nt":
        return None
    explicit = os.environ.get("NEKO_ONEAPI_SETVARS")
    if explicit and os.path.isfile(explicit):
        return explicit
    candidates: list[str] = []
    oneapi_root = os.environ.get("ONEAPI_ROOT")
    if oneapi_root:
        candidates.append(os.path.join(oneapi_root, "setvars.bat"))
    candidates.extend([
        r"D:\Program Files (x86)\Intel\oneAPI\setvars.bat",
        r"C:\Program Files (x86)\Intel\oneAPI\setvars.bat",
        r"D:\Program Files\Intel\oneAPI\setvars.bat",
        r"C:\Program Files\Intel\oneAPI\setvars.bat",
    ])
    return next((p for p in candidates if os.path.isfile(p)), None)


def _cuda_toolkit_candidates() -> list[str]:
    out = [os.environ.get(k) or "" for k in ("NEKO_CUDA_HOME", "CUDA_HOME", "CUDA_PATH")]
    if os.name == "nt":
        root = os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                            "NVIDIA GPU Computing Toolkit", "CUDA")
        with contextlib.suppress(OSError):
            out.extend(os.path.join(root, n) for n in sorted(os.listdir(root), reverse=True))
    else:
        out.append("/usr/local/cuda")
    return [p for p in dict.fromkeys(out) if p and os.path.isdir(p)]


def _cuda_toolkit_major(home: str) -> str | None:
    """Toolkit 大版本：先读 ``version.json``，再看目录名（Windows 上是 ``v13.0``）。"""
    try:
        with open(os.path.join(home, "version.json"), "r", encoding="utf-8") as f:
            ver = str(json.load(f)["cuda"]["version"])
    except (OSError, ValueError, KeyError, TypeError):
        ver = os.path.basename(os.path.realpath(home)).lower().lstrip("v").replace("cuda-", "")
    major = ver.split(".", 1)[0]
    return major if major.isdigit() else None


def find_cuda_toolkit(torch_cuda: str | None = None) -> str | None:
    """找大版本与 torch 一致、且带头文件和导入库的 CUDA Toolkit。

    大版本必须一致：包会链接 ``cudart64_<major>.dll``，而进程里只有 torch 自带的那一份。
    """
    want = (torch_cuda or "").split(".", 1)[0] or None
    for home in _cuda_toolkit_candidates():
        header = os.path.join(home, "include", "crt", "host_defines.h")
        lib = os.path.join(home, "lib", "x64", "cudart.lib") if os.name == "nt" else header
        if not (os.path.isfile(header) and os.path.isfile(lib)):
            continue
        if want is None or _cuda_toolkit_major(home) == want:
            return home
    return None


def find_clang_cl() -> str | None:
    """定位 ``clang-cl``（MSVC ``cl`` 不认 Inductor 生成的 ``__attribute__((noinline))``）。"""
    if os.name != "nt":
        return None
    found = shutil.which("clang-cl")
    if found:
        return found
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    cands = [os.path.join(pf, "LLVM", "bin", "clang-cl.exe")]
    for base in (pf, pf86):
        for year in ("18", "2022"):
            for ed in ("Community", "Professional", "Enterprise", "BuildTools"):
                cands.append(os.path.join(base, "Microsoft Visual Studio", year, ed,
                                          "VC", "Tools", "Llvm", "x64", "bin", "clang-cl.exe"))
    return next((p for p in cands if os.path.isfile(p)), None)


def aoti_toolchain_missing(device_type: str | None = None, python_exe: str | None = None) -> list[str]:
    """编包还缺什么（给人看的清单）；空列表 = 可以编。``python_exe`` 为空 = 默认 LAS2 解释器。"""
    kind = device_type or installed_device_type(python_exe)
    if kind == "cuda":
        if os.environ.get("NEKO_LAS_SKIP_CUDA_TOOLKIT") == "1":
            return ["CUDA Toolkit（被 NEKO_LAS_SKIP_CUDA_TOOLKIT=1 屏蔽）"]
        py = python_exe or las2_python()
        build, cuda_ver = torch_build_of(py)
        if build != "cuda" or not cuda_ver:
            return [f"需要 CUDA 版 PyTorch（当前为 {build or '未检测到 CUDA'}）"]
        missing = []
        arch = cuda_device_arch()
        if not arch:
            missing.append("无法确定 CUDA 设备架构")
        elif int(arch[3:]) < 70:
            missing.append(f"Triton 不支持 {arch}")
        if find_cuda_toolkit(cuda_ver) is None:
            major = (cuda_ver or "").split(".", 1)[0]
            missing.append(f"CUDA Toolkit {major + '.x' if major else ''}（须与 torch 的 CUDA 大版本一致）")
        if not any(os.path.isfile(os.path.join(sp, "triton", "__init__.py")) for sp in site_packages_of(py)):
            missing.append("triton-windows" if os.name == "nt" else "triton")
        if os.name == "nt":
            from .stereo_backend import _msvc_env
            if not shutil.which("cl") and not _msvc_env():
                missing.append("MSVC C++ Build Tools")
            if find_clang_cl() is None:
                missing.append("clang-cl（VS 安装器里的「适用于 Windows 的 C++ Clang 编译器」）")
        elif shutil.which("g++") is None:
            missing.append("g++")
        return missing
    if kind == "cpu":
        return [] if shutil.which("g++") or os.name == "nt" else ["g++"]
    if os.environ.get("NEKO_LAS_SKIP_ONEAPI") != "1":
        if os.name != "nt":
            return [] if shutil.which("icpx") or shutil.which("g++") else ["icpx / g++"]
        if shutil.which("icx-cl") and os.environ.get("LEVEL_ZERO_V1_SDK_PATH"):
            return []
        if find_oneapi_setvars() is not None:
            return []
    return ["Intel oneAPI（setvars.bat / icx-cl + LevelZeroSDK）"]


def aoti_toolchain_available(device_type: str | None = None) -> bool:
    """当前环境是否具备一次性编译 AOTInductor `.pt2` 的工具链。"""
    return not aoti_toolchain_missing(device_type)


def _toolchain_missing_locked(
    device_type: str,
    python_exe: str,
    *,
    refresh: bool = False,
) -> list[str]:
    """面板轮询复用探测结果，设备/解释器/环境切换或主动构建立即复查，原地安装/卸载靠超时刷新。"""
    global _TOOLCHAIN_CACHE
    py_key = os.path.normcase(os.path.abspath(python_exe))
    key = (
        device_type,
        py_key,
        os.getcwd(),
        *(os.environ.get(name) for name in (
            "PATH", "PATHEXT", "NoDefaultCurrentDirectoryInExePath",
            "NEKO_LAS_SKIP_ONEAPI", "LEVEL_ZERO_V1_SDK_PATH", "NEKO_ONEAPI_SETVARS", "ONEAPI_ROOT",
            "NEKO_LAS_SKIP_CUDA_TOOLKIT", "NEKO_CUDA_HOME", "CUDA_HOME", "CUDA_PATH",
            "ProgramFiles", "ProgramFiles(x86)",
        )),
    )
    cached = _TOOLCHAIN_CACHE
    if not refresh and cached is not None and cached[0] == key and time.monotonic() < cached[1]:
        return list(cached[2])
    missing = tuple(aoti_toolchain_missing(device_type, python_exe))
    _TOOLCHAIN_CACHE = (key, time.monotonic() + _TOOLCHAIN_TTL_S, missing)
    return list(missing)


def _capture_oneapi_env() -> dict[str, str]:
    if os.name != "nt" or os.environ.get("NEKO_LAS_SKIP_ONEAPI") == "1":
        return {}
    if shutil.which("icx-cl") and os.environ.get("LEVEL_ZERO_V1_SDK_PATH"):
        return {}
    bat = find_oneapi_setvars()
    if not bat:
        return {}
    with _ONEAPI_ENV_LOCK:
        cached = _ONEAPI_ENV_CACHE.get(bat)
    if cached is not None:
        return dict(cached)
    captured = capture_bat_env(
        bat,
        ("PATH", "INCLUDE", "LIB", "LIBPATH", "LEVEL_ZERO_V1_SDK_PATH", "ONEAPI_ROOT"),
        extra_env={"VSLANG": "1033"},
        timeout_s=90.0,
    )
    with _ONEAPI_ENV_LOCK:
        _ONEAPI_ENV_CACHE[bat] = dict(captured)
    return dict(captured)


def aoti_build_env(python_exe: str | None = None) -> dict[str, str]:
    """组装 AOTInductor 打包子进程环境：该后端的编译器 + 独立临时目录。

    * XPU：oneAPI setvars + ``CXX=icx-cl``；
    * CUDA：MSVC vcvars（头文件/链接器）+ ``CXX=clang-cl`` + ``CUDA_HOME``。
    """
    env = dict(os.environ)
    for key in _XPU_POLICY_ONLY_ENV:
        env.pop(key, None)
    kind = installed_device_type(python_exe)
    cxx = os.environ.get("NEKO_LAS_AOTI_CXX")
    if kind == "xpu":
        oneapi = _capture_oneapi_env()
        if oneapi:
            merge_env_case_insensitive(env, oneapi)
        cxx = cxx or "icx-cl"
    elif os.name == "nt":
        from .stereo_backend import _msvc_env
        merge_env_case_insensitive(env, _msvc_env())
        clang = find_clang_cl()
        if clang and not cxx:
            # 目录加进 PATH、CXX 只给文件名：Inductor 按空格拆命令行，带空格的绝对路径会被拆坏。
            path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
            merge_env_case_insensitive(
                env, {"PATH": os.path.dirname(clang) + os.pathsep + env.get(path_key, "")})
            cxx = "clang-cl"
    if kind == "cuda":
        build, version = torch_build_of(python_exe or las2_python())
        if build != "cuda" or not version:
            raise RuntimeError("LAS2 解释器未安装 CUDA 版 PyTorch")
        home = find_cuda_toolkit(version)
        if home:
            merge_env_case_insensitive(env, {"CUDA_HOME": home, "CUDA_PATH": home})
        # 与运行时子进程（stereo_backend._las2_env）同一编号口径，否则多卡机器上 cuda:N 会指到另一块卡。
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    tmp_dir = aoti_tmp_dir()
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(aoti_dir(), exist_ok=True)
    cache_ind = os.environ.get("TORCHINDUCTOR_CACHE_DIR") or os.path.join(PROJECT_DIR, "_tc_inductor_314")
    cache_tri = os.environ.get("TRITON_CACHE_DIR") or os.path.join(PROJECT_DIR, "_tc_triton_314")
    merge_env_case_insensitive(env, {
        "PYTHONUTF8": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": os.environ.get("TORCHINDUCTOR_COMPILE_THREADS")
        or str(compile_threads(python_exe)),
        "TORCHINDUCTOR_WORKER_START": "spawn",
        "TORCHINDUCTOR_CACHE_DIR": cache_ind,
        "TRITON_CACHE_DIR": cache_tri,
        "TMP": tmp_dir,
        "TEMP": tmp_dir,
    })
    if cxx:
        merge_env_case_insensitive(env, {"CXX": cxx})
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = PROJECT_DIR if not old_pp else PROJECT_DIR + os.pathsep + old_pp
    return env


def _loader_index(dev: AccelDevice) -> int:
    """AOTI loader 的 device_index：-1 = 当前设备（XPU 已验证的老路径）；CUDA 多卡要点名。"""
    return dev.index if dev.type == "cuda" else -1


# ---- 运行时加载（仅在 .venv_las worker 内部调用，惰性 import torch）---------------------
def try_load_aoti_model(
    shape_hw: tuple[int, int],
    *,
    ckpt_path: str | None = None,
    accel: AccelDevice | None = None,
) -> tuple[Any, dict[str, Any]] | tuple[None, str]:
    """尝试直接加载匹配尺寸的 .pt2 加速包。失败不抛异常，返回 ``(None, reason)`` 供回退。"""
    if os.environ.get("NEKO_LAS_AOTI", "1").strip().lower() in ("0", "false", "off", "no"):
        return None, "disabled_by_env"
    import torch
    from torch.export.pt2_archive._package import AOTICompiledModel

    dev = accel or resolve_device(torch)
    info = inspect_aoti_package(
        shape_hw,
        ckpt_path=ckpt_path,
        expected_torch_version=str(torch.__version__),
        device_type=dev.type,
        expected_device_arch=device_arch(torch, dev),
    )
    if not info["exists"]:
        return None, "pt2_missing"
    if not info["valid"]:
        return None, str(info.get("stale_reason") or "pt2_invalid")

    tmp_dir = aoti_tmp_dir()
    os.makedirs(tmp_dir, exist_ok=True)
    # 先清掉上次进程退出后留下的旧临时目录（上次进程在运行期间锁住了 .pyd，删不掉）
    cleanup_aoti_tmp(max_age_s=30.0)
    # 确保 C++ AOTIModelPackageLoader 把 .pyd 解包到专属 _tmp 而不是 C 盘或仓库根
    os.environ["TMP"] = tmp_dir
    os.environ["TEMP"] = tmp_dir

    pt2_path = str(info["path"])
    try:
        if os.name == "nt" and dev.type == "cuda":
            # clang-cl 编包时链接的 OpenMP 运行库可能只在 LLVM 的 bin 中。
            clang = find_clang_cl()
            if clang:
                omp = os.path.join(os.path.dirname(clang), "libomp.dll")
                if os.path.isfile(omp):
                    import ctypes
                    ctypes.WinDLL(omp)
        # 直连 C++ AOTIModelPackageLoader：跳过 package.py::load_pt2 对 cl.exe 的探测，
        # 在干净运行环境（无 MSVC / 无 oneAPI）下 ~1.5 s 完成加载且无 "outdated pt2" 误报。
        # ⚠️ 第 3 参数 run_single_threaded 必须为 True：
        #    PyTorch 2.14 XPU AOTI 在 run_single_threaded=False 时，每帧 run() 末尾都会调
        #    queue->ext_oneapi_submit_barrier() + new/delete sycl::event（model_base.h:881），
        #    并在下帧调 get_info<command_execution_status>()；在 Arc A770 Windows Level Zero 上
        #    与 VRChat/ARDY 同卡并发时 68–622 帧内必随机触发 UR_RESULT_ERROR_DEVICE_LOST / UNKNOWN。
        #    改为 True 直接走 model->run_impl()（与 torch.compile 同路径，省掉每帧 barrier 事件），
        #    而 _LAS2Adapter.compute() 已有 self._lock 串行化、stereo_worker 也是单线程，完全线程安全。
        loader = torch._C._aoti.AOTIModelPackageLoader(pt2_path, "model", True, 1, _loader_index(dev))
        compiled = AOTICompiledModel(loader)
    except Exception as exc:  # noqa: BLE001 - 加载失败必须无痛回退 torch.compile
        return None, f"load_failed:{type(exc).__name__}:{exc}"[:240]
    return compiled, info


# ---- 后台按需构建管理器（供 UI 按钮调用，跑在独立 .venv_las 低优先级子进程）---------------
def _inspect_for(shape_hw: tuple[int, int], *, ckpt_path: str | None, python_exe: str, device_type: str) -> dict[str, Any]:
    """按该解释器的 torch 版本与目标 GPU 架构检查包：与 worker 加载时同一口径，别把它会拒绝的包报成「已就绪」。"""
    return inspect_aoti_package(
        shape_hw,
        ckpt_path=ckpt_path,
        device_type=device_type,
        expected_torch_version=torch_version_of(python_exe),
        expected_device_arch=cuda_device_arch() if device_type == "cuda" else None,
    )


def _resolve_python_exe(python_exe: str | None = None) -> str:
    """解析待执行的解释器路径；无目录名时按 PATH 解析为绝对路径，不解开 venv 符号链接。"""
    py = python_exe or las2_python()
    if not os.path.dirname(py):
        found = shutil.which(py)
        if found:
            return os.path.abspath(found)
    return py


def _same_python(a: str, b: str) -> bool:
    """同一个解释器可能有不同写法（大小写、分隔符、相对路径）；只用于比较，不改实际执行的路径。"""
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _build_view_locked(
    shape_hw: tuple[int, int] | None, *, ckpt_path: str | None, python_exe: str | None = None,
) -> dict[str, Any]:
    """一份视图只描述**一个**解释器（默认 = 运行时 worker 用的那个）：它能加载的包、它缺的工具链。

    最近一次构建若是用别的解释器做的，进度、报错和日志都不混进来；要看那次构建，就点名那个解释器。
    """
    target = shape_hw or tuple(_BUILD_STATE["shape"] or (606, 1080))
    py = _resolve_python_exe(python_exe)
    built_by = _BUILD_STATE.get("python_exe")
    st = str(_BUILD_STATE["state"] or "idle") if built_by is None or _same_python(built_by, py) else "idle"
    kind = installed_device_type(py)
    info = _inspect_for(target, ckpt_path=ckpt_path, python_exe=py, device_type=kind)
    t0 = _BUILD_STATE.get("started")
    t1 = _BUILD_STATE.get("done")
    elapsed = None if t0 is None else round((t1 if t1 is not None else time.perf_counter()) - t0, 1)
    building = st == "building" and _BUILD_THREAD is not None and _BUILD_THREAD.is_alive()
    if st == "building" and not building:
        st = "ready" if info["valid"] else "failed"
    effective_state = "building" if building else ("ready" if info["valid"] else (st if st == "failed" else "idle"))
    tc_missing = _toolchain_missing_locked(kind, py)
    tc_ok = not tc_missing
    disabled = os.environ.get("NEKO_LAS_DISABLE") == "1"
    return {
        "ready": bool(info["valid"]),
        "state": effective_state,
        "stage": _BUILD_STATE.get("stage") if building else None,
        "shape": list(info["shape"]),
        "padded_shape": list(info["padded_shape"]),
        "path": info["path"] if info["exists"] else None,
        "size_mb": info["size_mb"],
        "built_at": info["built_at"],
        "build_s": info["build_s"],
        "torch_version": info["torch_version"],
        "format": info["format"],
        "mae": info["mae"],
        "stale_reason": info["stale_reason"],
        "elapsed_s": elapsed if (building or st in ("ready", "failed")) else None,
        "pid": _BUILD_STATE.get("pid") if building else None,
        "error": _BUILD_STATE.get("error") if effective_state == "failed" else None,
        "device_type": info["device_type"],
        "toolchain_available": tc_ok,
        "toolchain_missing": tc_missing,
        "can_build": bool(tc_ok and not disabled and os.path.isfile(ckpt_path or LAS2_CKPT)),
        "log": [] if st == "idle" else list(_BUILD_STATE.get("log") or [])[-8:],
    }


def las2_aoti_status(
    shape_hw: tuple[int, int] | None = None,
    *,
    ckpt_path: str | None = None,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """查询 LAS2 AOTInductor 加速包当前状态（是否已就绪 / 是否正在后台编译 / 工具链是否可用）。"""
    with _BUILD_LOCK:
        return _build_view_locked(shape_hw, ckpt_path=ckpt_path, python_exe=python_exe)


def las2_aoti_build_start(
    shape_hw: tuple[int, int],
    *,
    force: bool = False,
    python_exe: str | None = None,
    ckpt_path: str | None = None,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """在后台低优先级独立子进程中编译指定尺寸的 LAS2-M `.pt2` 加速包（非阻塞）。"""
    global _BUILD_THREAD
    h, w = int(shape_hw[0]), int(shape_hw[1])
    hp, wp = padded_shape((h, w))
    ckpt = os.path.abspath(ckpt_path or LAS2_CKPT)
    # 设备类型、工具链与返回的状态都按**真正执行编包的解释器**判断：调用方可以显式指定另一个 venv。
    py = _resolve_python_exe(python_exe)

    if os.environ.get("NEKO_LAS_DISABLE") == "1":
        st = las2_aoti_status((h, w), ckpt_path=ckpt, python_exe=py)
        return {"ok": False, "reason": "las2_disabled", "aoti": st}
    if not os.path.isfile(ckpt):
        st = las2_aoti_status((h, w), ckpt_path=ckpt, python_exe=py)
        return {"ok": False, "reason": "ckpt_missing", "error": f"找不到权重文件：{ckpt}", "aoti": st}
    with _BUILD_LOCK:
        kind = installed_device_type(py)
        missing = _toolchain_missing_locked(kind, py, refresh=True)
        if missing:
            return {
                "ok": False,
                "reason": "oneapi_toolchain_missing" if kind == "xpu" else f"{kind}_toolchain_missing",
                "error": "无法编译 .pt2 加速包，缺少：" + "、".join(missing),
                "aoti": _build_view_locked((h, w), ckpt_path=ckpt, python_exe=py),
            }
        if _BUILD_STATE["state"] == "building" and _BUILD_THREAD is not None and _BUILD_THREAD.is_alive():
            st = _build_view_locked((h, w), ckpt_path=ckpt, python_exe=_BUILD_STATE.get("python_exe"))
            return {"ok": True, "already_building": True, "aoti": st}
        if not force:
            info = _inspect_for((h, w), ckpt_path=ckpt, python_exe=py, device_type=kind)
            if info["valid"]:
                st = _build_view_locked((h, w), ckpt_path=ckpt, python_exe=py)
                return {"ok": True, "already_ready": True, "already_building": False, "aoti": st}

        _BUILD_STOP.clear()
        _BUILD_STATE.update(
            state="building",
            stage="env",
            shape=[h, w],
            padded_shape=[hp, wp],
            started=time.perf_counter(),
            done=None,
            pid=None,
            error=None,
            result_path=None,
            size_mb=None,
            mae=None,
            log=[],
            python_exe=py,
        )
        th = threading.Thread(
            target=_run_aoti_build_worker,
            name="las2-aoti-build",
            daemon=True,
            args=((h, w), ckpt, py, float(timeout_s)),
        )
        _BUILD_THREAD = th
        th.start()
        st = _build_view_locked((h, w), ckpt_path=ckpt, python_exe=py)
        return {"ok": True, "already_building": False, "already_ready": False, "aoti": st}


def _terminate_build_job_locked() -> None:
    """在持有 ``_BUILD_LOCK`` 时强制终止 Job Object 内整棵进程树（不关闭句柄，句柄仍由构建线程单一释放）。

    Windows 上孙进程会继承未重定向的 ``stderr`` 管道写端；若组长已退出而编译池孙进程仍活着，
    ``taskkill /PID <组长> /T /F`` 找不到组长会失效，唯有 ``TerminateJobObject`` 能按 Job 成员
    表把残留孙进程一次清光，让构建线程立刻在 ``readline()`` 收到 EOF 并走完 ``finally``。
    """
    if os.name != "nt" or _BUILD_JOB is None:
        return
    with contextlib.suppress(Exception):
        import ctypes
        from .stereo_backend import _kernel32
        _kernel32(ctypes).TerminateJobObject(_BUILD_JOB, 1)


def _kill_build_tree(proc: Any, *, wait_s: float = 5.0) -> None:
    """结束编包进程整棵树。只负责杀；等待、关管道、关 Job 都由构建线程自己收尾。

    要杀整棵：Windows 上 ``proc`` 只是 venv 启动器，真正干活的是它的子进程，且孙进程也会继承
    ``stderr`` 写端；POSIX 上编译池子进程同样握着 stderr 写端，只杀组长的话构建线程读不到 EOF。

    ⚠️ 先终止 Job / 进程组、后 ``proc.kill()``：后者会顺手回收组长。组长回收前 pid 不会被系统
    挪作他用，所以 ``returncode is None`` 时按 pid（= pgid，见 ``start_new_session``）杀组是安全的。
    """
    if proc.returncode is not None:
        return
    if os.name == "nt":
        from .stereo_backend import _kill_tree
        _kill_tree(int(proc.pid), wait_s=wait_s)
    else:
        with contextlib.suppress(OSError):
            os.killpg(int(proc.pid), signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.kill()


def _run_aoti_build_worker(
    shape_hw: tuple[int, int],
    ckpt_path: str,
    python_exe: str,
    timeout_s: float,
) -> None:
    global _BUILD_PROC, _BUILD_JOB
    h, w = shape_hw
    kind = installed_device_type(python_exe)
    pt2_path, meta_path = aoti_package_path((h, w), ckpt_path=ckpt_path, device_type=kind)
    spec = {
        "h": h,
        "w": w,
        "ckpt": ckpt_path,
        "pt2": pt2_path,
        "meta": meta_path,
        "parent_pid": os.getpid(),
    }
    proc = None
    job = None
    watchdog: threading.Timer | None = None
    timed_out = threading.Event()
    log_ring: collections.deque[str] = collections.deque(maxlen=40)
    try:
        env = aoti_build_env(python_exe)
        if _BUILD_STOP.is_set():
            raise RuntimeError("构建已取消")
        creationflags = 0
        if os.name == "nt":
            creationflags |= getattr(_subprocess, "CREATE_NO_WINDOW", 0)
            # 低优先级后台编译，尽量不抢占 VRChat / SteamVR / ARDY 主循环
            creationflags |= getattr(_subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
        proc = _subprocess.Popen(
            [python_exe, "-m", "backend.las2_aoti", json.dumps(spec, ensure_ascii=False)],
            cwd=PROJECT_DIR,
            env=env,
            stdin=_subprocess.DEVNULL,
            stdout=_subprocess.DEVNULL,
            stderr=_subprocess.PIPE,
            creationflags=creationflags,
            start_new_session=os.name != "nt",
        )
        # 用 Job Object (KILL_ON_JOB_CLOSE) 兜底：后端退出或取消构建时连带编译池子进程一起清光。
        from .stereo_backend import _job_for_pid
        job = _job_for_pid(int(proc.pid))
        with _BUILD_LOCK:
            _BUILD_PROC = proc
            _BUILD_JOB = job
            _BUILD_STATE["pid"] = int(proc.pid)
            _BUILD_STATE["stage"] = "loading"
        # 取消请求可能刚好落在 Popen 与登记之间，那一刻它还看不到 proc，只能由这里补查。
        if _BUILD_STOP.is_set():
            raise RuntimeError("构建已取消")

        limit_s = max(_BUILD_MIN_TIMEOUT_S, timeout_s)
        deadline = time.monotonic() + limit_s

        # 子进程可能卡住且一行不写：下面的 readline 会一直阻塞，只在读到行时查 deadline 是不够的。
        def on_timeout(p: Any = proc) -> None:
            timed_out.set()
            with _BUILD_LOCK:
                if _BUILD_PROC is p:
                    _terminate_build_job_locked()
            _kill_build_tree(p)

        watchdog = threading.Timer(limit_s, on_timeout)
        watchdog.daemon = True
        watchdog.start()
        stream = proc.stderr
        if stream is not None:
            for raw in iter(stream.readline, b""):
                if _BUILD_STOP.is_set():
                    break
                line = raw.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                if line.startswith("STAGE:"):
                    stage = line.split(":", 1)[1].strip()
                    with _BUILD_LOCK:
                        _BUILD_STATE["stage"] = stage
                else:
                    log_ring.append(line)
                    with _BUILD_LOCK:
                        _BUILD_STATE["log"] = list(log_ring)[-12:]
                if time.monotonic() > deadline:
                    break
        # 走到这里 = 管道 EOF、收到取消或超时。中途跳出循环的，进程由 finally 结束。
        rc = None
        if not (_BUILD_STOP.is_set() or timed_out.is_set() or time.monotonic() > deadline):
            rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()) + 10.0)
        if rc != 0:
            if _BUILD_STOP.is_set():
                raise RuntimeError("构建已取消")
            if rc is None or timed_out.is_set():
                raise TimeoutError(f"AOTI 编译超过上限 {limit_s:.0f}s")
            tail = " | ".join(list(log_ring)[-3:]) if log_ring else f"rc={rc}"
            raise RuntimeError(f"AOTI 编译子进程失败（rc={rc}）：{tail}")
        info = inspect_aoti_package((h, w), ckpt_path=ckpt_path, device_type=kind)
        if not info["valid"]:
            raise RuntimeError(f"AOTI 打包产物校验未通过：{info.get('stale_reason') or 'missing'}")
        with _BUILD_LOCK:
            _BUILD_STATE.update(
                state="ready",
                stage="done",
                done=time.perf_counter(),
                error=None,
                result_path=info["path"],
                size_mb=info["size_mb"],
                mae=info["mae"],
            )
    except Exception as exc:  # noqa: BLE001
        with _BUILD_LOCK:
            _BUILD_STATE.update(
                state="failed",
                done=time.perf_counter(),
                error=f"{type(exc).__name__}: {exc}"[:300],
            )
    finally:
        if watchdog is not None:
            watchdog.cancel()
        with _BUILD_LOCK:
            if _BUILD_PROC is proc:
                _BUILD_PROC = None
            if _BUILD_JOB is job:
                if proc is not None and proc.returncode is None:
                    _terminate_build_job_locked()
                _BUILD_JOB = None
        if proc is not None:
            _kill_build_tree(proc, wait_s=2.0)          # 正常结束的已经回收过，这里什么都不做
            with contextlib.suppress(Exception):
                proc.wait(timeout=5.0)
            if proc.stderr is not None:
                with contextlib.suppress(Exception):
                    proc.stderr.close()
        if job is not None:
            with contextlib.suppress(Exception):
                import ctypes
                from .stereo_backend import _kernel32
                _kernel32(ctypes).CloseHandle(job)


def stop_las2_aoti_build() -> None:
    """取消后台编包并回收整棵进程树（后端退出路径 / atexit 调用，可重复调，约 3 s 内返回）。

    这里只杀进程、不碰管道也不关 Job 句柄：构建线程正阻塞在 ``readline`` 里，从别的线程关
    同一个管道会互相等死；在 ``_BUILD_LOCK`` 内调 ``TerminateJobObject`` 后整棵进程树立即退出，
    构建线程读到 EOF 由它自己收尾并关闭 Job 句柄。
    """
    _BUILD_STOP.set()
    with _BUILD_LOCK:
        proc = _BUILD_PROC
        thread = _BUILD_THREAD
        _terminate_build_job_locked()
    if proc is not None:
        _kill_build_tree(proc, wait_s=2.0)
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=1.0)


atexit.register(stop_las2_aoti_build)


# ---- 子进程 CLI：实际执行导出 + AOTInductor 打包 + 精度校验 + 原子落盘 -------------------
def _make_verify_stereo(h: int, w: int, shift: int = 12) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        127.5
        + 60.0 * np.sin(xx * 0.045) * np.cos(yy * 0.035)
        + 40.0 * np.sin((xx + yy) * 0.09)
        + 20.0 * np.cos(xx * 0.17 - yy * 0.11)
    )
    left = np.stack([
        np.clip(base, 0, 255),
        np.clip(base * 0.9 + 15.0 * np.sin(yy * 0.05), 0, 255),
        np.clip(base * 0.8 + 25.0 * np.cos(xx * 0.03), 0, 255),
    ], axis=-1).astype(np.uint8)
    right = np.roll(left, -shift, axis=1)
    return np.ascontiguousarray(left), np.ascontiguousarray(right)


def build_aoti_package(spec: dict[str, Any]) -> int:
    """在 `.venv_las` 子进程内把 LAS2-M 编译打包成当前设备的 `.pt2` 并原子落盘。"""
    t0 = time.perf_counter()
    h, w = int(spec["h"]), int(spec["w"])
    hp, wp = padded_shape((h, w))
    ckpt_path = os.path.abspath(str(spec.get("ckpt") or LAS2_CKPT))
    pt2_path = os.path.abspath(str(spec["pt2"]))
    meta_path = os.path.abspath(str(spec["meta"]))

    print("STAGE:loading", file=sys.stderr, flush=True)
    import torch
    import torch.nn.functional as F
    import timm  # noqa: F401 - 确保 FasterNet-T0 主干可用
    from torch.export.pt2_archive._package import AOTICompiledModel
    from .las2_model import LiteAnyStereoV2M

    accel = resolve_device(torch)
    if accel.type == "cuda":
        arch = device_arch(torch, accel)
        if not arch or not pt2_path.endswith(f"_{arch}.pt2"):
            raise RuntimeError(f"编包目标与实际 GPU 架构不一致：{arch}")
    dev = setup_device(torch, accel)

    fp = ckpt_fingerprint(ckpt_path)
    if fp is None:
        raise FileNotFoundError(f"LAS2 checkpoint missing: {ckpt_path}")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    model = LiteAnyStereoV2M()
    model.load_state_dict(sd, strict=True)
    model = model.to(dev).eval().half()
    synchronize(torch, accel)

    ph, pw = (-h) % 32, (-w) % 32
    pad = [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2]
    img_l, img_r = _make_verify_stereo(h, w, shift=12)
    a = F.pad(torch.from_numpy(img_l).to(dev).permute(2, 0, 1)[None].float(), pad, mode="replicate").half().contiguous()
    b = F.pad(torch.from_numpy(img_r).to(dev).permute(2, 0, 1)[None].float(), pad, mode="replicate").half().contiguous()

    class _LAS2ExportWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any, y: Any) -> Any:
            return self.inner(x, y)

    wrap = _LAS2ExportWrapper(model).eval()
    with torch.no_grad():
        ref = wrap(a, b)[0, 0, pad[2]:pad[2] + h, pad[0]:pad[0] + w].float().cpu()
        synchronize(torch, accel)

    print("STAGE:exporting", file=sys.stderr, flush=True)
    ep = torch.export.export(wrap, (a, b))

    os.makedirs(os.path.dirname(pt2_path), exist_ok=True)
    tmp_pt2 = f"{os.path.splitext(pt2_path)[0]}.tmp_{os.getpid()}.pt2"
    tmp_meta = f"{os.path.splitext(meta_path)[0]}.tmp_{os.getpid()}.json"
    try:
        print("STAGE:compiling", file=sys.stderr, flush=True)
        # Windows + torch-xpu 的 AOTI 链接器默认漏了 c10_xpu.lib（三个 c10::xpu::* 符号），
        # 通过官方配置项 aot_inductor.custom_op_libs 显式补齐即可，不修改 site-packages。
        # Windows + CUDA 同类问题：链接参数只有 cuda.lib，生成的代码却直接调 cudaEvent* ⇒ 补 cudart.lib。
        extra_libs = {"xpu": ["c10_xpu"], "cuda": ["cudart"] if os.name == "nt" else []}.get(accel.type, [])
        inductor_configs: dict[str, Any] = {"max_autotune": False}
        if extra_libs:
            inductor_configs["aot_inductor.custom_op_libs"] = extra_libs
        torch._inductor.aoti_compile_and_package(
            ep,
            package_path=tmp_pt2,
            inductor_configs=inductor_configs,
        )

        print("STAGE:verifying", file=sys.stderr, flush=True)
        loader = torch._C._aoti.AOTIModelPackageLoader(tmp_pt2, "model", True, 1, _loader_index(accel))
        loaded = AOTICompiledModel(loader)
        with torch.no_grad():
            got = loaded(a, b)[0, 0, pad[2]:pad[2] + h, pad[0]:pad[0] + w].float().cpu()
            synchronize(torch, accel)
        diff = (got - ref).abs()
        mae = float(diff.mean())
        max_diff = float(diff.max())
        if not np.isfinite(mae) or mae > 0.5:
            raise RuntimeError(f"AOTI 精度自检失败：mae={mae:.4f}, max_diff={max_diff:.4f}")
        del loaded, loader

        build_s = round(time.perf_counter() - t0, 1)
        size_mb = round(os.path.getsize(tmp_pt2) / (1024 * 1024), 2)
        meta = {
            "format": format_tag(accel.type),
            "device_type": accel.type,
            "device_arch": device_arch(torch, accel),
            "padded_shape": [hp, wp],
            "source_shape": [h, w],
            "ckpt_sha256": fp[0],
            "torch_version": str(torch.__version__),
            "device_name": device_name(torch, accel),
            "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "build_s": build_s,
            "size_mb": size_mb,
            "mae": round(mae, 5),
            "max_diff": round(max_diff, 5),
        }
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        os.replace(tmp_pt2, pt2_path)
        os.replace(tmp_meta, meta_path)
        print("STAGE:done", file=sys.stderr, flush=True)
        print(
            f"las2_aoti: built {pt2_path} ({size_mb:.1f} MB, {build_s:.1f} s, mae={mae:.5f})",
            file=sys.stderr,
            flush=True,
        )
        return 0
    finally:
        for leftover in (tmp_pt2, tmp_meta):
            if os.path.isfile(leftover):
                with contextlib.suppress(OSError):
                    os.unlink(leftover)


if __name__ == "__main__":
    import traceback
    try:
        raw_spec = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
        raise SystemExit(build_aoti_package(raw_spec))
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        raise SystemExit(1)
