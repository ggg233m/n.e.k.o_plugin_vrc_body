# -*- coding: utf-8 -*-
"""换到 NVIDIA 卡之后的真机自检：双目（LAS2）与人物检测各跑一遍，给出精度和耗时。

两部分依赖不同的解释器，分开跑（``setup_nvidia.ps1`` 末尾会自动跑）::

    .venv_las\\Scripts\\python.exe -m backend.gpu_selfcheck stereo
    .venv\\Scripts\\python.exe     -m backend.gpu_selfcheck detector

不启动后端、不碰 VRChat / SteamVR。退出码 0 = 通过。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # 编号与 nvidia-smi 一致

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _say(ok: bool | None, text: str) -> None:
    print(f"[{'通过' if ok else '失败' if ok is False else '提示'}] {text}", flush=True)


def random_stereo(h: int, w: int, shift: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """随机纹理左右图，真值视差处处等于 ``shift``（左图像素在右图里左移 shift）。"""
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w + shift, 3), np.float32)
    for cell, amp in ((4, 45.0), (16, 45.0), (64, 60.0)):
        grid = rng.random((h // cell + 2, (w + shift) // cell + 2, 3), np.float32)
        acc += amp * np.kron(grid, np.ones((cell, cell, 1), np.float32))[:h, :w + shift]
    wide = np.clip(acc + 40.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(wide[:, :w]), np.ascontiguousarray(wide[:, shift:])


def _apply_las2_runtime_env() -> None:
    """对齐后端拉起 LAS2 子进程时的编译与缓存环境（spawn / 缓存目录 / MSVC vcvars64）。"""
    from .stereo_backend import _las2_env

    for key, value in _las2_env().items():
        os.environ[key] = value


def check_stereo(h: int, w: int, frames: int) -> bool:
    _apply_las2_runtime_env()
    import torch
    from .stereo_backend import _las2_adapter, _las2_load_pytorch_model
    from .torch_accel import device_name, resolve_device

    print(f"torch {torch.__version__}  Python {sys.version.split()[0]}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i}  {p.name}  {p.total_memory / 1e9:.1f} GB")
    accel = resolve_device(torch)
    print(f"使用设备：{accel} ({device_name(torch, accel)})；尺寸 {h}x{w}")

    left, right = random_stereo(h, w, 24)
    t0 = time.perf_counter()
    m = _las2_adapter(shape_hw=(h, w))
    disp = m.compute(left, right)
    print(f"载入 + 首帧（含编译）：{time.perf_counter() - t0:.1f} s")
    ms = []
    for _ in range(frames):
        t = time.perf_counter()
        disp = m.compute(left, right)
        ms.append((time.perf_counter() - t) * 1e3)
    info = m.describe()
    p50, p90 = np.percentile(ms, [50, 90])

    ok = bool(np.isfinite(disp).all())
    _say(ok, "视差全部是有限值" if ok else "视差里有 NaN / Inf：这块卡的半精度不可用")

    las2_peak_gb = (
        torch.cuda.max_memory_reserved(accel.index) / 1e9 if accel.type == "cuda" else None
    )

    # 先释放编译态模型再载单精度对照，避免小显存卡在 4.2 GB 限额内同时占两份模型 OOM。
    dev = m._dev
    pad = list(m._pad)
    del m
    if accel.type == "cuda":
        import gc
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    # 半精度 + 加速 vs 同卡单精度 eager：排除 fp16 / 编译引入的数值错误。
    ref_model = _las2_load_pytorch_model(dev).float()
    with torch.no_grad():
        def prep(img: np.ndarray) -> Any:
            t = torch.from_numpy(img).to(dev).permute(2, 0, 1)[None].float()
            return torch.nn.functional.pad(t, pad, mode="replicate")
        ref = ref_model(prep(left), prep(right))[0, 0, pad[2]:pad[2] + h, pad[0]:pad[0] + w].float().cpu().numpy()
    mae = float(np.abs(ref - disp).mean())
    good = np.isfinite(mae) and mae < 0.5
    ok &= good
    _say(good, f"半精度与单精度的平均差 {mae:.4f} px（要求 < 0.5）")

    med = float(np.median(disp[:, 64:]))
    good = abs(med - 24) < 2          # 上一项比的是同一网络的两种精度，查不出两边一起错；这里对真值
    ok &= good
    _say(good, f"已知视差 24 px，测得中位数 {med:.2f} px" + ("" if good else "（要求偏差 < 2，请核对权重文件）"))

    _say(True if p90 < 100 else None, f"单帧 p50 {p50:.1f} ms / p90 {p90:.1f} ms，模式 {info['accel_mode']}（在线预算 100 ms）"
         + ("" if p90 < 100 else "：偏慢，先确认显卡没有被别的程序占满"))
    if info.get("compile_error"):
        _say(None, f"没有用上编译加速：{info['compile_error']}")
    if las2_peak_gb is not None:
        print(f"LAS2 显存峰值：{las2_peak_gb:.2f} GB")
    return ok


def check_detector() -> bool:
    from .local_perception import OpenVinoLocalDetector, preload_inference_runtime
    from .torch_accel import requested_device

    req = requested_device()          # 与双目自检用同一块卡
    device_id = req.index if req is not None and req.type == "cuda" else 0

    print("onnxruntime:", preload_inference_runtime())
    base = os.path.join(ROOT, "models", "person_detect_v1.3_s", "person_detect_v1.3_s_")
    det = OpenVinoLocalDetector(model_path=base + "model.onnx", labels_path=base + "labels.json",
                                onnxruntime_cuda="prefer", onnxruntime_cuda_device_id=device_id,
                                intra_op_threads=2)
    st = det.status()
    ok = st.get("runtime") == "onnxruntime_cuda"
    _say(ok, f"检测器运行时 {st.get('runtime')} / {st.get('resolved_device')}")
    for item in st.get("device_fallbacks") or []:
        _say(None, str(item))
    if not st.get("available"):
        return False
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    ms = []
    infer = det._infer if det._infer is not None else det._run_openvino
    for _ in range(20):
        t = time.perf_counter()
        infer(frame)
        ms.append((time.perf_counter() - t) * 1e3)
    print(f"单次推理（含预处理）中位数 {np.median(ms[3:]):.1f} ms")
    # ONNX Runtime 可能在推理出错后把会话换成 CPU 重试，所以跑完再确认一次。
    live = list(det._onnx_session.get_providers()) if ok and det._onnx_session is not None else []
    if ok and live[:1] != ["CUDAExecutionProvider"]:
        _say(False, f"推理过程中掉回了 {live[:1] or '未知'}")
        ok = False
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NVIDIA 移植自检")
    ap.add_argument("part", choices=("stereo", "detector"))
    ap.add_argument("--height", type=int, default=606)
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--frames", type=int, default=50)
    a = ap.parse_args(argv)
    ok = check_stereo(a.height, a.width, a.frames) if a.part == "stereo" else check_detector()
    print("== 自检通过 ==" if ok else "== 自检未通过，见上面 [失败] 行 ==")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
