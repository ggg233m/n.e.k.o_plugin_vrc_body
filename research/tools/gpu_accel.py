# -*- coding: utf-8 -*-
"""训练/评测脚本共用的 GPU 设备选择：NVIDIA CUDA 与 Intel XPU 用同一套调用。

``torch.cuda`` 与 ``torch.xpu`` 的显存/同步接口同名同义，所以脚本里只要拿到对应的模块即可，
不必到处写 if。探针类脚本（``probe_*`` / ``bench_*`` / ``graph_opt_*``）是针对 Arc A770 驱动
行为写的一次性实验，没有接入本模块。
"""
from __future__ import annotations

import torch


def default_device() -> str:
    """argparse 的 ``--device`` 默认值：有 N 卡用 cuda，否则维持原来的 xpu。"""
    return "cuda" if torch.cuda.is_available() else "xpu"


def gpu_api(device):
    """返回 ``torch.cuda`` / ``torch.xpu``；设备是 CPU 或不可用时返回 None。"""
    kind = torch.device(device).type
    api = getattr(torch, kind, None) if kind in ("cuda", "xpu") else None
    return api if api is not None and api.is_available() else None
