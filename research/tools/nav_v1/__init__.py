# -*- coding: utf-8 -*-
"""V1 零训练双系统视觉导航小脑（System 2: Qwen3.5-2B bbox_2d + System 1: 双目 3D 避障与 60Hz 确定性控制）。

模块划分：
- ``grounder``:        System 2 — Qwen3.5-2B/4B ``bbox_2d`` 接地（stop 截停 + 首 token logprobs 拒答闸门 + 偏置标定）
- ``stereo_geometry``: 双目深度反投影（目标 3D 测距 + 去俯仰地面估计 + 身体半径膨胀极坐标 VFH+ 障碍扇区）
- ``controller``:      System 1 — 60Hz 帧间角速度重投影 + 局部避障转向 + 精确停靠/堵转/丢失自终止原语
- ``replay``:          ``navmesh_recordings`` 双目录制离线回放与 HUD 可视化诊断
- ``live_runner``:     VRChat 真机 OpenVR 双目 + ``g5_output_bridge`` 执行入口
"""
from __future__ import annotations

from .controller import (
    ActionCommand,
    ControllerConfig,
    NavController,
    NavOutcome,
    TrackedTarget,
)
from .grounder import (
    DEFAULT_STOP_SEQUENCES,
    PROMPT_BBOX_2D,
    CameraIntrinsics,
    GrounderConfig,
    GroundingResult,
    QwenBBoxGrounder,
    compute_first_token_margin,
    parse_first_bbox,
)
from .stereo_geometry import (
    ClearanceProfile,
    StereoGeometryConfig,
    Target3D,
    compute_clearance_profile,
    depitch_points,
    project_bbox_to_3d,
)

__all__ = [
    "ActionCommand",
    "CameraIntrinsics",
    "ClearanceProfile",
    "ControllerConfig",
    "DEFAULT_STOP_SEQUENCES",
    "GrounderConfig",
    "GroundingResult",
    "NavController",
    "NavOutcome",
    "PROMPT_BBOX_2D",
    "QwenBBoxGrounder",
    "StereoGeometryConfig",
    "Target3D",
    "TrackedTarget",
    "compute_clearance_profile",
    "compute_first_token_margin",
    "depitch_points",
    "parse_first_bbox",
    "project_bbox_to_3d",
]
