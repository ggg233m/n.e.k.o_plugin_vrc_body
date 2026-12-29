# -*- coding: utf-8 -*-
"""在线增量 navmesh：航位推算位姿 + 镜像双目关键帧 → NavSession → OSC 走位 / HMD 转向。

三个频率各管各的（别混成一个"1 Hz"）。**下面每一条都区分「目标」与「实测」**——
2026-10-18 实测 223033（720×405）之前，第 2 行那句"~10 Hz"一直没被核过：

* 位姿：目标 ``pose_hz = 20``，**实测 15.87 Hz**（每轮 ~63 ms，超出 50 ms 预算）。它是另外
  两条的**上游**——感知循环是单线程，立体块内联在里面。
* 双目：目标 ``stereo_period_s = 0.1`` ⇒ 10 Hz，**实测 7.94 Hz**。原因不是 SGBM 慢
  （20 ms/帧，余量 3 倍），而是门写在 ``tick >= next_stereo`` 上、被**向上量化到整数个
  位姿 tick**：0.1 / 0.063 = 1.59 ⇒ 只能等到第 2 个 tick = 0.126 s。既做近距急停，也按
  **距离/转角/时长**触发关键帧（``KeyframePolicy``：快转推迟、原地补帧替换）。
* 关键帧：**实测全程平均 1.86 Hz**，但它不是周期量——跑动时 46.1% 的间隔卡在双目台阶
  （7.94 Hz），原地时落到 0.3–0.7 Hz。
* 地图更新：默认在上次发布后节流 0.3 s。导航时按移动速度缩短等待，转弯、近障和脱困优先处理新帧。
* 控制：目标 ``control_hz = 10``：跟随器吃最新位姿，每拍重发带 400 ms 自动过期的轴
  （线程死了人就停）。

``status()["rates"]`` 把上面三条的**实测值**与目标并排报出来（``stereo_ticks`` 是关键：
≈整数 ⇒ 撞在量化台阶上；明显非整数 ⇒ 才是真算不过来）。见 ``RateMeter``。

位姿源 = 航位推算 + 回环（``nav_loop.LoopCloser``：ORB+PnP，只修平移，朝向来自 HMD）。
回环只在重访时出现；两次回环之间仍是纯航位推算（实测漂移约 2.8% 路程）。status 如实报 ``pose_source``。

坐标：地图系 = SteamVR 站立系经 C 换轴（x 前 y 左 z 上），原点 = 会话起点，追踪米；
对外（goto / status）一律导航系世界米 = 追踪米 × world_scale。
"""
from __future__ import annotations

import base64
import contextlib
import copy
import ctypes
import inspect
import itertools
import json
import math
import os
import queue
import re
import sys
import threading
import time
import zlib
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

# 共享节拍器。为什么需要：Windows 上 threading.Event.wait 被量化到 15.625 ms 的
# 系统时钟节拍，请求 49.7 ms 实测 62.26 ms；time.monotonic 本身也是 GetTickCount64()，
# 读数台阶 16.000 ms。两者叠加让 pose_hz=20 的循环实测只有 16.1 Hz（gap p50 62 ms）。
# Pacer 用绝对截止点 + time.sleep（高精度 waitable timer，不受 tick 影响）+ 1.5 ms
# 自旋收尾，实测 |err|p99 = 0.014 ms、spin_frac 2.32%。详见 backend/pacing.py。
from .nav_dashboard import DashboardAutoClose
from .nav_grid import FREE, OCC, UNK
from .locomotion import (
    ArrivalConfirmationTracker,
    CRUISE_FLOOR_MIN_REMAIN_M,
    CRUISE_MIN_FORWARD_AXIS,
    MotionFeedbackSample,
    NAV_INTENT_TTL_S,
    NavLocomotionSnapshot,
    VRC_DEFAULT_FWD_MAX_MPS,
    vrc_axis_to_speed_mps,
    vrc_speed_mps_to_axis,
)

# 视觉历史帧间隔唯一真源（research/tools 是训练/推理共用目录）。
# 直接 import 而不是重复字面量：训练侧改 0.2 → 这里自动跟随，避免两边漂移。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "tools"))
from policy_histframe import HISTORY_FRAME_S  # noqa: E402
from policy_modes import (decide_localization,  # noqa: E402
                          from_session_mode)
from .nav_loop import LoopCloser, LoopConfig, extract_features
from .nav_memory import NavMemoryStore, SessionWriter, make_thumbnail
from .nav_obb import PinholeIntrinsics
from .nav_prior import L_FREE, L_OCC, PriorConfig, PriorConsumer
from .nav_semantic import IncrementalSemanticMap, SemanticConfig
from .nav_semantic_vlm import SemanticVlmWorker, VlmCallable, is_dark_frame, resolve_vlm_config
from .nav_xsession import XSessionConfig, XSessionTracker, align_into_auto, align_world_tree
from .nav_mapping import (
    KeyframeGridMapper, MapperConfig, NavSession, clamp_ray_to_center,
    frontiers, major_frontiers, open_zones, stereo_points,
)
from .pacing import Gate, Pacer, sleep_until
from .stereo_backend import (StereoBusy, StereoWorkerError, close_las2, las2_aoti_build_start,
                             las2_aoti_status, las2_prewarm, las2_prewarm_status, las2_restart,
                             las2_worker_status, make_stereo_backend, stop_las2_aoti_build,
                             wait_prewarm_thread)

# 列 = base 的 x/y/z 轴在 SteamVR 站立系（x 右 y 上 z 后）中的坐标。
C_BASE = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])


def hmd_to_base_rotation(r_hmd: np.ndarray) -> np.ndarray:
    return C_BASE.T @ np.asarray(r_hmd, float).reshape(3, 3) @ C_BASE


def _rot_z_3x3(rad: float) -> np.ndarray:
    c, s = math.cos(float(rad)), math.sin(float(rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


# 极端头显姿态建图暂停门限：
# - 倾角 > 40°（r_ob[2,2] == cos(tilt) < 0.766）：平躺看天花板、深鞠躬盯脚面、倒立/翻滚；
# - 头显高度 < 0.72 × 站立参考高度：下蹲/坐地/平躺（nav_mapping 按站立 cam_h 投影高度，低头会错移地/墙高程）；
# - 房间水平偏移 > 0.40 m：表演大幅位移/躺卧头移（超过正常待机/行走/转身范围，且 DR 未叠加 playspace 平移）。
_EXTREME_TILT_COS = math.cos(math.radians(40.0))
_EXTREME_LOW_HEAD_RATIO = 0.72
_EXTREME_ROOMSCALE_OFFSET_M = 0.50


_SCIPY_PREWARM_LOCK = threading.Lock()
_SCIPY_PREWARM_STARTED = False


def _prewarm_scipy_sparse_async() -> None:
    """进程内仅触发一次后台导入 scipy.sparse/csgraph/splu，消除首次 frontiers/大图 A*/回环优化抖动。"""
    global _SCIPY_PREWARM_STARTED
    with _SCIPY_PREWARM_LOCK:
        if _SCIPY_PREWARM_STARTED:
            return
        _SCIPY_PREWARM_STARTED = True

    def _load() -> None:
        try:
            from scipy.sparse import csc_matrix, csr_matrix  # noqa: F401
            from scipy.sparse.csgraph import dijkstra  # noqa: F401
            from scipy.sparse.linalg import splu  # noqa: F401
        except Exception:  # noqa: BLE001 - 无 scipy 时各调用点自有回退
            pass

    threading.Thread(target=_load, name="navmesh-scipy-prewarm", daemon=True).start()


@dataclass
class OnlineNavConfig:
    # 世界米 = 追踪米 × world_scale（随 avatar 变）。唯一真值源：__post_init__ 把它推给 mapper / loop，
    # 两边各写一份时以这里为准（改 mapper.world_scale 不会生效，别在那边改）。
    world_scale: float = 0.755
    # world_scale 跟随头像缩放：开会话时把 world_scale 乘 本场眼高 ÷ 这个参考眼高（0.755 标定时的眼高）。
    # 2026-10-14 同世界同路线 A/B（默认 1.2577 vs 1.40）：OSC 世界速度不随缩放、双目 IPD 随缩放 ⇒
    # 只有双目单位→米这一侧要乘；DR 的 k 不动。眼高取 EyeHeightAsMeters → /avatar/eyeheight →
    # ScaleFactor（最后这个只对标定用的 avatar 成立）；都没收到就按 1 不改。0 = 关闭（固定 world_scale）。
    avatar_ref_eye_height_m: float = 1.2577
    # 启动自检：实测双目基线与期望差超过 tol 就报 baseline_mismatch（不停机：深度按实测基线算，几何仍对，
    # 只是噪声变了；但跨会话记忆不能混用）。0.126 = 自编驱动；发行版驱动是 0.063。0 表示不检查。
    expected_baseline_m: float = 0.126
    baseline_tol_m: float = 0.01
    osc_lag_s: float = 0.12          # OSC 速度比画面晚到约 0.12 s（2026-12-18/19 四场 ORB PnP + ZOH 标定最优 0.08–0.12 s；原 0.18 s 略过冲，与镜像帧龄 ~55 ms 一致）
    # OSC VelocityX/Z 乘这个系数再积分（米 = k × ∫|OSC|）。
    # 1.0（2026-10-14 由 0.85 改回）：两种不依赖初值、不按结果筛选的视觉法都给 k≈1.0 ——
    # ORB des3d+RANSAC 六场逐对中位 0.93–1.08、前进/后退/横移/斜向各档无系统差；稠密光流去失败对 0.99–1.02。
    # 旧 0.85 的两条出处已不成立：墙 ICP 的 rv 被初值锚住；run8_ruler 尺子 1.16–1.25 是起停瞬态里
    # k/滞后/τ 简并的产物（稳速穿越 0.98）。栅格指标随 k 单调、按面积归一后也选不出 k。
    # 见 Docs/FACTS.md 与 Docs/OSC速度尺度与回访拖影（2026-10-12）.md §2.10、§六。
    osc_speed_scale: float = 1.0
    # 非零速度的 ZOH 外推上限：VelocityX/Z 无心跳，静默只在短时间内等于"速度没变"
    # （实测需要外推非零速度的空档全部 ≤ 2.03 s）。静默超过 osc_zoh_max_s 后在 osc_zoh_fade_s
    # 内线性淡出到 0，避免丢掉"停下"那个 0 包时把最后一个速度永远积分下去（静止漂移 + 路程虚涨）。
    # 任一项为 0 = 不封顶（回到旧行为，只在明知道自己在赌时才这么配）。
    osc_zoh_max_s: float = 2.5
    osc_zoh_fade_s: float = 1.0
    # 航位推算的朝向取样：True = 每个积分子段按**该段中点**的 HMD 朝向旋转；
    # False = 旧行为（整批样本共用本帧朝向，系统性"偏超前"，转身时把早先那段位移多转一点）。
    # VelocityX/Z 是角色局部系（实测 atan2(vx,vz) 尖峰钉在 0°/±90°/180°，与 HMD 航向圆相关 ≤0.19），
    # 所以必须乘**被测量那一刻**的朝向。解析量级 ½·v·ω·ΔT·δ ≈ 8 cm/0.5 s（跑步 + 转身）；
    # 离线 A/B 见 .tmp/dr_lag_sweep3.py 的 end vs exact 两列（方向差 14.0°→12.2°）。
    # 关掉它只为对照，不是修复方案。
    dr_heading_midpoint: bool = True
    pose_hz: float = 20.0
    # 每帧双目只看得到脚前 ~1.3 m（世界米）到 range_m 那一条带：3 Hz 时跑步一帧走 1.3 m，
    # 带与带之间就是空白。SGBM 720×405 约 26 ms，10 Hz 占一个核的 1/4，近距急停也跟着变快。
    stereo_period_s: float = 0.1
    # 双目**解耦**（2026-10-24）：把"算视差 + 点云 + 近距判定"从位姿线程挪到独立线程。
    # 为什么必须拆：块内联在位姿 tick 里，块耗时直接吃位姿预算。实测（A770）
    #   SGBM 720 ~21 ms / LAS2 编译版 720 ~51 ms，而位姿 tick 预算 50 ms（pose_hz=20）。
    #   内联 ⇒ 位姿被压到约 11 Hz；拆开 ⇒ 位姿不再被拖，实测 18.79 → 18.78 Hz（零损失）。
    # ⚠️ 采集（read_stereo）仍留在位姿线程：D3D11 立即上下文不是线程安全的，
    #    OpenVRSensors 的方法只能在感知线程里调（见 OpenVRSensors 文档串）。
    decoupled: bool = True
    # 视差后端（backend/stereo_backend.py）："las2"（LAS2-M，XPU）或 "sgbm"（CPU）。
    # las2 载不起来（发行包 / `.venv` 没有 torch、没有 XPU、缺权重）⇒ errors 里记 stereo_backend、退回 sgbm。
    # las2 首帧要编译 70–330 s，期间没有双目 ⇒ 控制按 stereo_stale 停车，不会盲走。
    # 实测（A770，部署块 p50）：720 档 51 vs SGBM 21 ms；1080 档 58.7 vs 64.6 ms；
    # 20261025_202630 真机（VRChat 同跑）SGBM 1080 档 85.9 ms，队列满丢了 16% 关键帧决策。
    # ⚠️ las2 编译需 MSVC cl + PYTHONUTF8=1（_tc_run314.bat）。纯 `.venv` 启动没有 torch，
    #    但 `stereo_subprocess=True` 时由 .venv_las 的子进程去载，本进程照常吃 LAS2。
    stereo_backend: str = "las2"
    # 后端启动时在后台线程预热 LAS2（``prewarm``）：热缓存下首帧也要 ~80 s，冷编译 ~5 min。
    # 预热尺寸按 capture_width 猜（见 ``prewarm_shape``）；猜错档只是会话首帧照旧再编一次。
    stereo_prewarm: bool = True
    # LAS2 跑独立子进程（默认开）。为什么：主后端留在 .venv（py3.12）也要能用 LAS2 ——
    # 父进程全程不 import torch，子进程由 stereo_backend 用 `.venv_las` 的 3.14 解释器拉起，
    # 有没有 torch / XPU 由子进程自己报（起不来 = 本会话退回 SGBM，后端不受影响）。
    # 顺带把 torch.compile 的 GIL 争用挪出本进程（2026-10-24 实测 Dynamo guard 在争用下慢 81.5×）。
    # 关掉 = 回到进程内后端（只有从 .venv_las 启动时可用），留给 A/B。
    stereo_subprocess: bool = True
    stereo_min_period_s: float = 0.02    # 解耦线程最小间隔：算得比这快也要让出 CPU 给位姿线程    # 双目采集宽度下限（像素）。走 mip 链：实际输出取仍不小于它的最深一级。
    # ⚠️ 实际分辨率由镜像纹理决定：镜像 = AnyaDance 驱动 render × 1.5（SteamVR 滑块不改它）。
    #   驱动 1440×810（现行）⇒ 镜像 2160×1212 ⇒ 1080 = mip1 1080×606 / fx 303.75；
    #   驱动 1920×1080（旧）⇒ 镜像 2880×1620 ⇒ 1080 拿到 mip1 1440×810 / fx 405、720 = mip2 720×405。
    # 深度尺度不随它变（fx 与视差同比例变）；SGBM 视差范围按 fx 自动缩放（720/1080/1440 档 nd 64/96/128）。
    # 1080 档部署块 p50：LAS2 58.7 ms、SGBM 64.6 ms（720 档 51 / 21 ms），都在 10 Hz 预算内。
    capture_width: int = 1080
    control_hz: float = 10.0
    # 竖向里程（2026-10-28）：用 OSC VelocityY 积分出 T_dr[2,3]。
    # 为什么默认关：① 现有录制里 ``T_dr[2,3]`` 从来是 0，打开会改变位姿图/导出/导航的行为；
    # ② ``VelocityY`` 只在变化时发包（变化驱动），需要配 ``Grounded`` 做 ResetZ，
    #    而 Grounded 的可靠性没独立验证过；
    # ③ ``enable_z``（位姿图）不等于竖向里程 —— 位姿图的 z 边来自 PnP，
    #    与这里积分的 ``dr_z`` 是**两个独立的竖直信息源**。都打开才能让位姿图的
    #    z 里程边有非零的初始化（否则回环边在 z 维没有参照）。
    # 实测（`20261026_184318` 的 ``vert.jsonl``）：11 次台阶事件、每次落差 5–7 cm、净 −0.682 m。
    enable_vertical: bool = False
    map_min_interval_s: float = 0.3  # 栅格化已是增量（853 帧 ~50 ms），且不再占着导航锁
    map_adaptive_refresh: bool = True  # 导航时缩短新帧等待，地图明显落后时限制前进速度
    loop_mapper_min_interval_s: float = 3.0      # 高频小回环合并写入 mapper.update_poses 的最小间隔（秒），避免小地图连环全量 rasterize
    loop_mapper_immediate_shift_m: float = 0.25  # 累计/单次回环修正 >= 该值（世界米）时绕过合并间隔立即同步位姿
    # 每批最多吃多少个关键帧。见 _mapping_loop 的注释：不设上限时 pending 积压会让单次
    # rasterize 变成全量重投（418 帧实测 21.9 s、610 帧约 30 s），而且积压越多越慢。
    # 2026-10-29 1→4（饱和文档 §七·②）：固定开销摊薄，610 帧规模每帧省 ≈100 ms；
    # ρ 1.37→1.21（仅缓解），配合 ④ 落盘移线程才进稳定区。测试上限 ≤4 保持一致。
    map_max_kf_per_batch: int = 4
    # kf_img 落盘最大宽度（像素）。0 = 原生分辨率（默认，向后兼容：所有离线立体基准
    # 都假设 kf_img = 采集分辨率）。>0 时 PNG 等比缩到该宽度再写（npz/K 不动，
    # 逐帧实际宽度记进 events 的 kf 行 img_w）。720 省 69 ms/帧（§4.2）——
    # ⚠️ 代价是取色与重算视差的精度，开之前先读饱和文档 §七·③。
    record_img_max_w: int = 0
    kf_dist_m: float = 0.4           # 世界米；< 条带深度，快走也首尾相接
    kf_turn_deg: float = 25.0
    kf_max_age_s: float = 3.0        # 原地不动时也隔这么久补一帧（刷新动态物体、给射线清除新视线）
    # 原地不动（离上一关键帧 < still_m 且转角 < still_deg）补的帧**替换**上一帧的点云，不叠加：
    # 同一视角叠 N 份只会把深度噪声放大 N 倍。21 min 录制 3014 帧里约 43% 是这种帧。
    kf_still_m: float = 0.1
    kf_still_deg: float = 10.0
    # 快速转头时推迟关键帧：HMD 朝向与画面有时差，转得快点云就被甩歪。兜底：推迟超过 defer_max_s
    # 或期间走了 defer_max_m 就照取，原地连转不会整段没帧、边走边转不会断带。
    # 2026-09-30 回放（替换+推迟+β=1 合计）：21 min 录制路径上障碍格 251→13、可走 221→265 m²；
    # run5/run6 路径障碍仍为 0，可走面积持平（30°/s 阈值会让 run6 丢 5 m²，故取 45）。
    kf_defer_dps: float = 45.0
    kf_defer_max_s: float = 1.0
    kf_defer_max_m: float = 0.8
    trail_period_s: float = 0.2
    pose_stale_s: float = 0.5
    stereo_stale_s: float = 0.8
    dr_sigma_m: float = 0.2          # 相对**自身地图**的误差，不是全局误差
    move_hold_ms: int = 400
    stop_ahead_m: float = 0.7        # 世界米；近距急停检测区（低速下限）
    stop_min_pts: int = 40
    # 自身手部/前臂/躯干胸口点云剔除（追踪米）：用同帧 OpenVR 手柄与髋/头显位姿构造紧凑胶囊体，
    # 剔除摆臂、挥手、胸前手势及低头看到自身领口/胸口引发的假近障与幽灵障碍建图；不扩大 min_range_m，不影响贴墙急停。
    self_hand_cull: bool = True
    self_hand_radius_m: float = 0.18
    self_forearm_radius_m: float = 0.15
    self_torso_radius_m: float = 0.30
    # 基于单帧双目深度（1–4 cm 精度，无全局漂移）的动态速度衰减 + 轻柔侧向避障
    local_avoid: bool = True
    cold_start_exit: bool = True     # explore 遇到 start_unknown 盲区时，仅在双目确认前方有平地时自动缓行脱盲
    obstacle_escape: bool = True     # goto/explore 遇到 start_obstacle/start_too_narrow 时，转向最近 center 并在双目+栅格确认安全后缓行脱困
    bump_barrier_detect: bool = True # 透明玻璃/空气墙检测：无双目障碍却持续前推零位移时，记录会话级物理碰壁障碍并触发重规划
    explore_speed_scale: float = 0.33 # 探索闲逛时的速度倍率（VRChat ~1.02 m/s → ARDY 源骨架 ~1.23 m/s，对齐自然散步分布）
    goto_speed_scale: float = 0.36    # 点到点 goto 的速度倍率（VRChat ~1.16 m/s → ARDY 源骨架 ~1.39 m/s，避免 2.0 m/s 劈叉大跨步）
    explore_pause_s: float = 1.0     # 到达前沿后短暂停顿张望（秒；同时后台规划下一前沿并补帧）
    radius_m: float = 0.25
    yaw_jump_dps: float = 400.0      # 调度器转向上限 360°/s，留点余量
    yaw_jump_min_deg: float = 10.0
    mapper: MapperConfig = field(default_factory=MapperConfig)
    # 跨会话地点检索（P0）：世界索引装载/查询/约束写回。确认对只写约束不碰位姿图（隔离层）。
    xsession: XSessionConfig = field(default_factory=XSessionConfig)
    # 世界先验消费（P0.3b）：会话中攒够跨会话约束 ⇒ 在线估 gauge ⇒ 注入 <world>/prior/
    # 的三态先验（产出见 research/tools/offline_fusion.py --write-prior）。默认开，带质量闸；
    # 没有先验文件 / gauge 不够格时零注入（状态如实进 status()["prior"]）。
    prior: PriorConfig = field(default_factory=PriorConfig)
    # 在线增量 3D 语义 OBB 建图（默认关；零额外显存，异步调用 .env 云端 VLM）。
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    loop_closure: bool = True
    loop: LoopConfig = field(default_factory=LoopConfig)
    # 录制上限。⚠️ 2026-10-29 由 2048 提到 4096：实测（20261029_024332）1080p 彩色录制每帧
    # **2.66 MB**（npz 1.03 + 2×PNG 1.62），2048 MB 只够 772 帧 / 476 s，而会话跑了 1026 s
    # ⇒ 54% 的行程一帧没留。4096 MB ≈ 1540 帧 ≈ 940 s，仍不够一小时级录制，
    # 那种场合请同时把 record_img_max_w 设 720（PNG 降到约 1/4）。
    record_max_mb: float = 4096.0
    # 会话末自动**并树**（P0 §洞4 的世界树 pass，跑在采纳线程里、逐对采纳之后）。
    # 为什么需要它：逐对采纳只把本场挂到"它看见最多的那一个"旧会话上，看不到**别的会话之间的桥** ——
    # 实测漏过：`050848→035644` 有 18 条够格约束，但 035644 自己从没被采纳 ⇒ 那 18 条因
    # "坐标系不同根"被丢（先验的 gauge 因此少了最有用的一批票）。世界树按整张约束图选根 + 链式采纳，
    # 顺手把孤立会话收进来。关掉它 = 回到"要手动跑 research/tools/xsession_align.py --world-tree"。
    xsession_world_tree: bool = True
    # 覆盖可视化（纯显示，不进三态/规划）：粗格边长（追踪米）、走过走廊的 hull 半径（世界米）、
    # "近看且密"的近看点数阈值（粗格）、趋势历史条数（≈5 min @2 Hz）。
    cov_coarse_m: float = 0.30
    cov_hull_m: float = 3.0
    cov_sparse_pts: float = 8.0
    cov_hist_len: int = 600

    def __post_init__(self) -> None:
        if self.mapper.world_scale != self.world_scale:
            self.mapper = replace(self.mapper, world_scale=self.world_scale)
        if self.loop.world_scale != self.world_scale:
            self.loop = replace(self.loop, world_scale=self.world_scale)
        if self.semantic.world_scale != self.world_scale:
            self.semantic = replace(self.semantic, world_scale=self.world_scale)
        if self.xsession.loop.world_scale != self.world_scale:
            self.xsession = replace(self.xsession,
                                    loop=replace(self.xsession.loop, world_scale=self.world_scale))

    @classmethod
    def from_plugin(cls, nav: Any) -> "OnlineNavConfig":
        """由 ``config.NavmeshConfig`` 构造：顶层字段 + online/mapper/loop/prior/semantic 五组覆盖项（键已在 config 校验）。"""
        mapper = replace(MapperConfig(), **dict(nav.mapper))
        loop = replace(LoopConfig(), **dict(nav.loop))
        prior = replace(PriorConfig(), **dict(getattr(nav, "prior", ())))
        semantic = replace(SemanticConfig(), **dict(getattr(nav, "semantic", ())))
        return cls(world_scale=nav.world_scale, expected_baseline_m=nav.expected_baseline_m,
                   baseline_tol_m=nav.baseline_tol_m, loop_closure=nav.loop_closure,
                   mapper=mapper, loop=loop, prior=prior, semantic=semantic, **dict(nav.online))


def check_baseline(measured_m: float, cfg: OnlineNavConfig) -> dict[str, Any]:
    """实测基线对期望。``ok`` 为 None 表示不检查；非有限值一律转为 None。"""
    meas_raw = float(measured_m)
    meas_val = round(meas_raw, 4) if math.isfinite(meas_raw) else None
    exp_raw = float(cfg.expected_baseline_m)
    if not math.isfinite(exp_raw) or exp_raw <= 0.0:
        return {"ok": None, "measured_m": meas_val, "expected_m": None}
    tol_raw = float(cfg.baseline_tol_m)
    tol_val = tol_raw if math.isfinite(tol_raw) else None
    ok = meas_val is not None and tol_val is not None and abs(meas_raw - exp_raw) <= tol_val
    return {"ok": bool(ok), "measured_m": meas_val, "expected_m": exp_raw,
            "tol_m": tol_val}


_SCALE_RANGE = (0.2, 5.0)      # 超出这个倍数的缩放读数当作坏值，不用
_RESCALE_TOL = 0.01            # 会话中缩放偏离开头读数超过 1% ⇒ 地图作废、重开会话
_RESCALE_SETTLE_S = 2.0        # 新读数要稳住（±0.5%）这么久才重开：拖动缩放手势是连续变的
_RESCALE_CHECK_S = 1.0


def avatar_scale_factor(snapshot: dict[str, Any], ref_eye_m: float) -> tuple[float, str]:
    """头像缩放倍数（相对 world_scale 标定时的眼高）及来源。拿不到 / 关闭时返回 ``(1.0, 原因)``。"""
    if not ref_eye_m or ref_eye_m <= 0:
        return 1.0, "disabled"
    for key, div in (("EyeHeightAsMeters", ref_eye_m), ("/avatar/eyeheight", ref_eye_m), ("ScaleFactor", 1.0)):
        try:
            v = float(snapshot.get(key))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and _SCALE_RANGE[0] <= v / div <= _SCALE_RANGE[1]:
            return v / div, key
    return 1.0, "none"


class RateMeter:
    """最近 N 次事件的**实际**频率。用来把「配置的频率」和「跑出来的频率」分开报。

    为什么必须外显：`stereo_period_s = 0.1` 意图 10 Hz，但门写的是
    `if tick >= next_stereo: next_stereo = tick + stereo_period_s`，而 `tick` 是
    **位姿循环的实际节拍**。位姿循环跑不满 `pose_hz` 时，这个门会被**向上量化到整数个
    tick** —— 0.1 s / 0.063 s = 1.59 ⇒ 只能等到第 2 个 tick，实际步长变成 2 tick =
    0.126 s = 7.94 Hz，比配置低 21%，而**此前没有任何字段报过这件事**。

    🔴 与 `baseline_m` 同类：声明值（配置/驱动）不等于生效值。凡是「按周期推进」的量，
    都要有一个实测频率跟它并排，否则缺口只能靠事后从日志反推。

    ⚠️ 读数只在**最近 N 次**上算，长会话里换速度档后它会跟着变；`samples` 说明窗口多满。
    """

    __slots__ = ("_t",)

    def __init__(self, n: int = 64) -> None:
        self._t: deque[float] = deque(maxlen=n)      # maxlen 就是窗口大小

    def mark(self, t: float) -> None:
        self._t.append(t)

    def hz(self) -> float | None:
        """窗口内 (n−1)/跨度。样本 < 2 时返回 None（不是 0 —— 那会被读成卡死）。"""
        t = self._t
        if len(t) < 2:
            return None
        span = t[-1] - t[0]
        return None if span <= 0.0 else (len(t) - 1) / span

    def gap_p50_s(self) -> float | None:
        """间隔中位。**这个数才看得出「量化台阶」**：它应当等于整数个位姿 tick。"""
        try:
            vals = list(self._t)
        except RuntimeError:          # 另一线程正在改写 deque
            return None
        if len(vals) < 3:
            return None
        return float(np.median(np.diff(vals)))

    def samples(self) -> int:
        return len(self._t)


@dataclass(frozen=True)
class _MapObservation:
    """地图实际包含的最新关键帧。重规划不能把旧观测的时间和里程刷新。"""

    kf: int
    at_s: float
    dist_m: float
    yaw: float

    def forward_cap(self, now: float, dist_m: float, kf_dist_m: float) -> float | None:
        # 时间和里程都超限才降速。静止补帧、纯转向和回环平移不增加 OSC 里程。
        age = now - self.at_s
        moved = dist_m - self.dist_m
        budget = max(0.8, 2.0 * kf_dist_m)
        if not (math.isfinite(age) and math.isfinite(moved) and age > 0.6 and moved > budget):
            return None
        # 把下一段同等延迟内的行程压回预算，保留缓行能力，决不抬高本来更低的速度；
        # 刚越过里程预算的前 0.18 m 线性斜坡切入，消除单拍关键帧边界上的巡航阶跃顿挫。
        raw_cap = max(0.55, budget / age)
        ramp_frac = min(1.0, (moved - budget) / 0.18)
        if ramp_frac >= 1.0:
            return raw_cap
        return raw_cap + (1.0 - ramp_frac) * max(0.0, 1.25 - raw_cap)


class KeyframePolicy:
    """双目帧要不要成为关键帧。``decide`` 返回 None（不取）、``"new"``（追加）或
    ``"refresh"``（原地补帧：点云替换上一关键帧的，位姿/回环节点照留）。在线与离线回放共用。"""

    def __init__(self, cfg: OnlineNavConfig) -> None:
        self.cfg = cfg
        self.scale = cfg.world_scale
        self.xy: np.ndarray | None = None
        self.yaw = 0.0
        self.at = -math.inf
        self.defer_since: float | None = None
        self.deferred = 0
        self._prev: tuple | None = None          # 上一次 _take 之前的状态，给 undo 用

    def decide(self, t: float, xy: np.ndarray, yaw: float, yaw_rate_dps: float) -> str | None:
        c = self.cfg
        if self.xy is None:
            return self._take(t, xy, yaw, "new")
        d = float(np.hypot(*(np.asarray(xy[:2], float) - self.xy))) * self.scale
        dyaw = abs(math.degrees(_wrap(yaw - self.yaw)))
        moved = d >= c.kf_dist_m or dyaw >= c.kf_turn_deg
        if not moved and t - self.at < c.kf_max_age_s:
            return None
        if not (abs(yaw_rate_dps) <= c.kf_defer_dps):
            if self.defer_since is None:
                self.defer_since = t
            if t - self.defer_since < c.kf_defer_max_s and d < c.kf_defer_max_m:
                self.deferred += 1
                return None
        # defer 一旦开过（defer_since 非 None，_take 才会清它），说明上一关键帧
        # 之后有过一段「快转中被推迟」的时间，本帧要么是超时兜底取到的、要么是
        # 转速刚回落时取到的——两者都还在快转的余波里。这种帧一律按 new 处理：
        #   * refresh 的代价远大于 new —— 它替换上一关键帧的点云（:925-927），
        #     并连带删掉那一帧的回环词袋（nav_xsession.on_keyframe）与磁盘上的
        #     kf npz / thumb jpg（nav_memory._write_kf），删掉的东西找不回来；
        #   * 判成 new 只是多一份噪声，判成 refresh 是拿模糊帧覆盖好帧并丢数据。
        # 只在原地（d、dyaw 都很小）时才可能走到 refresh，而 defer 恰恰只在
        # 净位移很小时才持续——原地快摆头/抖动是最典型的触发场景。
        if self.defer_since is not None:
            return self._take(t, xy, yaw, "new")
        kind = "refresh" if (not moved and d < c.kf_still_m and dyaw < c.kf_still_deg) else "new"
        return self._take(t, xy, yaw, kind)

    def _take(self, t: float, xy: np.ndarray, yaw: float, kind: str) -> str:
        self._prev = (self.xy, self.yaw, self.at, self.defer_since)
        self.xy, self.yaw, self.at, self.defer_since = np.asarray(xy[:2], float).copy(), yaw, t, None
        return kind

    def undo(self) -> None:
        """撤销上一次取帧：这一帧没送到双目线程（解耦队列满），等于没取过。

        不撤的话下一帧要从这个**没落盘**的位置再走满 ``kf_dist_m`` 才判 ⇒ 关键帧间距被拉稀
        （20261025_202630：丢了的间隔中位 1.16 m vs 0.56 m）。撤了下一拍照常再判。
        只撤一次：连续两次 undo 没有意义（中间必然有过一次 decide）。
        """
        if self._prev is not None:
            self.xy, self.yaw, self.at, self.defer_since = self._prev
            self._prev = None


class SessionRecorder:
    """默认不开。把一次在线会话的原始输入落盘，离线能按同样顺序重放建图/回环（长时间场景复现）。

    目录内容：``meta.json``（配置、传感器）、``hmd.jsonl``（每个位姿周期的 HMD 旋转，base 系）、
    ``osc.jsonl``（新到的 OSC 速度样本）、``vert.jsonl``（OSC VelocityY / Grounded）、
    ``params.jsonl``（内置运动/缩放参数逐条原始值 ``{"t","n","v"}``，含 Upright / AngularY / VelocityMagnitude /
    ScaleFactor / /avatar/eyeheight 等；开录时的缓存值另在 meta.json ``avatar``）、
    ``devices.jsonl``（关键帧拍上全部已连接 OpenVR 设备 ``{"t","d":[{"i","c","r","v","T"(3×4 追踪站立系),
    "serial"/"model"/"sys"/"ctype"}]}``，``t`` 与 events 里该关键帧的 ``t`` 相同；自身身体/手进点云的离线标注用）、
    ``events.jsonl``（关键帧/trail/回环，按建图线程处理顺序）、
    ``astar_guidance.jsonl``（与策略图像同一 tick 的 A* 局部路径、置信度和失效原因）、
    ``kf/<id>.npz``（点云 + 航位推算位姿 + 入图位姿 + ORB 特征）、``final_poses.npz``（停止时的回环位姿）；
    ``images=True`` 时另有 ``kf_img/<id>_{L,R}.png``（关键帧左右原图，采集分辨率；彩色按 OpenCV 惯例
    RGB→BGR 后写，PNG 颜色是对的，``cv2.imread`` 读回 BGR；只有灰度就存灰度。
    ⚠️ 2026-10-25 修之前的彩色录制（如 20261025_202630）没转，PNG 红蓝互换：``imread`` 的数组直接当 RGB 用）。

    感知线程只往内存缓冲里追加（``line``），所有磁盘写都在建图线程（``flush`` / ``keyframe``）里做。
    写失败或超出上限就停录并留痕，不影响导航。
    """

    def __init__(self, root: Path, max_bytes: float, meta: dict[str, Any], images: bool = False) -> None:
        self.dir = Path(root)
        # 关键帧左右原图另存 ``kf_img/<id>_{L,R}.png``（720 / 视差 64 档下每帧两图约 0.26 MB；
        # 彩色是同尺寸的 3 倍，约 0.78 MB，见 navmesh.html 的提示）。
        # 用途：离线重算视差 / 稠密重定位 / 跨经过对齐 / 给点云上色 —— kf/*.npz 只有体素点和稀疏 ORB。
        self.images = bool(images)
        (self.dir / "kf").mkdir(parents=True, exist_ok=True)
        self.max_bytes = float(max_bytes)
        self.bytes = 0
        self.keyframes = 0
        self.dropped = 0     # 护栏触发后丢弃的帧数（写了不落盘的量）
        self.stopped: str | None = None
        self._lock = threading.Lock()
        self._buf: list[tuple[str, str]] = []
        self._files: dict[str, Any] = {}

        # 🔴 2026-10-29 落盘移出建图线程（饱和文档 §七·④）：keyframe() 只把载荷排进本队列
        # 就返回，np.savez + 2×PNG（实测 146 ms/帧 = 建图线程服务时间的 25%）由**专职写线程**做。
        # 顺序保证：单写线程按 FIFO 写；events.jsonl（同步写、很便宜）与 kf 文件的先后不影响
        # 任何读侧逻辑 —— 离线工具按 events 的 k 找文件，不按 mtime/文件先后。
        # 停止语义：close() 时 join 写线程；写失败照旧走 _halt（录制停、导航照常）。
        # kf_img 降宽（§七·③）：meta['record_img_max_w']>0 时 PNG 缩到该宽度再写（K/npz 不动，
        # 逐帧实际宽度记进 events 的 kf 行，取色侧按宽度回算 u,v）。默认 0 = 原生分辨率。
        self.img_max_w = int(meta.get("record_img_max_w") or 0)
        self._q: "queue.Queue[tuple[int, dict[str, np.ndarray], list[np.ndarray] | None] | None]" = queue.Queue()
        self._writer = threading.Thread(target=self._writer_loop, name="navmesh-recorder-writer", daemon=True)
        self._writer.start()

        self._write("meta.json", json.dumps(meta, ensure_ascii=False, indent=1, default=_json_default))

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"dir": str(self.dir), "keyframes": self.keyframes, "mb": round(self.bytes / 1e6, 1),
                    "stopped": self.stopped, "images": self.images,
                    "dropped": self.dropped}

    def line(self, name: str, obj: dict[str, Any]) -> None:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=_json_default)
        with self._lock:
            if self.stopped is None:
                self._buf.append((name, text))

    def flush(self) -> None:
        with self._lock:
            buf, self._buf = self._buf, []
            if self.stopped is not None:
                return
            try:
                for name, text in buf:
                    f = self._files.get(name)
                    if f is None:
                        f = self._files[name] = open(self.dir / f"{name}.jsonl", "a", encoding="utf-8")
                    f.write(text + "\n")
                    self.bytes += len(text) + 1
                for f in self._files.values():
                    f.flush()
            except OSError as exc:
                self._halt_locked(f"write_failed: {exc}")
            self._check_size_locked()

    def keyframe(self, k: int, pts: np.ndarray, T_dr: np.ndarray, T_map: np.ndarray, dist_m: float,
                 feat: Any, images: tuple[np.ndarray, np.ndarray] | None = None,
                 *, copy_images: bool = True) -> None:
        """排队落盘（2026-10-29 起异步）：本函数在**建图线程**里被调，只做拷贝+入队，
        np.savez/2×PNG 的 146 ms 全部移交专职写线程（见 __init__ 注释）。
        停止后仍可安全调用（直接丢弃）——与旧同步行为一致。
        失败语义：写线程里 OSError → _halt（录制停、导航照常），与旧路径相同。
        关键帧**计数**（keyframes）在入队时加：size_limit 检查移到写线程，
        极端情况下会多排几帧才停 —— 上限本就是 MB 级护栏，误差可忽略。
        """
        arrays: dict[str, np.ndarray] = {"pts": np.asarray(pts, np.float32), "T_dr": np.asarray(T_dr, float),
                                         "T_map": np.asarray(T_map, float), "dist_m": np.array(float(dist_m))}
        if feat is not None:
            arrays.update(uv=feat.uv, des=feat.des, xyz=feat.xyz, des3d=feat.des3d, K=feat.K,
                          size=np.array(feat.size), eye_y=np.array(feat.eye_y))
        imgs = None
        if images is not None and self.images:
            # 外部调用默认拷贝防复用；若调用方（如 _commit_keyframe）已独占拷贝则直接转交。
            imgs = [np.array(img, copy=True) for img in images] if copy_images else list(images)
        with self._lock:
            if self.stopped is not None:
                return
            self.keyframes += 1
        self._q.put((int(k), arrays, imgs))

    def _writer_loop(self) -> None:
        """专职写线程：FIFO 消费 keyframe 队列；None = 收工（close 发）。"""
        while True:
            job = self._q.get()
            if job is None:
                return
            k, arrays, imgs = job
            with self._lock:
                if self.stopped is not None:
                    # 护栏（size_limit / 写失败）已触发：丢弃余下队列（旧同步语义）。
                    # 计数上报 —— 20261029_024332 实测有 531 帧「已采集、已入图、没落盘」，
                    # 是这次 size_limit 会话丢数据的真实规模，下次必须能一眼看到。
                    self.dropped += 1
                    continue
                    continue          # 护栏（size_limit / 写失败）已触发：丢弃余下队列（旧同步语义）
            try:
                self._write_keyframe(k, arrays, imgs)
            except OSError as exc:
                with self._lock:
                    if self.stopped is None:
                        self._halt_locked(f"write_failed: {exc}")
                return

    def _write_keyframe(self, k: int, arrays: dict[str, np.ndarray],
                        imgs: list[np.ndarray] | None) -> None:
        path = self.dir / "kf" / f"{k:06d}.npz"
        np.savez(path, **arrays)   # 不压缩：点云压不了多少（现在是写线程在占，不占建图线程）
        with self._lock:
            self.bytes += path.stat().st_size
            self._check_size_locked()
        if imgs is not None and self.images:
            # PNG 无损（视差要亚像素，JPEG 的块效应会直接变成深度偏置）；压缩级 1 求快。
            # 感知线程传来的是 RGB（OpenVR 镜像纹理格式，`openvr_mirror.py::read_stereo_rgb`），
            # 但 ``cv2.imwrite`` 把数组当成 BGR 写 PNG，所以这里**必须转 BGR**——否则落盘红蓝反。
            # 下游研究脚本 ``imread`` 读回来又是 BGR（OpenCV 惯例），颜色就对得上。灰度图不受影响。
            (self.dir / "kf_img").mkdir(exist_ok=True)
            for eye, img in zip("LR", imgs):
                out = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                if self.img_max_w and out.shape[1] > self.img_max_w:
                    # §七·③：只降 PNG 宽度（等比），K/npz 不动；实际宽度由调用方记进 events。
                    h2 = max(1, int(round(out.shape[0] * self.img_max_w / out.shape[1])))
                    out = cv2.resize(out, (self.img_max_w, h2), interpolation=cv2.INTER_AREA)
                ip = self.dir / "kf_img" / f"{k:06d}_{eye}.png"
                if not cv2.imwrite(str(ip), out, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"imwrite failed: {ip.name}")
                with self._lock:
                    self.bytes += ip.stat().st_size

    def drain(self, timeout_s: float = 30.0) -> None:
        """等写线程把手头队列清空（测试与「停录前确认落盘」用）。不停录。"""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not self._q.empty():
            time.sleep(0.01)
        # 队列空 ≠ 当前帧写完：再给写线程一个队头确认窗口。
        time.sleep(0.05)

    def close(self, final_poses: dict[int, np.ndarray] | None) -> None:
        self.flush()
        # 先排哨兵再 join：写线程把手头队列写**完**才退出（FIFO）⇒ close 返回后
        # kf/*.npz 与 final_poses.npz 都已落盘，离线工具可以立即整目录使用。
        # join 超时（30 s > 单帧 146 ms × 任何合理积压）只能发生在磁盘故障时：
        # 此时写线程多半已经 _halt，录制停、导航照常，与旧失败语义一致。
        self._q.put(None)
        self._writer.join(timeout=30.0)
        with self._lock:
            # 2026-10-29 修：原来 `and self.stopped is None` 会让 **size_limit 停录的会话完全没有
            # final_poses.npz**（20261029_024332 实测：772 帧、405 m 的录制一条位姿都没有，
            # 导出只能临时从 kf/*.npz 的 T_map 拼表）。位姿表 ~100 KB，比一帧的 1/26，
            # 停录时照写 —— 它记录的是「停录时刻的位姿图状态」，与是否继续录无关。
            # 仅在写失败时才跳过（_halt 已经把 stopped 设成 write_failed）。
            if final_poses and self.stopped in (None, "size_limit"):
                ids = sorted(final_poses)
                try:
                    np.savez_compressed(self.dir / "final_poses.npz", ids=np.array(ids),
                                        T=np.stack([np.asarray(final_poses[k], float) for k in ids]))
                except OSError as exc:
                    self._halt_locked(f"write_failed: {exc}")
            if self.stopped is None:
                self.stopped = "closed"
            self._close_files_locked()

    def write_meta_tail(self, obj: dict[str, Any]) -> None:
        """停止时把终态统计并进 meta.json（§六·1：stereo_drops 此前从不落盘）。
        与 meta 主体分开写：读侧拿 meta.get("final") 判有没有，旧录制天然没有。
        """
        try:
            mp = self.dir / "meta.json"
            meta: dict[str, Any] = {}
            if mp.exists():
                meta = json.loads(mp.read_text(encoding="utf-8"))
            meta["final"] = obj
            mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=_json_default),
                          encoding="utf-8")
        except (OSError, json.JSONDecodeError) as exc:
            with self._lock:
                if self.stopped is None:
                    self._halt_locked(f"meta_tail_failed: {exc}")

    def _write(self, name: str, text: str) -> None:
        (self.dir / name).write_text(text, encoding="utf-8")
        self.bytes += len(text.encode("utf-8"))

    def _check_size_locked(self) -> None:
        if self.stopped is None and self.bytes >= self.max_bytes:
            self._halt_locked("size_limit")

    def _halt_locked(self, reason: str) -> None:
        self.stopped = reason
        self._buf = []
        self._close_files_locked()

    def _close_files_locked(self) -> None:
        for f in self._files.values():
            try:
                f.close()
            except OSError:
                pass
        self._files = {}


def _rnd(v: float | None, nd: int = 3) -> float | None:
    """四舍五入，但 None 保持 None（别把「还没测到」写成 0）。"""
    return None if v is None else round(float(v), nd)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


class HeadingTrack:
    """近 ~1 s 的 (时刻, 展开 yaw)，给 ``DeadReckoner`` 按**积分区间中点**取朝向。

    为什么另起一份而不是复用感知循环里的 ``yaw_hist``（0.25 s，给转速用）：积分区间要
    覆盖到上一个位姿周期，跨静默时还可能更长；两处口径不同，各留各的，互不改对方的窗口。

    只记 (t, yaw)，不记整帧旋转：积分只要基向量 [:,0]，一个标量够。yaw 在这里**展开**
    （跨 ±π 累加），插值才不会在 ±π 附近跳变。
    """

    def __init__(self, span_s: float = 1.0) -> None:
        self.span = float(span_s)
        self._t: list[float] = []
        self._y: list[float] = []

    def push(self, t: float, yaw: float) -> None:
        t = float(t)
        if self._t and t <= self._t[-1]:
            # 时钟回退 / 重复 tick：只改最后一点，不制造非单调序列（np.interp 要求升序）。
            self._t[-1], self._y[-1] = t, float(yaw)
            return
        y = float(yaw)
        if self._y:
            y = self._y[-1] + _wrap(y - self._y[-1])
        self._t.append(t)
        self._y.append(y)
        while len(self._t) > 2 and self._t[-1] - self._t[0] > self.span:
            self._t.pop(0)
            self._y.pop(0)

    def at(self, t: float) -> float | None:
        """t 处的朝向（弧度）；落在已知区间之外返回 None（调用方退回当前朝向）。"""
        if len(self._t) < 2 or not (self._t[0] <= t <= self._t[-1]):
            return None
        return float(np.interp(t, self._t, self._y))

    def span_s(self) -> float:
        """当前覆盖时长（秒）。自检用：远小于一个位姿周期说明历史没在喂。"""
        return 0.0 if len(self._t) < 2 else self._t[-1] - self._t[0]


class DeadReckoner:
    """OSC 本地速度（ZOH 前值保持）× HMD 朝向 → 地图系位姿（追踪米）。

    积分到 now，超出最后一个样本的部分按前值外推（VRChat 速度是变化驱动的，静默 = 没变）。
    迟到样本（时间戳早于已积分时刻）只从现在起生效，不回改历史。

    ``osc_lag_s``：t 时刻身体的运动在 t+lag 才由 OSC 报出，积分结果是 lag 之前的位置，
    所以输出 = 积分位置 + 当前速度 × lag（只加在输出上，不写回积分）。旧实现把积分终点
    推到 now+lag，但迟到样本同样从 now+lag 起生效，两者相互抵消，等于没补。
    代价：起步/停下时输出沿运动方向跳 v×lag（跑步约 0.5 m）。

    ## 非零速度的 ZOH 外推必须封顶（2026-10 静止漂移修复）

    VelocityX/Z 是**变化驱动、没有心跳**的通道：静止不发包，匀速也不发包，所以
    "静默"在信息上等于"速度没变"——**但只在短时间内成立**。实测（Docs/SLAM米制复测报告
    2026-09-24 §3.1，以及 navmesh_recordings/20260929_045615 回放）需要拿非零速度跨空档
    外推的空档全部 ≤ 2.03 s；超过 1 s 的空档里前速度几乎全是 0（真的停住了）。

    旧实现对静默**无上限**外推。丢掉"停下"那个 0 包（UDP 丢包、Avatar 切换、追踪丢失、
    断网）时，最后一个非零速度会被永远积分下去：0.4 m/s 静默 1 小时 = 虚增 1.4 km 路程，
    位姿沿最后运动方向一路"飘"，关键帧与回环被这条假路程带着连发。这就是现场看到的
    "人没动、OSC 路程一直在涨"。

    所以给外推封顶：``zoh_max_s`` 内按满速外推（协议语义），之后在 ``zoh_fade_s`` 内线性
    淡出到 0，再往后完全停止积分。**被丢掉的那段路程照实计数**（``holdout_m`` /
    ``holdout_s``）并进 status()，既不静默改数，也不假装"本来就该是 0"。真正的匀速长走
    每 ~0.09 s 就有新报文（20260929 录制实测 ~11.7 Hz），碰不到这个上限。
    """

    def __init__(self, world_scale: float, osc_lag_s: float = 0.12, *,
                 zoh_max_s: float = 2.5, zoh_fade_s: float = 1.0, speed_scale: float = 1.0,
                 enable_vertical: bool = False,
                 heading_at: Callable[[float], float | None] | None = None) -> None:
        self.enable_vertical = bool(enable_vertical)
        self._grounded = True
        self.s = float(world_scale)
        self.k = float(speed_scale)     # OSC 速度 → 实际速度 的系数（见 OnlineNavConfig.osc_speed_scale）
        self.lag = float(osc_lag_s)
        # 朝向取样器：传入则每个积分子段按**该段中点**的朝向旋转（见 _basis_at）。None = 旧行为。
        self._heading_at = heading_at
        self.heading_segments = 0       # 用历史朝向积分的段数（自检：接线掉了会一直是 0）
        self.heading_fallbacks = 0      # 退回当前朝向的段数（启动头几帧、位姿长空档）
        self.zoh_max = max(0.0, float(zoh_max_s))
        self.zoh_fade = max(0.0, float(zoh_fade_s))
        self.xy = np.zeros(2)
        self.dist_m = 0.0            # OSC 路程，世界米
        # 竖向：VelocityY 的 ZOH 积分（世界米，正 = 上）。**默认恒 0**：
        #   ``enable_vertical`` 打开才积分。为什么默认关：
        #   ① ``VelocityY`` 是变化驱动，静止不发包 ⇒ 需要单独的 ZOH 逻辑（与水平不同）；
        #   ② ``Grounded=True`` 时脚下就是地面，z 必须回 0，否则台阶误差会永久累积；
        #   ③ 开启后 ``T_dr[2,3]`` 不再恒 0，会改变位姿图与导出的行为（见 nav_loop enable_z）。
        #   2026-10-28 实测（`20261026_184318`）：11 次台阶事件、每次落差 5–7 cm、
        #   净位移 −0.682 m —— 这些在 ``T[2,3]`` 里**全部是 0**。
        self.z_m = 0.0               # 竖向位移（世界米）
        self.vy = 0.0                # 最后一个 VelocityY 样本（世界米/秒）
        self.vy_at: float | None = None
        self._grounded = True        # 来自 OSC Grounded；True 时 z 回 0
        self.holdout_s = 0.0         # 因静默超上限而**没有**积分的时长（秒）
        self.holdout_m = 0.0         # 同上，按最后速度折算的**没算进去**的路程（世界米）
        self._v = (0.0, 0.0)         # (vx 右, vz 前)，世界米/秒
        self._v_at: float | None = None   # 最后一个速度样本的 OSC 时刻
        # 本会话里"被新报文证明当时确实在动"的静默段最长多长（两端速度都非零的空档）。
        # 它是 zoh_max_s 该取多少的**现场读数**：实测恒速走的中位间隔 16 ms、最长 0.16 s，
        # 若这个数逼近 osc_zoh_max_s，说明该 Avatar 的回传比录制时更慢，该调大上限。
        self.max_legit_gap_s = 0.0
        self._t: float | None = None
        self._last_ts = -math.inf
        self.samples = 0

    @property
    def last_sample_at(self) -> float | None:
        """最后一个被接受的 OSC 速度样本时刻（None = 一个都没有）。"""
        return self._v_at

    def update(self, t_now: float, r_ob: np.ndarray, osc: Sequence[dict[str, Any]],
               heading_at: Callable[[float], float | None] | None = None) -> np.ndarray:
        self._heading_at = heading_at if heading_at is not None else self._heading_at
        fwd = np.array([r_ob[0, 0], r_ob[1, 0]], float)
        n = float(np.hypot(*fwd))
        fwd = fwd / n if n > 1e-6 else np.array([1.0, 0.0])
        right = np.array([fwd[1], -fwd[0]])
        target = float(t_now)
        if self._t is None:
            self._t = target
        for item in osc:
            ts = float(item.get("timestamp", -math.inf))
            if ts <= self._last_ts:
                continue
            # 竖向：VelocityY 的 ZOH 积分。**与水平共用同一条循环**，因为它们来自
            # 同一批 OSC 报文 —— 分开扫会多一遍遍历，还会让两者的时刻基准不一致。
            if self.enable_vertical:
                vy = item.get("velocity_y")
                if vy is not None and math.isfinite(float(vy)):
                    # ZOH：先用**旧速度**积分到新样本时刻，再切到新速度。
                    # 与水平 `_advance` 的顺序一致 —— 写反了就把整个下落积分成 0。
                    self._advance_z(max(min(ts, target), self._t))
                    self.vy = float(vy) * self.k
                    self.vy_at = ts
            vx, vz = item.get("velocity_x"), item.get("velocity_z")
            if vx is None or vz is None or not (math.isfinite(vx) and math.isfinite(vz)):
                continue
            # 这段静默是被"新报文速度仍非零"证明当时确实在动的 → 一次合法的 ZOH 外推，
            # 记下来做封顶阈值的现场对照（不能说它一定全对：中途滞空也会这样）。
            if self._v_at is not None and math.hypot(vx, vz) > 0.05:
                self.max_legit_gap_s = max(self.max_legit_gap_s, ts - self._v_at)
            self._advance(min(max(ts, self._t), target), fwd, right)
            self._v = (float(vx) * self.k, float(vz) * self.k)
            self._v_at = ts
            self._last_ts = ts
            self.samples += 1
        self._advance(target, fwd, right)
        if self.enable_vertical:
            self._advance_z(target)
        T = np.eye(4)
        T[:3, :3] = r_ob
        vx, vz = self._v
        # OR-13：ZOH 冻结/淡出期间按当前权重衰减前馈项（保留 self._v 供 _pose_trust 冻结判定），
        # 避免静默超上限后原地转头把残余 v * lag 旋成假圆弧。
        w = self._hold_weight(target)
        T[:2, 3] = self.xy + (vz * fwd + vx * right) * (self.lag * w) / self.s
        if self.enable_vertical:
            # 🔴 2026-10-28：把竖向位移写进 T[2,3]。之前**恒 0** —— 位姿完全不含
            # 竖直信息（759 帧 std=0.000），导致位姿图的 z 维没有里程边、
            # 导出的点云没有竖向基准。见 ``Docs/Z维进图…`` 与 ``enable_z``。
            #
            # Grounded=True 时脚下就是地面：z 回 0（台阶误差不能永久累积）。
            # Grounded=False 时继续积分（跳跃/下落期间 z 仍要动）。
            if self._grounded:
                self.z_m = 0.0
            T[2, 3] = self.z_m / self.s    # 世界米 → 追踪米
        return T

    def _advance_z(self, t_to: float) -> None:
        """把 [vy_at, t_to] 的竖向位移按当前 ``self.vy`` ZOH 积分进去（世界米）。

        与水平不同的地方：**没有 holdout/fade** —— 竖直运动只发生在跳/落/台阶，
        持续时间短（实测最长 0.2 s），不会出现「静默 1 小时」这种水平才有的灾难。
        Grounded=True 时由调用方走 z=0 路径，这里跳过积分。
        """
        if self.vy_at is None:
            self.vy_at = t_to
            return
        dt = float(t_to) - float(self.vy_at)
        if dt <= 0:
            return
        self.z_m += self.vy * dt
        self.vy_at = t_to

    def _hold_dt(self, a: float, b: float) -> float:
        """[a,b] 里"有报文支撑"的等效时长：静默 ≤ ``zoh_max_s`` 全给，之后线性淡出到 0。

        权重 w(τ)（τ = 距最后一个样本的时长）：≤M 取 1，M→M+F 之间 1→0 线性，之后取 0。
        返回 ∫w dτ 的闭式解，不是采样近似。
        """
        m, f = self.zoh_max, self.zoh_fade
        if self._v_at is None or m <= 0.0 or f <= 0.0:
            return b - a

        def _area(u: float) -> float:
            if u <= m:
                return u
            if u >= m + f:
                return m + 0.5 * f
            return m + ((m + f) * (u - m) - 0.5 * (u * u - m * m)) / f

        return min(max(_area(b - self._v_at) - _area(a - self._v_at), 0.0), b - a)

    def _hold_weight(self, t: float) -> float:
        """时刻 ``t`` 处相对最后速度样本的 ZOH 衰减权重 w(τ) ∈ [0, 1]，与 ``_hold_dt`` 同口径。"""
        m, f = self.zoh_max, self.zoh_fade
        if self._v_at is None or m <= 0.0 or f <= 0.0:
            return 1.0
        u = float(t) - self._v_at
        if u <= m:
            return 1.0
        if u >= m + f:
            return 0.0
        return (m + f - u) / f

    def _basis_at(self, a: float, b: float, fwd: np.ndarray, right: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
        """积分区间 [a,b] 该用哪组基向量。

        VelocityX/Z 是**角色局部系**（实测：atan2(vx,vz) 的直方图尖峰钉在 0°/±90°/180°，
        与 HMD 航向的圆相关 ≤0.19 ⇒ 不是世界系）。局部系向量要落到地图里，必须乘
        **它被测量那一刻**的朝向，而不是处理它那一刻的朝向。旧实现整批样本共用 update()
        入口那一帧的朝向 —— 系统性地"偏超前"：转身时把早先那段位移多转了一点，
        解析量级 ½·v·ω·ΔT·δ（跑步 + 转身约 8 cm / 0.5 s）。取区间中点是一阶精度，
        与离线原型（.tmp/dr_lag_sweep3.py 的 exact 列）同口径。

        没有取样器（旧行为）或它返回 None（启动头几帧、位姿长空档）时退回传入的当前基，
        两种计数分开记，接线掉了表现为 heading_segments 一直是 0。
        """
        if self._heading_at is None:
            return fwd, right
        psi = self._heading_at(0.5 * (a + b))
        if psi is None:
            self.heading_fallbacks += 1
            return fwd, right
        c, s = math.cos(psi), math.sin(psi)
        # 与 update() 同约定：fwd = 基向量 [:,0] = (cos, sin)，right = [:,1] = (sin, -cos)。
        self.heading_segments += 1
        return np.array([c, s]), np.array([s, -c])

    def _advance(self, t: float, fwd: np.ndarray, right: np.ndarray) -> None:
        dt = t - float(self._t)
        if dt <= 0.0:
            return
        vx, vz = self._v
        speed = math.hypot(vx, vz)
        kept = dt if (speed <= 0.0 or self._v_at is None) else self._hold_dt(float(self._t), t)
        # 只在**真正积分的那一段**上取朝向：被封顶丢掉的尾部不该进中点。
        seg_fwd, seg_right = self._basis_at(float(self._t), float(self._t) + kept, fwd, right)
        self.xy = self.xy + (vz * seg_fwd + vx * seg_right) * kept / self.s
        self.dist_m += speed * kept
        dropped = dt - kept
        if dropped > 0.0:
            # 静默太久，后面这段"位移"没有任何证据支撑：只记账，不积分。
            self.holdout_s += dropped
            self.holdout_m += speed * dropped
        self._t = t


#: 打开 SteamVR 时的自检/报错话术。为什么需要：``openvr.init()`` 本身只检查 ``VR_InitInternal2``
#: 的错误码，失败时**抛异常没问题**；但"错误码是 OK、拿到的 IVRSystem 却是空指针"这条路径
#: 不会报错，直到第一次调用（``getEyeToHeadTransform``）才在原生层**读空指针崩掉**
#: （2026-10-06 实况：``sensors_open: OSError: exception: access violation reading 0x0000000000000000``）。
#: 所以先用两个**不需要初始化**的自检函数（官方注释写明它们就是为了"判断有没有可能初始化"）
#: 把"SteamVR 没开 / 头显没接"挡在 init 之前，再把任何原生崩翻译成人能照着做的话。
_STEAMVR_TIPS = ("先启动 SteamVR 并等头显就绪，再点「启动」；"
                 "若刚重启过 SteamVR，请把后端也重启一次——本进程持有的本地 VR 上下文可能已失效。")


def _steamvr_preflight(openvr: Any) -> str | None:
    """返回拒绝原因（None = 可以试 init）。只调**不需要 VR_Init 的安全函数**。"""
    try:
        installed = bool(openvr.isRuntimeInstalled())
    except Exception:                                     # noqa: BLE001 - 探测不了就别拦
        installed = True
    if not installed:
        return f"OpenVR runtime 未安装（isRuntimeInstalled=False）。{_STEAMVR_TIPS}"
    try:
        hmd = bool(openvr.isHmdPresent())
    except Exception:                                     # noqa: BLE001
        return None
    if not hmd:
        return (f"SteamVR 没在运行或头显未就绪（isHmdPresent=False，这个检查不需要初始化 VR）。"
                f"{_STEAMVR_TIPS}")
    return None


def _steamvr_failed(exc: BaseException | None) -> str:
    """原生层失败 → 人话（**保留原始文本**：它是现场证据，不许吞）。"""
    raw = "" if exc is None else f"{type(exc).__name__}: {exc}"
    if isinstance(exc, OSError):
        return (f"打开 SteamVR 时原生层崩了（{raw}）。这通常是 SteamVR 没运行/正在退出"
                f"（拿到了空指针）。{_STEAMVR_TIPS}")
    return f"打开 SteamVR 失败（{raw or '未知原因'}）。{_STEAMVR_TIPS}"


# FrameTiming(0) 位姿护栏阈值：
# - (m_nFrameIndex, m_flSystemTimeInSeconds) 超过 _FT_STALE_S 未推进视为停滞，回退 hmd_rotation()；
# - 与本拍 hmd_rotation() 相对旋转角超过 _FT_MAX_ANGLE_DEG 视为异常帧，回退 hmd_rotation()。
_FT_STALE_S = 0.4
_FT_MAX_ANGLE_DEG = 45.0
# FrameTiming(0) 锁帧生效时（rot_src == "frame_timing"），画面与旋转滞后已从 ~64 ms 降至 ~0.8 ms，
# 将 fast_turn 屏蔽特征/回环的角速度阈值放宽到 _FT_FAST_TURN_DPS（KeyframePolicy.decide 仍按 kf_defer_dps 推迟）；
# 回退 hmd_rotation() 时维持 cfg.kf_defer_dps（默认 45°/s）。
_FT_FAST_TURN_DPS = 180.0
# 关键帧左右目一致性门控（4 竖条 top-2 归一化互相关，仅拦截关键帧入图，不阻断近距避障与 _stereo_at）。
_LR_CONSIST_MIN_NCC = 0.55

# ST-4 / OR-9：停机预算（需严格小于 service.py 的 _STOP_NAVMESH_SHUTDOWN_BUDGET_S = 3.0）。
_SHUTDOWN_BUDGET_S = 2.5
_SHUTDOWN_PREWARM_MAX_S = 2.0

# OR-9：按规范化 world_dir 串行化会话末跨会话对齐，避免连续 stop/start 并发竞争同一目录临时文件。
_ALIGN_LOCKS_GUARD = threading.Lock()
_ALIGN_WORLD_LOCKS: dict[str, threading.Lock] = {}


def _align_world_lock(world_dir: Path | str) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(str(world_dir)))
    with _ALIGN_LOCKS_GUARD:
        lock = _ALIGN_WORLD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _ALIGN_WORLD_LOCKS[key] = lock
        return lock


# ST-5：双目镜像失效检测与有界自愈阈值。
_STEREO_NONE_REBUILD_THRESHOLD = 15
_STEREO_MAX_REBUILDS = 5
_STEREO_MAX_DEVICE_REBUILDS = 2


class _FallbackD3D11DeviceRemovedError(RuntimeError):
    """``openvr_mirror`` 未导出 ``D3D11DeviceRemovedError``（或测试桩缺失）时的占位异常。"""

    def __init__(self, message: str = "D3D11 device removed", *, hr: int = 0, reason: int | None = None) -> None:
        super().__init__(message)
        self.hr = int(hr)
        self.reason = None if reason is None else int(reason)


class _FallbackMirrorDescChangedError(RuntimeError):
    """``openvr_mirror`` 未导出 ``MirrorDescChangedError``（或测试桩缺失）时的占位异常。"""


def _has_d3d_ptr(ptr: Any) -> bool:
    """判断 D3D11 指针/句柄是否非空（拒绝 None / 0 / c_void_p(0)，保留测试用真值替身对象）。"""
    if ptr is None:
        return False
    if isinstance(ptr, ctypes.c_void_p):
        return bool(ptr.value)
    if isinstance(ptr, int):
        return ptr != 0
    return bool(getattr(ptr, "value", ptr))


def _mirror_error_types() -> tuple[type[BaseException], type[BaseException]]:
    """惰性获取 ``openvr_mirror`` 的设备丢失与描述变化异常类（缺失时退回占位类）。"""
    try:
        from . import openvr_mirror as _om
    except Exception:  # noqa: BLE001
        return _FallbackD3D11DeviceRemovedError, _FallbackMirrorDescChangedError
    dev_removed = getattr(_om, "D3D11DeviceRemovedError", None)
    desc_changed = getattr(_om, "MirrorDescChangedError", None)
    if not (isinstance(dev_removed, type) and issubclass(dev_removed, BaseException)):
        dev_removed = _FallbackD3D11DeviceRemovedError
    if not (isinstance(desc_changed, type) and issubclass(desc_changed, BaseException)):
        desc_changed = _FallbackMirrorDescChangedError
    return dev_removed, desc_changed


def _same_dir(a: Any, b: Any) -> bool:
    """比较两个对象是否指向同一非空规范化目录（OR-14：区分 rec.dir 与 mem.dir）。"""
    if a is None or b is None:
        return False
    da = getattr(a, "dir", None)
    db = getattr(b, "dir", None)
    if da is None or db is None:
        return False
    sa = str(da).strip()
    sb = str(db).strip()
    if not sa or not sb:
        return False
    try:
        return os.path.normcase(os.path.abspath(sa)) == os.path.normcase(os.path.abspath(sb))
    except (OSError, ValueError, TypeError):
        return False


def _validate_stereo_eye_pair(left: Any, right: Any, *, mirror_mod: Any = None) -> None:
    """ST-8：校验左右镜像眼纹理指针互异且 staging 尺寸一致（跳过未暴露两属性的测试桩）。"""
    if (getattr(left, "texture_ptr", None) is None
            or getattr(right, "texture_ptr", None) is None
            or getattr(left, "_stage_size", None) is None
            or getattr(right, "_stage_size", None) is None):
        return
    mod = mirror_mod
    if mod is None:
        try:
            from . import openvr_mirror as mod
        except Exception:  # noqa: BLE001
            mod = None
    fn = None if mod is None else getattr(mod, "validate_stereo_eyes", None)
    if callable(fn):
        fn(left, right)
        return
    l_ptr, r_ptr = int(left.texture_ptr), int(right.texture_ptr)
    if l_ptr == r_ptr:
        raise RuntimeError(f"left/right MirrorEye share the same texture_ptr ({l_ptr:#x})")
    l_sz, r_sz = tuple(left._stage_size), tuple(right._stage_size)
    if l_sz != r_sz:
        raise RuntimeError(f"left/right MirrorEye _stage_size mismatch ({l_sz!r} != {r_sz!r})")


def _finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def stereo_lr_consistent(
    left: Any,
    right: Any,
    *,
    min_ncc: float = _LR_CONSIST_MIN_NCC,
) -> tuple[bool, float]:
    """快速检测左右灰度目是否属于同一物理帧（返回 ``(ok, top2_ncc)``）。

    在 ``160×90`` 缩略图上取 4 条竖向条带，沿极线物理视差范围 ``d ∈ [-2, +20]``（步长 2，
    对应 ``1080×606`` 约 ``[-13.5, +135]`` px）计算归一化互相关，取第 2 高分 ``top2_ncc``。
    - 既能拦截镜像撕裂/残留眼（如首帧偏角 ~40°）与整眼完全遮挡（``top2_ncc ≈ 0``），
    - 也能放过单眼 30%–50% 局部遮挡（至少 2 条未遮挡竖条仍高相关）。
    - 小于 ``120×64`` 的单测桩或双眼同时纯平/全黑帧默认放行，避免误杀。
    """
    if left is None or right is None:
        return False, 0.0
    l_arr = np.asarray(left)
    r_arr = np.asarray(right)
    if l_arr.ndim != 2 or r_arr.ndim != 2 or l_arr.shape != r_arr.shape:
        return False, 0.0
    if l_arr.dtype.kind == "f" and not np.all(np.isfinite(l_arr)):
        return False, 0.0
    if r_arr.dtype.kind == "f" and not np.all(np.isfinite(r_arr)):
        return False, 0.0
    h, w = int(l_arr.shape[0]), int(l_arr.shape[1])
    if h < 64 or w < 120:
        return True, 1.0
    s_l = cv2.resize(l_arr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
    s_r = cv2.resize(r_arr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
    if not (np.all(np.isfinite(s_l)) and np.all(np.isfinite(s_r))):
        return False, 0.0
    if float(s_l.std()) < 6.0 and float(s_r.std()) < 6.0:
        return True, 1.0
    scores: list[float] = []
    for qi in range(4):
        x0 = 22 + qi * 30
        x1 = x0 + 28
        q_l = s_l[10:80, x0:x1]
        z_l = q_l - float(q_l.mean())
        n_l = float(np.linalg.norm(z_l))
        if n_l < 1e-3:
            scores.append(0.0)
            continue
        best = -1.0
        for d in range(-2, 21, 2):
            q_r = s_r[10:80, x0 - d : x1 - d]
            z_r = q_r - float(q_r.mean())
            n_r = float(np.linalg.norm(z_r))
            v = 0.0 if n_r < 1e-3 else float(np.sum(z_l * z_r)) / (n_l * n_r)
            if v > best:
                best = v
        scores.append(max(-1.0, min(1.0, best)))
    scores.sort(reverse=True)
    top2 = float(scores[1])
    return (top2 >= float(min_ncc)), top2


def stereo_frame_fingerprint(left: Any, right: Any) -> tuple[tuple[int, int], int, int] | None:
    """轻量双目灰度帧指纹 ``(shape, crc_left, crc_right)``；单测小图或纯平帧返回 ``None``（不做冻帧去重）。

    用于拦截 SteamVR 异步重投影期间镜像纹理连续返回字节完全一致的冻帧（如 20261219_022103
    中 ``kf 492==493==494`` 在 ``ft_ts`` 仍递增时被贴到相距 1.36 m 的三个位姿上）。
    """
    if left is None or right is None:
        return None
    l_arr = np.asarray(left)
    r_arr = np.asarray(right)
    if l_arr.ndim != 2 or r_arr.ndim != 2 or l_arr.shape != r_arr.shape:
        return None
    h, w = int(l_arr.shape[0]), int(l_arr.shape[1])
    if h < 64 or w < 120:
        return None
    sl = np.ascontiguousarray(l_arr[::2, ::2])
    sr = np.ascontiguousarray(r_arr[::2, ::2])
    if float(sl.std()) < 6.0 and float(sr.std()) < 6.0:
        return None
    return ((h, w), zlib.crc32(sl) & 0xFFFFFFFF, zlib.crc32(sr) & 0xFFFFFFFF)


def _gray_pair(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SGBM、关键帧校验和特征提取需要灰度，LAS2 普通帧直接保留 RGB。"""
    if left.ndim == 2:
        return left, right
    return cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)


class OpenVRSensors:
    """同一个 OpenVR Background 会话里取 HMD 姿态和镜像双目。

    D3D11 立即上下文不是线程安全的，所以本类的方法只能在感知线程里调用。
    ``openvr`` 惰性导入：没装 / SteamVR 没开时 ``open()`` 抛出，不影响 backend 其他部分。
    """

    def __init__(self, target_width: int = 720, *, clock: Callable[[], float] | None = None) -> None:
        self.target_width = int(target_width)
        self._clock: Callable[[], float] = time.perf_counter if clock is None else clock
        self._vr: Any = None
        self._system: Any = None
        self._compositor: Any = None
        self._overlay: Any = None
        self._inited = False          # init 成功过才允许 shutdown（见 close）
        self._device = self._context = None
        self._eyes: list[Any] = []
        self.last_stereo_rotation: np.ndarray | None = None
        self.last_stereo_img_age_s: float | None = None
        self.last_stereo_ft_ts: float | None = None
        self._ft_last_key: tuple[int, float] | None = None
        self._ft_last_advance_at: float | None = None
        self._ft_clock_offset: float | None = None
        self._ft_last_age_s: float | None = None
        self._ft_last_ts: float | None = None
        self._poses: Any = None
        self._dev_props: dict[int, dict[str, Any]] = {}
        self.fx = self.cx = self.cy = 0.0
        self.baseline_m = 0.0
        self.size = (0, 0)
        self.rebuilds = 0

    def _reset_ft_state(self) -> None:
        self.last_stereo_rotation = None
        self.last_stereo_img_age_s = None
        self.last_stereo_ft_ts = None
        self._ft_last_key = None
        self._ft_last_advance_at = None
        self._ft_clock_offset = None
        self._ft_last_age_s = None
        self._ft_last_ts = None

    def open(self) -> dict[str, Any]:
        self._reset_ft_state()
        self.rebuilds = 0
        import openvr

        from .openvr_mirror import MirrorEye, create_device, projection_intrinsics

        reason = _steamvr_preflight(openvr)
        if reason:
            raise RuntimeError(reason)
        self._vr = openvr
        try:
            self._system = openvr.init(openvr.VRApplication_Background)
        except Exception as exc:                          # noqa: BLE001 - openvr 的错误码异常
            raise RuntimeError(_steamvr_failed(exc)) from exc
        if self._system is None:                          # 空指针：下面第一句调用就会崩
            raise RuntimeError("openvr.init() 返回了空对象（SteamVR 没就绪/正在启停）；"
                               f"继续调用会在原生层读空指针。{_STEAMVR_TIPS}")
        self._inited = True
        try:
            eye_x = [self._system.getEyeToHeadTransform(e)[0][3] for e in (openvr.Eye_Left, openvr.Eye_Right)]
            baseline_m = float(eye_x[1] - eye_x[0])
            if not math.isfinite(baseline_m) or baseline_m <= 0.0:
                raise RuntimeError(f"invalid stereo baseline_m: {baseline_m!r} (eye_x={eye_x!r})")
            self.baseline_m = baseline_m
            self._device, self._context = create_device()
            compositor = openvr.VRCompositor()
            self._compositor = compositor
            get_ov = getattr(openvr, "VROverlay", None)
            if callable(get_ov):
                try:
                    self._overlay = get_ov()
                except Exception:  # noqa: BLE001 - 仅用于检测 Dashboard，失败不阻断 open()
                    self._overlay = None
            for eye in (openvr.Eye_Left, openvr.Eye_Right):
                self._eyes.append(MirrorEye(compositor, self._device, self._context, eye,
                                            gpu_downscale=(self.target_width, 1)))
            _validate_stereo_eye_pair(self._eyes[0], self._eyes[1])
            src = (self._eyes[0].desc["Width"], self._eyes[0].desc["Height"])
            self.size = self._eyes[0].gpu_size or src
            self.fx, _fy, self.cx, self.cy = projection_intrinsics(self._system, openvr.Eye_Left, self.size, src)
            # 全部 64 个槽位：录制要手柄/追踪器位姿（自身身体进点云的离线标注）。
            # 原来只开 1 个槽 ⇒ 只拿得到 HMD。多出的只是一次原生 memcpy，每拍照样只读 HMD。
            self._poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
            # 丢弃最多 2 帧预热双目：SteamVR 镜像纹理刚建好时右眼偶发残留旧帧（实测首帧撕裂偏角 ~40°）。
            # 仅在双目句柄具备 map_rgb + (snapshot|copy) 时执行，避免干扰极简测试桩。
            if len(self._eyes) >= 2 and all(
                callable(getattr(e, "map_rgb", None))
                and (callable(getattr(e, "snapshot", None)) or callable(getattr(e, "copy", None)))
                for e in self._eyes[:2]
            ):
                for _wi in range(2):
                    try:
                        _warm = self.read_stereo_rgb()
                    except Exception:  # noqa: BLE001 - 预热失败不阻断 open()
                        break
                    if _warm is None:
                        break
                    if _wi == 0:
                        time.sleep(0.015)
                self._reset_ft_state()
        except OSError as exc:                            # 原生崩（空指针/dll 失效）走这里
            self.close()
            raise RuntimeError(_steamvr_failed(exc)) from exc
        except Exception:
            self.close()
            raise
        return {"size": list(self.size), "fx": round(self.fx, 2), "cx": round(self.cx, 2),
                "cy": round(self.cy, 2), "baseline_m": round(self.baseline_m, 4)}

    def hmd_rotation(self) -> np.ndarray | None:
        vr = self._vr
        self._system.getDeviceToAbsoluteTrackingPose(vr.TrackingUniverseStanding, 0.0, self._poses)
        pose = self._poses[vr.k_unTrackedDeviceIndex_Hmd]
        if not pose.bPoseIsValid:
            return None
        m = pose.mDeviceToAbsoluteTracking
        # 2026-10-30: also keep the TRANSLATION (last column of the 3x4 matrix).
        #
        # Why: this is the only channel that gives an absolute POSITION reading.
        # Every other displacement comes from integrating OSC VelocityX/Z, which
        # accumulates error (1.14 m left after 890 m, measured on 7 3D-verified
        # same-place pairs). Four algorithm routes all failed - see
        # Docs/长会话漂移-四条路线全否与判据修正（2026-10-30）.md.
        #
        # A virtual SteamVR driver (AnyaDance) may be able to command HMD position
        # directly, which would make displacement a measurement instead of an
        # estimate. But first we must check whether VRChat stick locomotion moves
        # the HMD in the tracking universe at all (it moves the avatar, not the
        # play area), so this line only RECORDS; it changes no behaviour.
        rot = np.array([[m[i][j] for j in range(3)] for i in range(3)], float)
        if not np.all(np.isfinite(rot)):
            return None
        self.last_hmd_position = np.array([m[0][3], m[1][3], m[2][3]], float)
        return rot

    def _capture_frame_timing_rotation(self) -> np.ndarray | None:
        """读取合成器最近一帧的 HMD 旋转（OpenVR 站立系 3×3）。

        注意：``pyopenvr`` 的封装 ``comp.getFrameTiming(0)`` 不会初始化
        ``Compositor_FrameTiming.m_nSize``（默认 0，应为 ``sizeof(ft)``），
        OpenVR 原生层会直接拒掉并返回 False；必须显式填入 ``m_nSize`` 后直调
        ``function_table.getFrameTiming``。不可用或无效时返回 ``None``，
        由上层回退到 ``hmd_rotation()``（predict=0.0）。
        """
        self._ft_last_age_s = None
        self._ft_last_ts = None
        comp = self._compositor
        vr = self._vr
        if comp is None or vr is None:
            return None
        try:
            if comp.getTrackingSpace() != vr.TrackingUniverseStanding:
                return None
            ft = vr.Compositor_FrameTiming()
            ft.m_nSize = ctypes.sizeof(ft)
            ok = comp.function_table.getFrameTiming(ctypes.byref(ft), 0)
            pose = ft.m_HmdPose
            if (not ok or not pose.bDeviceIsConnected or not pose.bPoseIsValid
                    or pose.eTrackingResult != vr.TrackingResult_Running_OK):
                return None
            m = pose.mDeviceToAbsoluteTracking
            rot = np.array([[float(m[i][j]) for j in range(3)] for i in range(3)], float)
            if not np.all(np.isfinite(rot)):
                return None
            if not (abs(float(np.linalg.det(rot)) - 1.0) < 1e-2):
                return None
            if not (float(np.max(np.abs(rot.T @ rot - np.eye(3)))) < 1e-2):
                return None
            ft_idx = int(ft.m_nFrameIndex)
            ft_ts = float(ft.m_flSystemTimeInSeconds)
            if not math.isfinite(ft_ts):
                return None
            now = float(self._clock())
            if self._ft_last_key is None:
                self._ft_last_key = (ft_idx, ft_ts)
                self._ft_last_advance_at = now
            else:
                prev_idx, prev_ts = self._ft_last_key
                if ft_idx < prev_idx or ft_ts < prev_ts:
                    return None
                if ft_idx > prev_idx or ft_ts > prev_ts:
                    self._ft_last_key = (ft_idx, ft_ts)
                    self._ft_last_advance_at = now
                elif self._ft_last_advance_at is None or (now - self._ft_last_advance_at) > _FT_STALE_S:
                    return None
            # SteamVR m_flSystemTimeInSeconds 与 perf_counter() 存在跨天纪元差（实测 ~694,941 s），
            # 用运行最小值 raw_off = now - ft_ts 消掉固定纪元偏移，得到相对最小传输延迟的动态帧龄。
            raw_off = now - ft_ts
            if math.isfinite(raw_off):
                if self._ft_clock_offset is None or raw_off < self._ft_clock_offset:
                    self._ft_clock_offset = raw_off
                self._ft_last_age_s = max(0.0, raw_off - self._ft_clock_offset)
                self._ft_last_ts = ft_ts
            return rot
        except Exception:                                 # noqa: BLE001 - 回退到 predict=0.0
            self._ft_last_age_s = None
            self._ft_last_ts = None
            return None

    def read_stereo_rgb(self) -> tuple[np.ndarray, np.ndarray] | None:
        """两眼同帧 RGB（记忆缩略图要彩色）；``read_stereo`` 是它的灰度版。"""
        self.last_stereo_rotation = None
        self.last_stereo_img_age_s = None
        self.last_stereo_ft_ts = None
        if len(self._eyes) < 2:
            return None
        left_eye, right_eye = self._eyes[0], self._eyes[1]
        for idx, eye in enumerate((left_eye, right_eye)):
            check = getattr(eye, "desc_changed", None)
            if callable(check) and check():
                _dev_removed_cls, desc_changed_cls = _mirror_error_types()
                raise desc_changed_cls(f"mirror texture descriptor changed (eye={idx})")
        # 与 openvr_mirror.read_stereo 相同：两眼先连续 snapshot 再 downsample（无拆分接口的旧桩退回
        # copy），flush 冲刷后再统一 Map；避免左眼 GenerateMips 插在右眼抓拍前拉大跨眼时差（ST-9）。
        # 在 right + flush 后立刻采样合成器最近一帧的 m_HmdPose（不把 Map 阻塞算进来），
        # 以匹配镜像纹理的实际渲染时刻（实测空闲滞后 ~18 ms、LAS2 负载 ~64 ms，
        # FrameTiming(0).m_HmdPose 与画面锁帧到 ~0.1–0.5°）。
        try:
            l_snap = getattr(left_eye, "snapshot", None)
            r_snap = getattr(right_eye, "snapshot", None)
            l_down = getattr(left_eye, "downsample", None)
            r_down = getattr(right_eye, "downsample", None)
            if callable(l_snap) and callable(r_snap) and callable(l_down) and callable(r_down):
                l_snap()
                r_snap()
                l_down()
                r_down()
            else:
                left_eye.copy()
                right_eye.copy()
            flush = getattr(right_eye, "flush", None)
            if callable(flush):
                flush()
            self._ft_last_age_s = None
            self._ft_last_ts = None
            rot = self._capture_frame_timing_rotation()
            img_age_s, ft_ts = self._ft_last_age_s, self._ft_last_ts
            left, right = left_eye.map_rgb(), right_eye.map_rgb()
        except Exception as exc:  # noqa: BLE001
            dev_removed_cls, desc_changed_cls = _mirror_error_types()
            if isinstance(exc, (dev_removed_cls, desc_changed_cls)):
                self.last_stereo_rotation = None
                self.last_stereo_img_age_s = None
                self.last_stereo_ft_ts = None
                raise
            raise
        if left is None or right is None:
            return None
        self.last_stereo_rotation = rot
        self.last_stereo_img_age_s = img_age_s if rot is not None else None
        self.last_stereo_ft_ts = ft_ts if rot is not None else None
        return left, right

    def _close_eyes(self) -> None:
        for eye in self._eyes:
            try:
                eye.close()
            except Exception:  # noqa: BLE001 - 关闭路径尽力而为
                pass
        self._eyes = []

    def _release_device(self) -> None:
        from .d3d11 import _release

        if self._context is not None:
            _release(self._context)
        if self._device is not None:
            _release(self._device)
        self._device = self._context = None

    def rebuild_eyes(self, *, recreate_device: bool = False) -> bool:
        """重建双目 ``MirrorEye``（可选重建 D3D11 设备/上下文），并重读内参与基线。

        失败或新基线非有限 / ``<= 0`` 时关闭已建眼句柄并返回 ``False``，不覆写旧内参/基线。
        """
        vr = self._vr
        system = self._system
        if vr is None or system is None:
            return False
        self._reset_ft_state()
        self._close_eyes()
        try:
            from . import openvr_mirror as _om
            MirrorEye = _om.MirrorEye
            projection_intrinsics = _om.projection_intrinsics
        except Exception:  # noqa: BLE001
            return False
        if recreate_device:
            self._release_device()
            try:
                self._device, self._context = _om.create_device()
            except Exception:  # noqa: BLE001
                self._device = self._context = None
                return False
        if not (_has_d3d_ptr(self._device) and _has_d3d_ptr(self._context)):
            # 绝不把 NULL ID3D11Device*/ID3D11DeviceContext* 传入 OpenVR getMirrorTextureD3D11；
            # 若 create_device 返回半空句柄，释放另一半避免泄漏。
            if recreate_device:
                self._release_device()
            return False
        try:
            eye_x = [system.getEyeToHeadTransform(e)[0][3] for e in (vr.Eye_Left, vr.Eye_Right)]
            baseline_m = float(eye_x[1] - eye_x[0])
            if not math.isfinite(baseline_m) or baseline_m <= 0.0:
                return False
            get_comp = getattr(vr, "VRCompositor", None)
            compositor = get_comp() if callable(get_comp) else self._compositor
            if compositor is None:
                return False
            new_eyes: list[Any] = []
            try:
                for eye in (vr.Eye_Left, vr.Eye_Right):
                    new_eyes.append(MirrorEye(compositor, self._device, self._context, eye,
                                              gpu_downscale=(self.target_width, 1)))
                _validate_stereo_eye_pair(new_eyes[0], new_eyes[1], mirror_mod=_om)
                src = (new_eyes[0].desc["Width"], new_eyes[0].desc["Height"])
                size = new_eyes[0].gpu_size or src
                fx, _fy, cx, cy = projection_intrinsics(system, vr.Eye_Left, size, src)
            except Exception:  # noqa: BLE001
                for e in new_eyes:
                    try:
                        e.close()
                    except Exception:  # noqa: BLE001
                        pass
                return False
            if not (math.isfinite(fx) and fx > 0.0 and math.isfinite(cx) and math.isfinite(cy)):
                for e in new_eyes:
                    try:
                        e.close()
                    except Exception:  # noqa: BLE001
                        pass
                return False
            self._compositor = compositor
            self._eyes = new_eyes
            self.baseline_m = baseline_m
            self.size = size
            self.fx, self.cx, self.cy = float(fx), float(cx), float(cy)
            self.rebuilds += 1
            return True
        except Exception:  # noqa: BLE001
            self._close_eyes()
            return False

    def read_stereo(self) -> tuple[np.ndarray, np.ndarray] | None:
        pair = self.read_stereo_rgb()
        if pair is None:
            return None
        return cv2.cvtColor(pair[0], cv2.COLOR_RGB2GRAY), cv2.cvtColor(pair[1], cv2.COLOR_RGB2GRAY)

    def snapshot_devices(self) -> list[dict[str, Any]]:
        """所有已连接 OpenVR 设备的位姿（追踪站立系，与 HMD 同一拍）+ 类别/角色/型号。

        不再调 ``getDeviceToAbsoluteTrackingPose``：读的是本拍 ``hmd_rotation()`` 刚填好的 ``_poses``，
        所以手柄/追踪器与 HMD、与紧随其后采的双目帧是**同一时刻**。只在录制的关键帧拍上调。
        ``T`` 是 3×4（OpenVR 原生 +y 上、−z 前，追踪米），离线用 ``inv(T_hmd) @ T_dev`` 换到头部系。
        型号等静态属性按 (槽位, 类别) 缓存：每个设备只问一次。
        """
        vr, sys_ = self._vr, self._system
        out = []
        for i in range(len(self._poses)):
            if not sys_.isTrackedDeviceConnected(i):
                continue
            cls = int(sys_.getTrackedDeviceClass(i))
            props = self._dev_props.get(i)
            if props is None or props["c"] != cls:
                props = {"c": cls}
                # 不是所有设备都有这些属性：取不到/为空就不记。
                for p, k in ((vr.Prop_SerialNumber_String, "serial"), (vr.Prop_ModelNumber_String, "model"),
                             (vr.Prop_TrackingSystemName_String, "sys"), (vr.Prop_ControllerType_String, "ctype")):
                    try:
                        v = sys_.getStringTrackedDeviceProperty(i, p)
                    except Exception:  # noqa: BLE001 - openvr 的属性错误码异常
                        continue
                    if v:
                        props[k] = v
                self._dev_props[i] = props
            pose = self._poses[i]
            m = pose.mDeviceToAbsoluteTracking
            # 角色每次都读：两只手柄会互换左右。
            out.append({"i": i, **props, "r": int(sys_.getControllerRoleForTrackedDeviceIndex(i)),
                        "v": bool(pose.bPoseIsValid),
                        "T": [[round(float(m[a][b]), 4) for b in range(4)] for a in range(3)]})
        return out

    def self_hand_capsules(
        self,
        *,
        hand_radius_m: float = 0.18,
        forearm_radius_m: float = 0.15,
        torso_radius_m: float = 0.25,
    ) -> tuple[_SelfCapsule, ...]:
        """复用本拍 ``hmd_rotation()`` 刚填好的 ``_poses``，提取有效手柄与髋部构造左眼 base 系自身剔除胶囊体。

        不重新调用 ``getDeviceToAbsoluteTrackingPose``，不查字符串属性，开销 < 35 µs。
        """
        vr, sys_ = self._vr, self._system
        poses = self._poses
        if vr is None or sys_ is None or poses is None:
            return ()
        hmd_idx = int(getattr(vr, "k_unTrackedDeviceIndex_Hmd", 0))
        if not (0 <= hmd_idx < len(poses)):
            return ()
        hmd_pose = poses[hmd_idx]
        if not hmd_pose.bPoseIsValid:
            return ()
        hm = hmd_pose.mDeviceToAbsoluteTracking
        r_hmd = np.array([[float(hm[a][b]) for b in range(3)] for a in range(3)], dtype=np.float64)
        p_hmd = np.array([float(hm[0][3]), float(hm[1][3]), float(hm[2][3])], dtype=np.float64)
        ctrl_cls = int(getattr(vr, "TrackedDeviceClass_Controller", 2))
        tracker_cls = int(getattr(vr, "TrackedDeviceClass_GenericTracker", 3))
        ctrls: list[tuple[np.ndarray, int]] = []
        hip_pos: np.ndarray | None = None
        best_hip_err = math.inf
        for i in range(len(poses)):
            if i == hmd_idx or not sys_.isTrackedDeviceConnected(i):
                continue
            dev_cls = int(sys_.getTrackedDeviceClass(i))
            if dev_cls not in (ctrl_cls, tracker_cls):
                continue
            pose = poses[i]
            if not pose.bPoseIsValid:
                continue
            m = pose.mDeviceToAbsoluteTracking
            p_dev = np.array([float(m[0][3]), float(m[1][3]), float(m[2][3])], dtype=np.float64)
            if dev_cls == ctrl_cls:
                role = int(sys_.getControllerRoleForTrackedDeviceIndex(i))
                ctrls.append((p_dev, role))
            elif torso_radius_m > 0.0:
                dy = float(p_hmd[1] - p_dev[1])
                dh = float(math.hypot(float(p_dev[0] - p_hmd[0]), float(p_dev[2] - p_hmd[2])))
                if 0.20 <= dy <= 0.78 and dh <= 0.40:
                    err = abs(dy - 0.45) + 0.5 * dh
                    if err < best_hip_err:
                        best_hip_err = err
                        hip_pos = p_dev
        if not ctrls and torso_radius_m <= 0.0:
            return ()
        return build_self_hand_capsules_from_poses(
            r_hmd,
            p_hmd,
            ctrls,
            baseline_m=float(self.baseline_m),
            hand_radius_m=float(hand_radius_m),
            forearm_radius_m=float(forearm_radius_m),
            torso_radius_m=float(torso_radius_m),
            hip_pos=hip_pos,
        )

    def is_dashboard_visible(self) -> bool:
        """检测 SteamVR Dashboard 悬浮菜单是否正在显示（避免把悬浮窗当成眼前 1 m 实体墙建进地图）。"""
        ov = self._overlay
        if ov is None and self._vr is not None and self._system is not None:
            get_ov = getattr(self._vr, "VROverlay", None)
            if callable(get_ov):
                try:
                    ov = self._overlay = get_ov()
                except Exception:  # noqa: BLE001
                    ov = None
        if ov is not None:
            fn = getattr(ov, "isDashboardVisible", None)
            if callable(fn):
                try:
                    return bool(fn())
                except Exception:  # noqa: BLE001
                    return False
        return False

    def dashboard_command(self) -> Path:
        """只允许收起 VRChat 场景的仪表盘，使用当前 OpenVR 运行时自带的命令。"""
        from .openvr_source import vrchat_scene
        if not vrchat_scene(self._compositor):
            raise RuntimeError("无法确认当前场景为 VRChat")
        runtime = Path(self._vr.getRuntimePath())
        if not runtime.is_absolute():
            raise RuntimeError("SteamVR 运行时路径不可用")
        return runtime / "bin" / "win64" / "vrcmd.exe"

    def close(self) -> None:
        self._close_eyes()
        self._compositor = None
        self._overlay = None
        self._reset_ft_state()
        self._release_device()
        # 只有 init 成功过才 shutdown：失败路径上再调一次 VR_Shutdown，本身就是又一次
        # 读已失效上下文的机会（同一个 0x0 崩法）。
        if self._system is not None and self._inited and self._vr is not None:
            try:
                self._vr.shutdown()
            except Exception:                             # noqa: BLE001 - 关闭路径尽力而为
                pass
            self._inited = False
        self._system = None


_CorridorCoords = tuple[np.ndarray, np.ndarray, np.ndarray]
_SelfCapsule = (
    tuple[tuple[float, float, float], tuple[float, float, float], float]
    | tuple[tuple[float, float, float], tuple[float, float, float], float, str]
)


def build_self_hand_capsules_from_poses(
    r_hmd: np.ndarray,
    p_hmd: np.ndarray,
    controllers: Sequence[tuple[np.ndarray, int]],
    *,
    baseline_m: float = 0.0,
    hand_radius_m: float = 0.18,
    forearm_radius_m: float = 0.15,
    torso_radius_m: float = 0.0,
    hip_pos: np.ndarray | None = None,
    max_reach_m: float = 1.25,
) -> tuple[_SelfCapsule, ...]:
    """从 OpenVR 站立系（+X 右 +Y 上 -Z 前，追踪米）HMD、手柄与可选髋部位置构造左眼 base 系紧凑剔除胶囊体。

    仅依赖 3D 位置（不受 Index/Quest/虚拟手柄握把倾角影响）；双目点云与 OpenVR 追踪位姿同属追踪米，
    因此对任意 avatar 身高缩放（world_scale）自动 1:1 对齐。
    """
    r_arr = np.asarray(r_hmd, dtype=np.float64)
    p_arr = np.asarray(p_hmd, dtype=np.float64)
    if r_arr.shape != (3, 3) or p_arr.shape != (3,):
        return ()
    if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(p_arr))):
        return ()
    hand_r = float(hand_radius_m)
    forearm_r = float(forearm_radius_m)
    torso_r = float(torso_radius_m)
    reach_lim = float(max_reach_m)
    if not (
        math.isfinite(hand_r)
        and hand_r > 0.0
        and math.isfinite(forearm_r)
        and forearm_r >= 0.0
        and math.isfinite(torso_r)
        and torso_r >= 0.0
    ):
        return ()
    up_s = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    fwd_raw = np.array([-r_arr[0, 2], 0.0, -r_arr[2, 2]], dtype=np.float64)
    fwd_n = float(np.linalg.norm(fwd_raw))
    if fwd_n > 1e-4:
        fwd_h = fwd_raw / fwd_n
        right_h = np.cross(fwd_h, up_s)
    else:
        right_raw = np.array([r_arr[0, 0], 0.0, r_arr[2, 0]], dtype=np.float64)
        rn = float(np.linalg.norm(right_raw))
        right_h = (right_raw / rn) if rn > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        fwd_h = np.cross(up_s, right_h)
    eye_y_off = 0.5 * float(baseline_m) if (math.isfinite(float(baseline_m)) and float(baseline_m) > 0.0) else 0.0
    # C_BASE.T @ R_hmd.T 将 OpenVR 站立系偏移直接旋到 HMD base 系（+x 前 +y 左 +z 上）
    rot_stand_to_base = C_BASE.T @ r_arr.T

    def _to_base(pt_stand: np.ndarray) -> tuple[float, float, float]:
        pb = rot_stand_to_base @ (pt_stand - p_arr)
        return (float(pb[0]), float(pb[1] - eye_y_off), float(pb[2]))

    out: list[_SelfCapsule] = []
    for p_ctrl_raw, role in controllers:
        p_ctrl = np.asarray(p_ctrl_raw, dtype=np.float64).reshape(-1)
        if p_ctrl.size != 3 or not np.all(np.isfinite(p_ctrl)):
            continue
        rel = p_ctrl - p_arr
        reach = float(np.linalg.norm(rel))
        if not math.isfinite(reach) or reach > reach_lim:
            continue
        role_i = int(role)
        if role_i == 1:
            side = -1.0
        elif role_i == 2:
            side = 1.0
        else:
            side = -1.0 if float(np.dot(rel, right_h)) < 0.0 else 1.0
        p_sh = p_arr + (side * 0.18) * right_h - 0.24 * up_s - 0.04 * fwd_h
        # 手掌/指尖胶囊：从手腕中心向外（沿肩→手方向）延伸 8 cm，包覆掌心、手指与近距视差晕边
        v_out = p_ctrl - p_sh
        d_out = float(np.linalg.norm(v_out))
        p_tip = (p_ctrl + 0.08 * (v_out / d_out)) if d_out > 0.05 else p_ctrl
        a_hand = _to_base(p_ctrl)
        b_hand = _to_base(p_tip)
        if max(a_hand[0], b_hand[0]) + hand_r > 0.0:
            out.append((a_hand, b_hand, hand_r))
        # 前臂胶囊：仅从手腕向肩肘后下方回缩（<= 32 cm），绝不向房间前方外延
        if forearm_r > 0.0:
            p_el = p_sh - 0.08 * up_s
            v_arm = p_el - p_ctrl
            d_arm = float(np.linalg.norm(v_arm))
            if d_arm > 0.05:
                seg_len = min(0.32, 0.65 * d_arm)
                p_fa = p_ctrl + seg_len * (v_arm / d_arm)
                b_fa = _to_base(p_fa)
                if max(a_hand[0], b_fa[0]) + forearm_r > 0.0:
                    out.append((a_hand, b_fa, forearm_r))
    # 自身躯干/胸口胶囊：上端对齐领口（眼下 14 cm），在 clip_self_hand_points 中沿脊柱上端平切于眼下 4 cm，
    # 消除低头 -10°..-25° 时双目底沿扫到自身领结/胸口/上裙触发 0.16 m 假近障，绝不遮蔽眼平或 >= 0.28 m 真实障碍。
    if torso_r > 0.0:
        p_top = p_arr - 0.14 * up_s + 0.055 * fwd_h
        p_bot: np.ndarray | None = None
        if hip_pos is not None:
            hp = np.asarray(hip_pos, dtype=np.float64).reshape(-1)
            if hp.size == 3 and np.all(np.isfinite(hp)):
                dy_h = float(p_arr[1] - hp[1])
                dh_h = float(math.hypot(float(hp[0] - p_arr[0]), float(hp[2] - p_arr[2])))
                if 0.15 <= dy_h <= 0.85 and dh_h <= 0.45:
                    p_bot = hp - 0.14 * up_s + 0.055 * fwd_h
        if p_bot is None:
            p_bot = p_arr - 0.58 * up_s + 0.04 * fwd_h
        if float(p_bot[1]) > float(p_top[1]) - 0.08:
            p_bot = p_top - 0.08 * up_s
        a_torso = _to_base(p_top)
        b_torso = _to_base(p_bot)
        if max(a_torso[0], b_torso[0]) + torso_r > 0.0:
            out.append((a_torso, b_torso, torso_r, "torso"))
    return tuple(out)


def clip_self_hand_points(
    points_base: np.ndarray,
    capsules: Sequence[_SelfCapsule],
) -> tuple[np.ndarray, int]:
    """胶囊只用于找候选点：手部胶囊需腕部实测点佐证与深度连续；躯干胶囊严格限定在眼平线下并带贴墙护栏。"""
    if not len(points_base) or not capsules:
        return points_base, 0
    min_x = min(min(cap[0][0], cap[1][0]) - cap[2] for cap in capsules)
    max_x = max(max(cap[0][0], cap[1][0]) + cap[2] for cap in capsules)
    min_y = min(min(cap[0][1], cap[1][1]) - cap[2] for cap in capsules)
    max_y = max(max(cap[0][1], cap[1][1]) + cap[2] for cap in capsules)
    min_z = min(min(cap[0][2], cap[1][2]) - cap[2] for cap in capsules)
    max_z = max(max(cap[0][2], cap[1][2]) + cap[2] for cap in capsules)
    in_box = (
        (points_base[:, 0] >= min_x)
        & (points_base[:, 0] <= max_x)
        & (points_base[:, 1] >= min_y)
        & (points_base[:, 1] <= max_y)
        & (points_base[:, 2] >= min_z)
        & (points_base[:, 2] <= max_z)
    )
    cand = np.flatnonzero(in_box)
    if not len(cand):
        return points_base, 0
    sub = np.asarray(points_base[cand], dtype=np.float32)
    drop = np.zeros(len(cand), dtype=bool)
    for cap in capsules:
        a, b, r = cap[0], cap[1], cap[2]
        kind = cap[3] if len(cap) >= 4 else "hand"
        a_v = np.array(a, dtype=np.float32)
        b_v = np.array(b, dtype=np.float32)
        ab = b_v - a_v
        ab_len2 = float(np.dot(ab, ab))
        ap = sub - a_v
        if kind == "torso":
            if ab_len2 > 1e-10:
                t = np.clip((ap @ ab) / ab_len2, 0.0, 1.0)
                diff = ap - t[:, None] * ab
                # 上端沿脊柱方向平切于领口上方 +10 cm（即眼平线下 4 cm），绝不向上鼓入眼平视野
                u_up = -ab / np.float32(math.sqrt(ab_len2))
                below_eye = (ap @ u_up) <= np.float32(0.10)
            else:
                diff = ap
                below_eye = np.ones(len(cand), dtype=bool)
            d2 = np.einsum("ij,ij->i", diff, diff)
            tight = (d2 <= r * r) & below_eye
            if np.any(tight):
                # 贴墙护栏：仅当躯干上方眼平中央视野（|y|<=0.30 m）存在横向连续（>=16 cm）的实体墙面（>=60 点）时，
                # 才放弃躯干剔除以保留完整墙面点云；防止脸侧 4-5 cm 宽的发丝反杀整个胸口/领口剔除。
                t_max_x = float(max(a[0], b[0]) + r)
                t_eye_z = float(a[2] + 0.12)
                wall_above = (
                    (points_base[:, 0] > 0.0)
                    & (points_base[:, 0] <= t_max_x + 0.04)
                    & (np.abs(points_base[:, 1]) <= 0.30)
                    & (points_base[:, 2] >= t_eye_z)
                )
                n_wa = int(np.count_nonzero(wall_above))
                if n_wa >= 60:
                    wy = points_base[wall_above, 1]
                    if float(np.max(wy) - np.min(wy)) >= 0.16:
                        continue
                drop |= tight
            continue
        # 手柄坐标只是先验。骨段穿过障碍物时，不能拿障碍物本身当作手腕的证据。
        if np.count_nonzero(np.einsum("ij,ij->i", ap, ap) <= min(r, 0.05) ** 2) < 3:
            continue
        if ab_len2 > 1e-10:
            t = np.clip((ap @ ab) / ab_len2, 0.0, 1.0)
            diff = ap - t[:, None] * ab
        else:
            diff = ap
        d2 = np.einsum("ij,ij->i", diff, diff)
        # 大胶囊含控制器定位误差和视差晕边，不能直接把整片空间宣告为可通行。
        # 手腕两侧各留至多 8 cm，向指尖/肘部延伸的部分只取贴近骨段的点。
        wrist = np.max(np.abs(ap), axis=1) <= 0.08
        core = d2 <= 0.087 ** 2
        tight = (d2 <= r * r) & (wrist | core)
        # 正对手掌的窄物面也可能落在胶囊内。只保留从腕部深度向两边连续的剔除区间。
        # 以 0 标出腕部所在层，按相机前向深度分层，不依赖点云的输入顺序。
        depth = np.sort(np.append(ap[tight, 0], np.float32(0.0)))
        gaps = np.flatnonzero(np.diff(depth) > 0.035)
        if len(gaps):
            split = int(np.searchsorted(depth[gaps], 0.0))
            if split:
                tight &= ap[:, 0] >= depth[gaps[split - 1] + 1]
            if split < len(gaps):
                tight &= ap[:, 0] <= depth[gaps[split]]
        drop |= tight
    n_drop = int(np.count_nonzero(drop))
    if n_drop == 0:
        return points_base, 0
    keep = np.ones(len(points_base), dtype=bool)
    keep[cand[drop]] = False
    return points_base[keep], n_drop


def _corridor_coords(points_base: np.ndarray, r_ob: np.ndarray, cam_h: float,
                     scale: float) -> _CorridorCoords | None:
    """同一帧的前向距离、横向距离（左正，世界米）和离地高度（追踪米）。"""
    if not len(points_base):
        return None
    fwd = np.array([r_ob[0, 0], r_ob[1, 0]], np.float32)
    n = float(np.hypot(*fwd))
    if n < 1e-6:
        return None
    fwd /= n
    q = points_base @ np.asarray(r_ob, np.float32).T
    along = (q[:, 0] * fwd[0] + q[:, 1] * fwd[1]) * scale
    across = (-q[:, 0] * fwd[1] + q[:, 1] * fwd[0]) * scale
    return along, across, q[:, 2] + cam_h


def _sampled_corridor(points_base: np.ndarray, r_ob: np.ndarray, cam_h: float, scale: float,
                       coords: _CorridorCoords | None = None) -> _CorridorCoords | None:
    """净空和地面检测共用原来的抽稀规则。独立调用或非 float32 输入保留旧精度。"""
    step = 4 if len(points_base) > 4000 else 1
    if coords is not None and all(axis.dtype == np.float32 for axis in coords):
        along, across, h = coords
        return along[::step], across[::step], h[::step]
    return _corridor_coords(np.asarray(points_base[::step], np.float32), r_ob, float(cam_h), float(scale))


def near_obstacle(points_base: np.ndarray, r_ob: np.ndarray, *, cam_h: float, scale: float,
                  ahead_m: float, half_width_m: float, ground_tol_m: float, top_m: float,
                  min_pts: int, _coords: _CorridorCoords | None = None) -> tuple[bool, int]:
    """当前双目帧里，正前方 ahead_m × 2·half_width_m（世界米）内的障碍点数。"""
    if not len(points_base):
        return False, 0
    coords = _coords or _corridor_coords(points_base, r_ob, cam_h, scale)
    if coords is None:
        return False, 0
    along, across, h = coords
    hit = (along > 0.0) & (along < ahead_m) & (np.abs(across) < half_width_m) & (h > ground_tol_m) & (h < top_m)
    count = int(np.count_nonzero(hit))
    return count >= min_pts, count


def local_clearance(
    points_base: np.ndarray,
    r_ob: np.ndarray,
    *,
    cam_h: float,
    scale: float,
    ground_tol_m: float,
    top_m: float,
    max_range_m: float = 2.8,
    center_half_w_m: float = 0.35,
    side_outer_w_m: float = 1.05,
    min_pts: int = 12,
    _coords: _CorridorCoords | None = None,
) -> tuple[float, float, float]:
    """从单帧双目点云（1/4 抽稀，~0.4 ms）计算中/左/右三条前向走廊的最近障碍距离（世界米）。

    不依赖全局 SLAM 位姿，用于长距离航位漂移或回环跳变时做「提前渐变减速 + 往空旷侧轻柔绕偏」。
    """
    hi = float(max_range_m)
    if len(points_base) < min_pts:
        return hi, hi, hi
    coords = _coords or _sampled_corridor(points_base, r_ob, cam_h, scale)
    if coords is None:
        return hi, hi, hi
    along, across, h = coords
    valid = (along > 0.02) & (along < hi) & (np.abs(across) < side_outer_w_m) & (h > ground_tol_m) & (h < top_m)
    if np.count_nonzero(valid) < min_pts:
        return hi, hi, hi
    av = along[valid]
    cv_a = across[valid]
    # 抽稀后用下限阈值 5..min_pts 过滤单点飞噪
    req = max(5, min_pts // 2)
    side_in = max(0.18, float(center_half_w_m) - 0.04)
    c_pts = av[np.abs(cv_a) <= center_half_w_m]
    l_pts = av[(cv_a > side_in) & (cv_a <= side_outer_w_m)]
    r_pts = av[(cv_a < -side_in) & (cv_a >= -side_outer_w_m)]
    dc = float(np.percentile(c_pts, 8.0)) if len(c_pts) >= req else hi
    dl = float(np.percentile(l_pts, 8.0)) if len(l_pts) >= req else hi
    dr = float(np.percentile(r_pts, 8.0)) if len(r_pts) >= req else hi
    return dc, dl, dr


def forward_floor_safe(
    points_base: np.ndarray,
    r_ob: np.ndarray,
    *,
    cam_h: float,
    scale: float,
    ground_tol_m: float,
    min_ahead_m: float = 0.8,
    max_ahead_m: float = 2.4,
    half_width_m: float = 0.35,
    min_floor_pts: int = 80,
    drop_tol_m: float = 0.65,
    steep_drop_tol_m: float = 0.85,
    _coords: _CorridorCoords | None = None,
) -> tuple[bool, int, int, bool]:
    """检测正前方走廊是否有连续平地以及是否存在明显陡降/悬崖。

    返回 ``(floor_ok, floor_n, drop_n, steep_drop)``：
    * ``floor_ok``：冷启动跨盲区前移的严格门控（需至少 ``min_floor_pts`` 个 ``|h| <= ground_tol_m`` 平地点，
      且 ``h < -drop_tol_m`` 的下陷点占比不超过 8%）。默认 fail-closed（空帧/虚空/悬崖/水池均返回 False）。
    * ``steep_drop``：常规巡航的保守急停门控（前方 ``[0.8, 2.0] m`` 内存在大量 ``h < -steep_drop_tol_m`` 陡降点
      且多于平地点，用于刹停在真正悬崖/深坑前；平地与 ~0.35 m 浅台阶/水池不误触发）。
    """
    if len(points_base) < 12 or not (math.isfinite(cam_h) and math.isfinite(scale) and scale > 0.0):
        return False, 0, 0, False
    coords = _coords or _sampled_corridor(points_base, r_ob, cam_h, scale)
    if coords is None:
        return False, 0, 0, False
    along, across, h = coords
    corridor = (along >= min_ahead_m) & (along <= max_ahead_m) & (np.abs(across) <= half_width_m) & np.isfinite(h)
    if not bool(corridor.any()):
        return False, 0, 0, False
    hm = h[corridor]
    am = along[corridor]
    floor_n = int(np.count_nonzero(np.abs(hm) <= ground_tol_m))
    drop_n = int(np.count_nonzero(hm < -drop_tol_m))
    floor_ok = (floor_n >= min_floor_pts) and (drop_n <= max(15, int(0.08 * (floor_n + drop_n))))
    near_hm = hm[am <= min(max_ahead_m, 2.0)]
    steep_n = int(np.count_nonzero(near_hm < -steep_drop_tol_m))
    near_floor_n = int(np.count_nonzero(np.abs(near_hm) <= ground_tol_m))
    steep_drop = (steep_n >= min_floor_pts) and (steep_n > near_floor_n)
    return bool(floor_ok), floor_n, drop_n, bool(steep_drop)


def _stereo_safety(
    pts: np.ndarray, r_ob: np.ndarray, cfg: OnlineNavConfig, *, cam_h: float, scale: float,
    stop_hw: float, mirror_clearance: tuple[float, float, float] | None,
) -> tuple[bool, int, tuple[float, float, float], tuple[bool, int, int, bool]]:
    """镜面裁剪后只投影一次，急停用全量点，净空与悬崖判断共用本帧的抽稀视图。"""
    full = _corridor_coords(pts, r_ob, cam_h, scale)
    sampled = _sampled_corridor(pts, r_ob, cam_h, scale, full) if full is not None else None
    near, n = near_obstacle(
        pts, r_ob, cam_h=cam_h, scale=scale, ahead_m=cfg.stop_ahead_m,
        half_width_m=stop_hw, ground_tol_m=cfg.mapper.ground_tol_m,
        top_m=cfg.mapper.obst_top_m, min_pts=cfg.stop_min_pts, _coords=full)
    clr = local_clearance(
        pts, r_ob, cam_h=cam_h, scale=scale, ground_tol_m=cfg.mapper.ground_tol_m,
        top_m=cfg.mapper.obst_top_m, center_half_w_m=stop_hw, _coords=sampled)
    if mirror_clearance is not None:
        clr = (min(clr[0], mirror_clearance[0]), min(clr[1], mirror_clearance[1]), min(clr[2], mirror_clearance[2]))
        if mirror_clearance[0] < cfg.stop_ahead_m:
            near = True
            n = max(n, cfg.stop_min_pts)
    fsafe = forward_floor_safe(
        pts, r_ob, cam_h=cam_h, scale=scale, ground_tol_m=cfg.mapper.ground_tol_m, _coords=sampled)
    return near, n, clr, fsafe


def clip_points_behind_mirrors(
    points_base: np.ndarray,
    origin_xy_world: tuple[float, float],
    r_ob: np.ndarray,
    *,
    scale: float,
    mirrors: Sequence[dict[str, Any]],
    behind_margin_m: float = 0.06,
    lateral_pad_m: float = 0.08,
) -> tuple[np.ndarray, int]:
    """剔除光线穿过已知镜面线段落入镜背面的双目虚像点，防止建图凿出“镜后幻影房”。

    无镜面时 O(1) 零拷贝直通；对台面/洗手台上方的高位镜（``z_lo > 0.25``）按光线交点高度门控，
    保留镜子下方真实台面点云。
    """
    if not mirrors or len(points_base) == 0:
        return points_base, 0
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(scale) and scale > 0.0):
        return points_base, 0
    r_arr = np.asarray(r_ob, dtype=np.float32)
    q = np.asarray(points_base, dtype=np.float32) @ r_arr.T
    dx = q[:, 0] * float(scale)
    dy = q[:, 1] * float(scale)
    dz = q[:, 2] * float(scale)
    dist_xy = np.hypot(dx, dy)
    clipped = np.zeros(len(points_base), dtype=bool)
    margin = max(0.01, float(behind_margin_m))
    for m in mirrors:
        a = m.get("a_xy")
        b = m.get("b_xy")
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) >= 2 and len(b) >= 2):
            continue
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        sx, sy = bx - ax, by - ay
        seg_len = math.hypot(sx, sy)
        if seg_len < 0.2:
            continue
        cx_m, cy_m = 0.5 * (ax + bx), 0.5 * (ay + by)
        if math.hypot(cx_m - ox, cy_m - oy) > 12.0 + 0.5 * seg_len:
            continue
        qx, qy = ax - ox, ay - oy
        denom = dx * sy - dy * sx
        valid_d = np.abs(denom) > 1e-7
        if not bool(valid_d.any()):
            continue
        inv_d = np.where(valid_d, 1.0 / np.where(valid_d, denom, 1.0), 0.0)
        t = (qx * sy - qy * sx) * inv_d
        u = (qx * dy - qy * dx) * inv_d
        pad_u = float(lateral_pad_m) / max(seg_len, 0.4)
        hit = valid_d & (t > 0.0) & (u >= -pad_u) & (u <= 1.0 + pad_u) & (((1.0 - t) * dist_xy) > margin)
        zr = m.get("z_range")
        if bool(hit.any()) and isinstance(zr, (list, tuple)) and len(zr) >= 2:
            z_lo, z_hi = float(zr[0]), float(zr[1])
            if math.isfinite(z_lo) and math.isfinite(z_hi) and z_lo > 0.25:
                z_hit = t * dz
                hit &= (z_hit >= (z_lo - 0.15)) & (z_hit <= (z_hi + 0.20))
        if bool(hit.any()):
            clipped |= hit
    n_clip = int(np.count_nonzero(clipped))
    if n_clip == 0:
        return points_base, 0
    return points_base[~clipped], n_clip


def mirror_corridor_clearance(
    origin_xy_world: tuple[float, float],
    yaw_rad: float,
    mirrors: Sequence[dict[str, Any]],
    *,
    max_range_m: float = 2.8,
    center_half_w_m: float = 0.35,
    side_outer_w_m: float = 1.05,
) -> tuple[float, float, float]:
    """把已知镜面玻璃线段按 ``local_clearance`` 同口径投影到前向中/左/右三条走廊，防止面向镜子贴脸撞玻璃。"""
    hi = float(max_range_m)
    if not mirrors:
        return hi, hi, hi
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(yaw_rad)):
        return hi, hi, hi
    fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
    side_in = max(0.18, float(center_half_w_m) - 0.04)
    dc, dl, dr = hi, hi, hi
    for m in mirrors:
        a = m.get("a_xy")
        b = m.get("b_xy")
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) >= 2 and len(b) >= 2):
            continue
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 0.2:
            continue
        cx_m, cy_m = 0.5 * (ax + bx), 0.5 * (ay + by)
        if math.hypot(cx_m - ox, cy_m - oy) > hi + 0.5 * seg_len + 0.5:
            continue
        n_samp = max(6, min(96, int(math.ceil(seg_len / 0.08)) + 1))
        us = np.linspace(0.0, 1.0, n_samp, dtype=np.float32)
        px = (ax + us * (bx - ax)) - ox
        py = (ay + us * (by - ay)) - oy
        along = px * fx + py * fy
        across = -px * fy + py * fx
        in_r = (along > 0.05) & (along < hi) & (np.abs(across) <= side_outer_w_m)
        if not bool(in_r.any()):
            continue
        av, cv_a = along[in_r], across[in_r]
        cm = np.abs(cv_a) <= center_half_w_m
        if bool(cm.any()):
            dc = min(dc, float(av[cm].min()))
        lm = (cv_a > side_in) & (cv_a <= side_outer_w_m)
        if bool(lm.any()):
            dl = min(dl, float(av[lm].min()))
        rm = (cv_a < -side_in) & (cv_a >= -side_outer_w_m)
        if bool(rm.any()):
            dr = min(dr, float(av[rm].min()))
    return dc, dl, dr


def mirror_view_coverage(
    origin_xy_world: tuple[float, float],
    yaw_rad: float,
    mirrors: Sequence[dict[str, Any]],
    *,
    fov_h_deg: float = 102.45,
    max_dist_m: float = 2.2,
) -> tuple[float, float | None]:
    """估计近距镜面在当前水平视场中的占比（0..1）与最近镜距，用于近贴照镜时屏蔽污染回环的反射 ORB 特征。"""
    if not mirrors:
        return 0.0, None
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(yaw_rad)):
        return 0.0, None
    half_fov = 0.5 * math.radians(max(20.0, float(fov_h_deg)))
    intervals: list[tuple[float, float]] = []
    min_d: float | None = None
    for m in mirrors:
        a = m.get("a_xy")
        b = m.get("b_xy")
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) >= 2 and len(b) >= 2):
            continue
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        sx, sy = bx - ax, by - ay
        l2 = sx * sx + sy * sy
        if l2 < 0.04:
            continue
        proj = max(0.0, min(1.0, ((ox - ax) * sx + (oy - ay) * sy) / l2))
        px, py = ax + proj * sx, ay + proj * sy
        d_seg = math.hypot(ox - px, oy - py)
        if d_seg > max_dist_m:
            continue
        # 抽样镜面线段在相机前方的水平视角区间
        n_samp = max(5, min(33, int(math.ceil(math.sqrt(l2) / 0.15)) + 1))
        angs: list[float] = []
        for i in range(n_samp):
            u = i / float(n_samp - 1)
            mx, my = ax + u * sx, ay + u * sy
            rel = _wrap(math.atan2(my - oy, mx - ox) - yaw_rad)
            if abs(rel) <= half_fov:
                angs.append(rel)
        if len(angs) >= 2:
            lo_a, hi_a = max(-half_fov, min(angs)), min(half_fov, max(angs))
            if hi_a > lo_a:
                intervals.append((lo_a, hi_a))
                min_d = d_seg if min_d is None else min(min_d, d_seg)
    if not intervals:
        return 0.0, None
    intervals.sort()
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for lo_a, hi_a in intervals[1:]:
        if lo_a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi_a)
        else:
            merged.append([lo_a, hi_a])
    cov = sum(hi_a - lo_a for lo_a, hi_a in merged) / max(1e-6, 2.0 * half_fov)
    return min(1.0, max(0.0, cov)), min_d


def point_behind_mirror(
    origin_xy_world: tuple[float, float],
    target_xy_world: tuple[float, float],
    mirrors: Sequence[dict[str, Any]],
    *,
    behind_margin_m: float = 0.08,
    lateral_pad_m: float = 0.08,
) -> bool:
    """判断 2D 目标点是否位于从 ``origin_xy_world`` 望去某块镜面的背面（即镜中虚像/倒影）。"""
    if not mirrors:
        return False
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    tx, ty = float(target_xy_world[0]), float(target_xy_world[1])
    dx, dy = tx - ox, ty - oy
    dist = math.hypot(dx, dy)
    if dist <= behind_margin_m or not math.isfinite(dist):
        return False
    for m in mirrors:
        a = m.get("a_xy")
        b = m.get("b_xy")
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) >= 2 and len(b) >= 2):
            continue
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        sx, sy = bx - ax, by - ay
        seg_len = math.hypot(sx, sy)
        if seg_len < 0.2:
            continue
        denom = dx * sy - dy * sx
        if abs(denom) <= 1e-8:
            continue
        qx, qy = ax - ox, ay - oy
        t = (qx * sy - qy * sx) / denom
        u = (qx * dy - qy * dx) / denom
        pad_u = float(lateral_pad_m) / max(seg_len, 0.4)
        if t > 0.0 and (-pad_u <= u <= 1.0 + pad_u) and ((1.0 - t) * dist) > behind_margin_m:
            return True
    return False


def ray_hits_mirror(
    origin_xy_world: tuple[float, float],
    ray_yaw_rad: float,
    mirrors: Sequence[dict[str, Any]],
    *,
    max_range_m: float = 6.5,
    lateral_pad_m: float = 0.08,
) -> tuple[dict[str, Any], float] | None:
    """从 ``origin_xy_world`` 沿 ``ray_yaw_rad`` 发射 2D 射线，返回最近命中的镜面及距离（米）。"""
    if not mirrors:
        return None
    ox, oy = float(origin_xy_world[0]), float(origin_xy_world[1])
    dx, dy = math.cos(ray_yaw_rad), math.sin(ray_yaw_rad)
    best: tuple[dict[str, Any], float] | None = None
    for m in mirrors:
        a = m.get("a_xy")
        b = m.get("b_xy")
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) >= 2 and len(b) >= 2):
            continue
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        sx, sy = bx - ax, by - ay
        seg_len = math.hypot(sx, sy)
        if seg_len < 0.2:
            continue
        denom = dx * sy - dy * sx
        if abs(denom) <= 1e-8:
            continue
        qx, qy = ax - ox, ay - oy
        t = (qx * sy - qy * sx) / denom
        u = (qx * dy - qy * dx) / denom
        pad_u = float(lateral_pad_m) / max(seg_len, 0.4)
        if 0.05 < t <= float(max_range_m) and (-pad_u <= u <= 1.0 + pad_u):
            if best is None or t < best[1]:
                best = (m, float(t))
    return best


class OnlineNavigator:
    """三条线程：感知（位姿 20 Hz + 双目）、建图（排队的关键帧/轨迹 → 栅格化 + 重规划）、控制 10 Hz。

    感知线程只拿轻锁 ``_state_lock``：关键帧、trail 先排队，由建图线程在重锁 ``_nav_lock``
    下灌进 mapper。否则一次 ~130 ms 的栅格化会卡住 20 Hz 的航位推算。

    外部依赖全是注入的可调用对象，测试可以用假的：
    * ``motion_history()`` → OSC 速度样本（``timestamp`` 与 ``clock`` 同一单调时钟）；
    * ``vertical_history()``（可选）→ OSC VelocityY / Grounded 样本，同一时钟；只进录制；
    * ``send_move(forward, duration_ms)`` / ``send_turn(correction_deg)``（正数 = 左转 CCW）；
    * ``stop_motion()``；``drive_block_reason()`` → None 可驾驶，否则为不能动的原因。
    """

    def __init__(self, *, motion_history: Callable[[], Sequence[dict[str, Any]]],
                 send_move: Callable[[float, int], Any], send_turn: Callable[[float], Any],
                 stop_motion: Callable[[], Any], drive_block_reason: Callable[[], str | None],
                 soft_stop_motion: Callable[[], Any] | None = None,
                 sensors_factory: Callable[[], Any] | None = None,
                 cfg: OnlineNavConfig | None = None, clock: Callable[[], float] = time.perf_counter,
                 record_root: Path | None = None, memory: NavMemoryStore | None = None,
                 world_identity: Callable[[], dict[str, Any]] | None = None,
                 vertical_history: Callable[[], Sequence[dict[str, Any]]] | None = None,
                 param_history: Callable[[], Sequence[dict[str, Any]]] | None = None,
                 avatar_snapshot: Callable[[], dict[str, Any]] | None = None,
                 semantic_vlm_fn: VlmCallable | None = None) -> None:
        self.cfg = cfg or OnlineNavConfig()
        self._semantic_vlm_fn = semantic_vlm_fn
        # start() 把 cfg 换成按头像缩放修正过的那份（_cfg_eff）；_cfg_user 留着配置原值，重启不会叠乘。
        # 外部直接赋值 self.cfg（测试）时以新值为准。
        self._cfg_user = self._cfg_eff = self.cfg
        self._avatar_scale: dict[str, Any] | None = None
        self._start_args: dict[str, Any] = {}
        self._life_lock = threading.RLock()           # start/stop 与缩放重开互斥
        self._rescales: list[dict[str, Any]] = []     # 会话中缩放触发的重开（跨重开保留，status 里看）
        self._rescaling = False
        self._scale_pending: tuple[float, float] | None = None   # (首次看到的时刻, 读数)：等它稳住
        self._scale_view: dict[str, Any] | None = None           # 缩放线程最近一次读数
        # 持久记忆（按世界分区）。world_identity() → {"world_key", ...}；key 为空时本次会话不写记忆。
        self.memory = memory
        self._world_identity = world_identity
        self._mem: SessionWriter | None = None
        self._mem_reason: str | None = "not_started"
        self._record_root = None if record_root is None else Path(record_root)
        self.recorder: SessionRecorder | None = None
        # 外部控制头（VLA）要不要每拍左目 RGB：置 True 后感知循环多采一路彩色
        # （与 read_stereo 同一次采集，只差一次 cvtColor）。必须在会话 start 之前设置。
        self.policy_frames = False
        self.share_vision = False
        self.before_sensors_open: Callable[[], None] | None = None
        # False = 外部 VLA 独立接管执行：本线程只继续提供感知/近距安全数据，
        # 不运行 PathFollower，也不发送移动或转向。
        self.drive_enabled = True
        self._motion_history = motion_history
        # VelocityY / Grounded：目前只录不用（多层/竖直漂移的离线评估数据）。
        self._vertical_history = vertical_history or (lambda: ())
        # 内置运动/缩放参数逐条原始样本 + 开录时的缓存快照：同样只录不用（缩放会改双目尺度和移动速度）。
        self._param_history = param_history or (lambda: ())
        self._avatar_snapshot = avatar_snapshot or (lambda: {})
        self._send_move = send_move
        self._send_turn = send_turn
        self._stop_motion = stop_motion
        self._soft_stop_motion = soft_stop_motion or stop_motion
        self._drive_block_reason = drive_block_reason
        # 默认工厂吃 ``cfg.capture_width``（默认 1080；实际分辨率看镜像纹理，见 OnlineNavConfig）。
        # 测试注入的假传感器不受影响。
        self._sensors_factory = sensors_factory or (
            lambda: OpenVRSensors(target_width=self.cfg.capture_width))
        self._clock = clock
        self._state_lock = threading.Lock()
        self._nav_lock = threading.RLock()
        self._event_cond = threading.Condition()
        self._events: deque[dict[str, Any]] = deque(maxlen=64)
        self._event_seq: int = 0
        self._stop = threading.Event()
        self._map_event = threading.Event()
        # 会话代号：start 时 +1。stop 只等线程 2 s，LAS2 首次编译（70–330 s）会超时，
        # 旧双目线程编完那一帧时可能已经换了会话 ⇒ 它要据此丢掉结果，不能写进新会话的图。
        self._gen = 0
        self._goal_id_seq = itertools.count(1)
        self._unified_control_cb: Callable[[NavLocomotionSnapshot | None], bool] | None = None
        self._motion_feedback_fn: Callable[[], tuple[MotionFeedbackSample, bool]] | None = None
        self._vrc_fwd_max_mps_fn: Callable[[], float] | None = None
        self._threads: list[threading.Thread] = []
        # OR-9：跨会话保留存活的后台采纳线程列表，不在 _reset() 清空，供 shutdown() 有界 join。
        self._align_threads: list[threading.Thread] = []
        # stop() 因建图线程存活超时而跳过收尾时置 True；待旧线程退出后在下次 stop()/start() 补齐收尾，
        # 避免 NavMemoryStore._active 长期残留 session_already_active 或泄漏 SessionRecorder 写线程。
        self._finalize_pending = False
        self.dashboard_auto_close = DashboardAutoClose()
        self._reset()

    def _clock_domain_name(self) -> str:
        """注入时钟的名字，落盘用。测试注入假时钟时如实写 custom，不谎称 perf_counter。"""
        name = getattr(self._clock, "__name__", "") or "custom"
        return name if name in ("perf_counter", "monotonic") else "custom"

    def _reset(self) -> None:
        self._rescaling = False
        self._recovering = False
        self._map_yaw_offset_rad = 0.0
        self._map_yaw_rev = 0
        self._map_shift_rev = 0
        self._nav_goal_id = 0
        self._nav_goal_kind = "idle"
        self._goal_event_emitted_id = 0
        self._locomotion_snapshot: NavLocomotionSnapshot | None = None
        self._arrival_tracker = ArrivalConfirmationTracker()
        self._airborne_events: deque[dict[str, Any]] = deque(maxlen=16)
        c = self.cfg
        self.mapper = KeyframeGridMapper(c.mapper)
        self.session = NavSession(
            self.mapper, radius_m=c.radius_m, request_update=self._request_map_update,
            explore_speed_scale=c.explore_speed_scale, goto_speed_scale=c.goto_speed_scale,
            explore_pause_s=c.explore_pause_s,
        )
        self.heading_track = HeadingTrack()
        # 2026-10-28：enable_vertical 时把竖向积分接进 DR（见 DeadReckoner 的文档串）。
        self.dr = DeadReckoner(c.world_scale, c.osc_lag_s,
                               zoh_max_s=c.osc_zoh_max_s, zoh_fade_s=c.osc_zoh_fade_s,
                               speed_scale=c.osc_speed_scale,
                               enable_vertical=c.enable_vertical)
        self.loops = LoopCloser(c.loop) if c.loop_closure else None
        self._offset = np.zeros(2)          # 回环修正量（追踪米），加在原始航位推算上
        self._last_loop: dict[str, Any] | None = None
        self._loop_status: dict[str, Any] | None = None if self.loops is None else self.loops.status()
        self._cam_h = self.mapper.cam_h
        self._pose: np.ndarray | None = None
        self._pose_at: float | None = None
        self._stereo_at: float | None = None
        self._stereo_none_streak = 0
        self._stereo_rebuilds = 0
        # 最近几帧左目 RGB 与采集时刻（policy_frames=True 时由感知线程填）。
        # 保留 ~0.6 s：训练侧输入是「当前帧 + 0.2 s 前帧」（policy_histframe.HISTORY_FRAME_S），
        # 1 Hz 的 runner 自己采不到 0.2 s 的历史（相邻采样差 1 s），必须从这里取。
        # maxlen=12 在 7.9–10 Hz 采集下约 1.2–1.5 s，远大于 0.2 s 需求，无需改。
        self._policy_hist: deque[tuple[float, np.ndarray]] = deque(maxlen=12)
        self._vision_sample: tuple[float, np.ndarray, tuple[float, float]] | None = None
        self._near = False
        self._near_pts = 0
        self._clearance: tuple[float, float, float] = (9.9, 9.9, 9.9)
        self._near_clear_streak = 0
        self._near_clear_since: float | None = None
        self._near_held_clr: tuple[float, float, float] = (9.9, 9.9, 9.9)
        self._near_obstacle_diag: deque[dict[str, Any]] = deque(maxlen=16)
        self._near_diag_last_t: float = -math.inf
        self._near_eye_since: float | None = None
        self._near_defer_pivot = False
        self._self_hand_culled_pts: int = 0
        self._self_hand_culled_frames: int = 0
        self._self_hand_capsules_n: int = 0
        self._self_occlusion_filtered_frames: int = 0
        self._self_whip_frames: int = 0
        self._self_whip_since: float | None = None
        self._self_side_whip_frames: int = 0
        self._self_side_whip_since: float | None = None
        self._floor_safe: tuple[bool, int, int, bool] = (False, 0, 0, False)
        self._stereo_pts_snap: tuple[float, np.ndarray, tuple[float, float, float, int, int]] | None = None
        self._person_bboxes_fn: Callable[[], list[tuple[float, float, float, float]]] | None = getattr(self, "_person_bboxes_fn", None)
        self._players_provider: Callable[[], dict[str, Any]] | None = getattr(self, "_players_provider", None)
        self._awaiting_walk_start_fn: Callable[[], bool] | None = getattr(self, "_awaiting_walk_start_fn", None)
        self._push_stall_origin: tuple[float, float] | None = None
        self._push_stall_s: float = 0.0
        self._push_stall_prev_t: float = -math.inf
        self._push_bump_cd_until: float = -math.inf
        self._find_goal: dict[str, Any] | None = None
        self._follow_goal: dict[str, Any] | None = None
        self._som_marks: dict[str, dict[str, Any]] = {}
        self._mirror_planes_snap: tuple[dict[str, Any], ...] = ()
        self._mirror_pts_clipped: int = 0
        self._mirror_kf_feats_suppressed: int = 0
        self._mirror_wall_cells: int = 0
        self._mirror_erased_cells: int = 0
        self._last_emitted_blocked: str | None = None
        self._explore_done_emitted_gen: int = -1
        self._blind_exit_origin: tuple[float, float] | None = None
        self._blind_exit_since = -math.inf
        self._blind_exit_scan_since = -math.inf
        self._blind_exit_used = False
        self._blind_exit_done_at = -math.inf
        self._blind_exit_done_updates = -1
        self._blind_exit_done_kf = -1
        self._obs_esc_origin: tuple[float, float] | None = None
        self._obs_esc_since = -math.inf
        self._obs_esc_scan_since = -math.inf
        self._obs_esc_dir = 1.0
        self._obs_esc_req_at = 0.0
        self._obs_esc_used = False
        self._obs_esc_done_at = -math.inf
        self._obs_esc_done_updates = -1
        self._obs_esc_done_kf = -1
        self._avoid_stopped = False
        self._avoid_waiting_near = False
        self._avoid_pivot_sign = 1.0
        self._avoid_pivot_locked = False
        self._avoid_pivot_since = -math.inf
        self._avoid_pivot_used = False
        self._avoid_clear_until = -math.inf
        self._avoid_clear_dir = 0.0
        self._avoid_clear_xy: tuple[float, float] | None = None
        self._avoid_osc_times: deque[float] = deque(maxlen=6)
        self._avoid_osc_xy: tuple[float, float] | None = None
        self._avoid_osc_cooldown_until = -math.inf
        self._avoid_bias_ema = 0.0
        self._avoid_reset_gen = 0
        self._avoid_seen_gen = 0
        # 解耦双目：交接槽（maxsize=1，满则丢最新，绝不阻塞位姿线程）。
        self._stereo_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)
        # 帧序号（仅用于日志/调试）与关键帧编号。解耦线程与位姿线程共享这些计数器，所以取号要在
        # _state_lock 下（否则两边都能分到同一个 kf_id）。
        self._stereo_seq = 0
        self._policy_undo_seq: int | None = None
        # 交接槽计数（见 _offer_stereo）：kf = 关键帧没送进去（已撤销策略，下一拍重判）；
        # frame = 普通帧让路给槽里的关键帧；replaced = 槽里的旧普通帧被新帧顶掉；
        # busy = LAS2 子进程还在编译/上一帧没回来（StereoBusy）——丢帧，但不记错误。
        self._stereo_drops = {"kf": 0, "frame": 0, "replaced": 0, "busy": 0}
        # 上一次 las2 子进程在**运行期**崩过：子进程是会话级的，重建只会再崩一次，
        # 所以本会话直接走 SGBM，下次 start()（_reset 复位）或手动触发 relaunch_las2() 再切回。
        # 载入失败不进这里 —— 它本来就在 _make_matcher 里退回 SGBM，不需要额外的会话级标记。
        self._stereo_degraded = False
        # 用户手动触发「重新拉起 LAS2」时的热切状态：编译/载入期间继续跑 SGBM 不停机，
        # 待对应预热代号（_las2_relaunch_warm_gen）走到 ready/eager 且子进程存活后再热切回 LAS2。
        self._las2_relaunch_pending = False
        self._las2_relaunch_warm_gen: int | None = None
        self._matcher_reload_seq = 0
        self._last_stereo_shape: tuple[int, int] | None = None
        self._last_stereo_fx: float | None = None
        self._kf_next_id = 0
        #: 最近一个**已入队**的关键帧号（-1 = 还没有）。trail 挂它。
        self._last_committed_kf = -1
        self._pending: list[tuple[str, Any]] = []
        self._keyframes = 0
        self._kf_refreshed = 0
        # 位姿冻结（OSC 静默 > osc_zoh_max_s）期间落盘的关键帧数。见 _pose_gap_s 的文档串：
        # 这些帧的画面在变、位姿不变 ⇒ 同一个点会被叠上多份点云，且离线看不出差别。
        self._kf_frozen = 0
        self._kf_fast_turn = 0
        self._kf_airborne_skipped = 0
        self._kf_extreme_pose_skipped = 0
        self._extreme_pose_reason: str | None = None
        self._hmd_standing_ref: np.ndarray | None = None
        self._hmd_offset_steady_pos: np.ndarray | None = None
        self._hmd_offset_steady_since: float = -math.inf
        self._kf_lr_mismatch_skipped = 0
        self._kf_frozen_frame_skipped = 0
        self._last_kf_stereo_fp: tuple[tuple[int, int], int, int] | None = None
        self._kf_dashboard_skipped = 0
        self._dashboard_visible = False
        self.dashboard_auto_close.reset()
        self._ft_used = 0
        self._ft_fallback = 0
        self._vert_grounded: bool | None = None
        self._vert_grounded_at = -math.inf
        self._vert_vy = 0.0
        self._vert_vy_at = -math.inf
        self._last_grounded_xy: tuple[float, float] | None = None
        self._last_grounded_fwd: tuple[float, float] | None = None
        self._ungrounded_since: float | None = None
        self._fall_min_vy = 0.0
        self._fall_active = False
        self._fall_pre_xy: tuple[float, float] | None = None
        self._fall_pre_fwd: tuple[float, float] | None = None
        self._fall_hazards_count = 0
        self._respawn_reloc_pending = False
        self._respawn_reloc_failed = False
        self._respawn_reloc_since = -math.inf
        self._respawn_reloc_resume_explore = False
        self._reloc_probes = 0
        self._reloc_fail_dist0 = 0.0
        self._reloc_fail_probes_after_move = 0
        self._reloc_fail_manual_dragged = False
        self._respawn_count = 0
        self._last_respawn: dict[str, Any] | None = None
        # 落盘的关键帧里**位置不重复**的那些（追踪米下与上一帧同点即视为重复）。
        # 为什么必须外显：`kf_max_age_s` 让原地不动也每 3 s 补一帧，于是**长停顿的会话**
        # 会把同一地点反复计成独立关键帧。实测 20260929_045615 的 3014 帧里 1250 帧
        # （41.5%）`T_dr` 冻结在同一点。它同时污染两件事——离线仿射/相似拟合把同一位置
        # 放大上千倍权重（按位置去重后该场尺度从 −9.91% 变到 −5.09%，其余场动 ≤0.01pp），
        # 以及位姿图里那串补帧边的 σ（path=0 ⇒ σ 取最小）。**只在建图线程写。**
        self._kf_unique = 0
        self._kf_last_xy: np.ndarray | None = None
        self._last_mapped_kf: tuple[int, np.ndarray] | None = None
        self._kf_policy: KeyframePolicy | None = None
        self._map_updates = 0
        self._map_published_kf = -1
        self._map_observation: _MapObservation | None = None
        self._map_publish_latency_s: float | None = None
        self._map_accelerated = 0
        # 2026-10-29：节流**自适应**的两个观测（只在建图线程写）。
        # 记住上一轮醒来时队列里还剩多少帧没吃；>0 = 建图跟不上采集。
        # 见 _mapping_loop 里 wait 的算法：有积压时不再死等 map_min_interval_s。
        self._map_backlog_seen = 0        # 上一轮处理完时队列里还剩的 kf 数（>0 = 采集快于建图）
        self._map_throttle_skips = 0      # 累计跳过节流的次数（诊断：节流是否真在拖后腿）
        self._map_ms: float | None = None
        # 上一次建图的阶段耗时（ms）：rasterize / build / plan / ... 面板与诊断用。
        self._map_segments: dict[str, float] = {}
        self._stereo_ms: float | None = None
        # 解耦双目每帧分段（ms，墙钟 + 本线程 CPU）：只给诊断用，见 _stage_summary。
        self._stereo_stages: deque[dict[str, float]] = deque(maxlen=64)
        self._matcher: Any = None
        # 节拍器的实测遥测：声明值旁边必须并排给实测值（见 RateMeter 的教训）。
        # pose / control / stereo / trail 各一份，None 表示那一路还没起过。
        self._pacer_telemetry: dict[str, Any] = {}
        # 实测频率（与配置值并排报，见 RateMeter）。`_rate_pose` 记的是感知循环的
        # **节拍**，它是另外两个的上游：双目门被量化在它上面，关键帧又只能跟着双目走。
        self._rate_pose = RateMeter(int(self.cfg.pose_hz * 4))
        self._rate_stereo = RateMeter(64)
        self._rate_kf = RateMeter(64)
        self._sensor_info: dict[str, Any] | None = None
        self._baseline_check: dict[str, Any] | None = None
        self._errors: list[str] = []
        # 一个位姿周期里 HMD yaw 变化超过调度器转速上限能解释的量 = 有人在我们之外转了 play space
        # （SteamVR/VRChat 重置朝向、传送）。航位推算会从那一刻起朝错方向积分，必须留痕。
        self._yaw_jumps: list[dict[str, Any]] = []
        # 每会话单调递增的 HMD yaw_jump 因果序号：随关键帧在采集拍捕获，供建图线程在
        # loops.add_keyframe 前幂等/抗 StereoBusy 地调用 break_segment()（仅建图线程写 _last_applied_jump_seq）。
        self._yaw_jump_seq = 0
        self._last_applied_jump_seq = 0
        self._moving = False
        self._last_sent_forward = False
        self._drive_block: str | None = "not_started"
        self._last_step: dict[str, Any] = {}
        self._started_at: float | None = None
        # 记忆位姿表：k → (T_dr, osc 路程, 相对启动秒)。T_map 在整表写时现取（回环会改）。
        self._mem_rows: dict[int, tuple[np.ndarray, float, float]] = {}
        self._mem_flushed_at = -math.inf
        # 覆盖可视化快照（mapping 线程整 dict 原子替换，HTTP 线程只读引用）+ 惰性 PNG 编码缓存。
        self._cov: dict[str, Any] | None = None
        self._cov_at = -math.inf
        self._cov_hist: deque = deque(maxlen=c.cov_hist_len)
        self._cov_png: tuple[int, str | None] | None = None
        # 高度分带/表面层快照（mapping 线程在 _nav_lock 内随 session.apply 原子发布，HTTP 线程只读引用）。
        self._band_snap: dict[str, Any] | None = None
        self._layer_snap: dict[str, Any] | None = None
        self._layer_snap_at = -math.inf
        self._layer_view_at = -math.inf
        self._last_trail_pt: tuple[int, float, float] | None = None
        # 多模态标注俯视图与编号大前沿快照（mapping 线程发布，HTTP 线程只读引用，绝不碰活 mapper）。
        self._walked_snap: tuple[np.ndarray, ...] = ()
        self._kf_poses_snap: dict[int, tuple[float, float, float]] = {}
        self._thumb_kfs: set[int] = set()
        self._thumb_kfs_snap: frozenset[int] = frozenset()
        self._frontier_bl_snap: tuple[tuple[float, float], ...] = ()
        self._frontier_choices: dict[str, dict[str, Any]] = {}
        self._frontier_rev: int = 0
        self._zone_choices: dict[str, dict[str, Any]] = {}
        self._zone_rev: int = 0
        # 跨会话地点检索（P0）：tracker 在 start() 里创建，后台查询线程消费，不阻塞建图线程。
        self._xs: XSessionTracker | None = None
        self._xs_reason = "not_started"
        self._xs_q: queue.Queue[Any] | None = None
        self._xs_eof: threading.Event | None = None
        self._xs_stop: threading.Event | None = None
        self._xs_thread: threading.Thread | None = None
        self._xs_worker_target: XSessionTracker | None = None
        self._xs_confirmed: list[dict[str, Any]] = []
        self._xs_dropped = 0
        # 世界先验消费（P0.3b）：constraints 喂给 consumer，由它在线估 gauge 后注入。
        self._prior: PriorConsumer | None = None
        # 会话末自动采纳（P0.3b）：write_back 成功后后台线程跑 align_into_auto。
        with self._state_lock:
            self._align_out: dict | None = None
            self._align_thread: threading.Thread | None = None
        # 在线增量 3D 语义 OBB 建图（零 GPU 显存，异步云端 VLM）。
        with self._state_lock:
            self._semantic: IncrementalSemanticMap | None = None
            self._semantic_vlm: SemanticVlmWorker | None = None
            self._semantic_reason = "not_started"
            self._semantic_saved_at = -math.inf
            self._semantic_saved_rev = -1
            self._semantic_save_path_str: str | None = None
            self._semantic_last_hazards: tuple[Any, ...] | None = None
            self._semantic_last_status: dict[str, Any] | None = None
            self._semantic_reproj_busy = False
            self._semantic_reproj_thread: threading.Thread | None = None
            self._semantic_save_busy = False
            self._semantic_save_thread: threading.Thread | None = None
        self._semantic_dark_skipped = 0
        self._active_landmark: dict[str, Any] | None = None
        self._route_look_at: dict[str, Any] | None = None
        self._landmark_fallback_tried = False
        self._last_yaw_rate_dps = 0.0
        self._semantic_loop_at = -math.inf
        self._semantic_carve_seq = 0
        self._semantic_pose_dirty = False
        self._semantic_moved_accum_m = 0.0

    # ---- 生命周期 ----
    @property
    def life_lock(self) -> threading.RLock:
        """暴露生命周期锁供服务层串行化 ``world_model_set_world`` 与启停/缩放重开。"""
        return self._life_lock

    def _has_alive_threads(self) -> bool:
        with self._state_lock:
            threads = list(self._threads)
        return any(t.is_alive() for t in threads)

    def _is_stale(self, gen: int, stop_ev: threading.Event) -> bool:
        return stop_ev.is_set() or gen != self._gen

    @property
    def running(self) -> bool:
        return self._has_alive_threads()

    def vision_sample(self) -> tuple[float, np.ndarray, tuple[float, float]] | None:
        """只交付本次会话中已校验的可见左眼帧。"""
        with self._state_lock:
            return None if self._dashboard_visible or self._stop.is_set() else self._vision_sample

    def wander_block_reason(self) -> str | None:
        """本地漫游只读取近障结果，不调用会与自主目标互斥的驾驶入口。"""
        if self._stop.is_set() or not self.running:
            return "stereo_unavailable"
        with self._state_lock:
            at, near = self._stereo_at, self._near
            if self._dashboard_visible or at is None or not 0 <= self._clock() - at <= self.cfg.stereo_stale_s:
                return "stereo_unavailable"
            return "stereo_obstacle" if near else None

    def start(self, record: bool = False, record_images: bool = False,
              semantic: bool | None = None) -> dict[str, Any]:
        """``record=True``：把这次会话的原始输入录到 ``record_root/<时间>/``（默认不录）。
        ``record_images=True``：录制时另存关键帧左右原图（只在 ``record`` 时生效）。
        ``semantic``：可选覆写本场会话是否启用在线增量 3D 语义 VLM 建图（``None`` 沿用配置）。"""
        with self._life_lock:
            return self._start(record, record_images, semantic)

    def _start(self, record: bool, record_images: bool, semantic: bool | None = None) -> dict[str, Any]:
        with self._state_lock:
            still_alive = [t for t in self._threads if t.is_alive()]
            self._threads = still_alive
        if still_alive:
            names = [t.name for t in still_alive]
            if self._stop.is_set():
                self._fail("start", RuntimeError(
                    f"previous session threads still alive: {', '.join(names)}"))
                return {**self.status(), "ok": False, "started": False,
                        "reason": "previous_session_threads_alive", "still_alive": names}
            return {**self.status(), "ok": False, "started": False,
                    "reason": "already_running", "still_alive": names}
        if self._finalize_pending:
            # 上次 stop() 因建图线程未退出跳过了收尾；此刻所有旧线程均已退出，先补齐收尾再开新会话。
            self._finalize_stopped_session()
            self._finalize_pending = False
        # 先递增代号并分配全新的每会话事件对象，再 _reset()；绝不清空旧会话的 stop_ev。
        with self._state_lock:
            self._gen += 1
            gen = self._gen
            stop_ev = threading.Event()
            map_ev = threading.Event()
            self._stop = stop_ev
            self._map_event = map_ev
        self._start_args = {"record": bool(record), "record_images": bool(record_images),
                            "semantic": None if semantic is None else bool(semantic)}
        try:
            avatar = dict(self._avatar_snapshot() or {})
        except Exception as exc:  # noqa: BLE001 - 快照拿不到不能挡住导航/录制，按不缩放走
            avatar = {"error": f"{type(exc).__name__}: {exc}"}
        self._apply_avatar_scale(avatar)
        self._reset()
        stereo_q: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._stereo_q = stereo_q
        self._started_at = self._clock()
        self.recorder = None
        if record:
            if self._record_root is None:
                self._fail("recorder", RuntimeError("record_root_not_configured"))
            else:
                try:
                    self.recorder = SessionRecorder(
                        self._record_root / time.strftime("%Y%m%d_%H%M%S"), self.cfg.record_max_mb * 1e6,
                        # clock_domain 必须落盘：started_clock 是**绝对读数**，只有知道它来自
                        # 哪个时钟，离线分析才能判断能否与自己算出的时刻相减。2026-10-24 之前
                        # 是 monotonic，之后是 perf_counter —— 没这个字段就分不清新旧录制。
                        {"config": asdict(self.cfg), "started_wall": time.time(),
                         "record_img_max_w": int(self.cfg.record_img_max_w),
                         "started_clock": self._started_at,
                         "clock_domain": self._clock_domain_name(),
                         "record_images": bool(record_images), "avatar": avatar,
                         "avatar_scale": self._avatar_scale},
                        images=record_images)
                except (OSError, TypeError) as exc:
                    self._fail("recorder", exc)
        self._mem_rows = {}
        self._mem_flushed_at = -math.inf
        self._begin_memory()
        self._begin_xsession()
        self._begin_semantic(semantic)
        loops: list[tuple[str, Callable[..., Any], tuple[Any, ...]]] = [
            ("perception", self._perception_loop, (gen, stop_ev, stereo_q, map_ev)),
            ("mapping", self._mapping_loop, (gen, stop_ev, map_ev)),
            ("control", self._control_loop, (gen, stop_ev)),
            ("scale", self._scale_loop, (gen, stop_ev)),
        ]
        if self.cfg.decoupled:
            # 双目解耦线程：位姿线程只交接采集帧，重活在这里做。
            loops.insert(1, ("stereo", self._stereo_worker_loop, (gen, stop_ev, stereo_q, map_ev)))
        threads = [threading.Thread(target=fn, args=args, name=f"navmesh-{name}", daemon=True)
                   for name, fn, args in loops]
        with self._state_lock:
            self._threads = threads
        for t in threads:
            t.start()
        _prewarm_scipy_sparse_async()
        return self.status()

    def _apply_avatar_scale(self, avatar: dict[str, Any]) -> None:
        """会话开头定一次 world_scale。中途缩放改不了已建的图 ⇒ ``_watch_avatar_scale`` 重开会话。"""
        user = self._cfg_user if self.cfg is self._cfg_eff else self.cfg
        factor, source = avatar_scale_factor(avatar, user.avatar_ref_eye_height_m)
        mp = user.mapper
        # 仅在在线获取到真实眼高（非 ScaleFactor / none）且用户未显式覆写 cam_h 参数时生效：
        # 1) 以 ref_eye_m / base_world_scale 锚定 cam_h_default（与追踪米对齐，~1.666 m）；
        # 2) 收紧 cam_h_band 上界至 ref_track + 0.15 m（保留下蹲低值，防止下沉水池/坑洼把 cam_h 拉到 2.0+ m
        #    导致平地触发 near_obstacle / avoid_slow）；
        # 3) 在线 cam_h_freeze_n 压至 32（MapperConfig 默认 120 不动，确保离线 mapping_gate 零漂移），
        #    避免 100+ 帧时触发 7–9 s 全量重投尖峰。
        if (source in ("EyeHeightAsMeters", "/avatar/eyeheight")
                and user.avatar_ref_eye_height_m > 0.0 and user.world_scale > 0.0):
            ref_track = float(user.avatar_ref_eye_height_m) / float(user.world_scale)
            def_mp = MapperConfig()
            mp_upd: dict[str, Any] = {}
            band_lo, band_hi = float(mp.cam_h_band[0]), float(mp.cam_h_band[1])
            if mp.cam_h_band == def_mp.cam_h_band:
                band_hi = max(band_lo + 0.10, min(band_hi, round(ref_track + 0.15, 4)))
                mp_upd["cam_h_band"] = (band_lo, band_hi)
            if mp.cam_h_default == def_mp.cam_h_default:
                mp_upd["cam_h_default"] = round(min(band_hi, max(band_lo, ref_track)), 4)
            if mp.cam_h_freeze_n == def_mp.cam_h_freeze_n:
                mp_upd["cam_h_freeze_n"] = 32
            if mp_upd:
                mp = replace(mp, **mp_upd)
        lp = user.loop
        def_lp = LoopConfig()
        lp_upd: dict[str, Any] = {}
        # 在线回环早停与短冷却（LoopConfig 默认 0/0.0 不动，确保离线 mapping_gate 零漂移）：
        # s6 实录（122 m）实测 max_accept_per_kf=2, loop_cooldown_m=0.8 可消掉连发冗余回环
        # （k=251..255 连环闭合 k=137），位姿中位仅差 0.8 cm / 最大 3.4 cm，减少反复 lp=True 重栅格化。
        if lp.max_accept_per_kf == def_lp.max_accept_per_kf:
            lp_upd["max_accept_per_kf"] = 2
        if lp.loop_cooldown_m == def_lp.loop_cooldown_m:
            lp_upd["loop_cooldown_m"] = 0.8
        if lp_upd:
            lp = replace(lp, **lp_upd)
        if factor == 1.0 and mp is user.mapper and lp is user.loop:
            eff = user
        else:
            eff = replace(user, world_scale=user.world_scale * factor, mapper=mp, loop=lp)
        self._cfg_user, self._cfg_eff, self.cfg = user, eff, eff
        self._scale_view = self._scale_pending = None
        self._avatar_scale = {"factor": round(factor, 4), "source": source,
                              "base_world_scale": user.world_scale, "world_scale": eff.world_scale}

    def _avatar_scale_status(self) -> dict[str, Any] | None:
        """status() 用：只读缩放线程最近一次的结果（快照可能走 HTTP，不在 status 路径上现取）。"""
        if self._avatar_scale is None:
            return None
        return {**(self._scale_view or self._avatar_scale), "restarts": list(self._rescales[-5:])}

    def _read_avatar_scale(self) -> dict[str, Any] | None:
        info = self._avatar_scale
        if info is None or info["source"] == "disabled":
            return info
        try:
            now, src = avatar_scale_factor(dict(self._avatar_snapshot() or {}), self.cfg.avatar_ref_eye_height_m)
        except Exception:  # noqa: BLE001 - 只是状态读数
            return info
        # 会话中改了缩放：地图仍按开头的 world_scale，DR 与几何从此差 now/factor 倍，要重开会话。
        changed = src != "none" and abs(now / info["factor"] - 1.0) > _RESCALE_TOL
        return {**info, "current_factor": round(now, 4), "current_source": src, "changed": changed}

    def _scale_loop(self, gen: int | None = None, stop_ev: threading.Event | None = None) -> None:
        with self._state_lock:
            if gen is None:
                gen = self._gen
            if stop_ev is None:
                stop_ev = self._stop
        while not self._is_stale(gen, stop_ev):
            try:
                self._watch_avatar_scale(self._clock(), gen=gen, stop_ev=stop_ev)
            except Exception as exc:  # noqa: BLE001 - 缩放监视坏了导航照常
                self._fail_if_current("avatar_scale", exc, gen, stop_ev)
            stop_ev.wait(_RESCALE_CHECK_S)

    def _watch_avatar_scale(self, tick: float, gen: int | None = None,
                            stop_ev: threading.Event | None = None) -> None:
        """缩放线程每秒查一次；偏离开头读数 >1% 且稳住 2 s ⇒ 另起线程 stop()+start() 重开。

        不能在本线程里直接 stop()（它要 join 本线程）。重开后旧会话照常收尾
        （录制关闭、记忆落盘 complete），新会话按新眼高定 world_scale。"""
        if self._rescaling:
            return
        st = self._read_avatar_scale()
        if gen is not None and stop_ev is not None and self._is_stale(gen, stop_ev):
            return
        self._scale_view = st
        if not st or not st.get("changed"):
            self._scale_pending = None
            return
        cur, p = float(st["current_factor"]), self._scale_pending
        if p is None or abs(cur / p[1] - 1.0) > 0.005:
            self._scale_pending = (tick, cur)
            return
        if tick - p[0] >= _RESCALE_SETTLE_S:
            if gen is not None and stop_ev is not None and self._is_stale(gen, stop_ev):
                return
            self._rescaling = True
            threading.Thread(target=self._rescale_restart, args=(st, gen),
                             name="navmesh-rescale", daemon=True).start()

    def _rescale_restart(self, st: dict[str, Any], gen: int | None = None) -> None:
        owned = gen is None
        try:
            with self._life_lock:
                if gen is not None and gen != self._gen:
                    return
                owned = True
                if self._stop.is_set() or not self.running:      # 期间用户已经停了：不替他开
                    return
                args = dict(self._start_args)
                stop_res = self.stop()
                if (isinstance(stop_res, dict) and stop_res.get("still_alive")) or self._has_alive_threads():
                    names = list(stop_res.get("still_alive") or []) if isinstance(stop_res, dict) else []
                    self._fail("avatar_rescale", RuntimeError(
                        f"stop timed out; threads still alive: {', '.join(names)}"))
                    return
                start_res = self.start(**args)
                if isinstance(start_res, dict) and start_res.get("ok") is False:
                    return
                self._rescales = (self._rescales + [{
                    "wall": round(time.time(), 1), "from_factor": st["factor"],
                    "to_factor": (self._avatar_scale or {}).get("factor"),
                    "world_scale": self.cfg.world_scale}])[-20:]
        except Exception as exc:  # noqa: BLE001 - 重开失败要留痕
            if owned:
                self._fail("avatar_rescale", exc)
        finally:
            if owned:
                self._rescaling = False

    def recover_tracking(self, *, mode: str = "auto", reason: str = "manual") -> dict[str, Any]:
        """从丢追/重定位失败状态恢复追踪（绝不永久锁死会话）。

        * ``mode="relocalize"``：清空失败锁与 HMD 房间参考，重新进入 14 s 主动原地扫视重定位；
        * ``mode="restart_session"``（或 ``mode="auto"`` 且已重定位失败）：完整归档当前会话到
          ``navmesh_memory`` 后立刻在当前安全位置开启新定位段，不污染旧地图也不丢失历史记忆。
        """
        m = str(mode or "auto").strip().lower()
        why = str(reason or "manual").strip()[:64] or "manual"
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running", "mode": m}
        est = self._est()
        with self._state_lock:
            reloc_pending = bool(self._respawn_reloc_pending)
            reloc_failed = bool(self._respawn_reloc_failed)
            gen = self._gen
            has_map = bool(self.loops is not None and len(self.mapper) > 0)
        if m == "relocalize":
            if not has_map:
                m = "restart_session"
            else:
                now = self._clock()
                with self._state_lock:
                    self._respawn_reloc_pending = True
                    self._respawn_reloc_failed = False
                    self._respawn_reloc_since = now
                    self._reloc_probes = 0
                    self._reloc_fail_probes_after_move = 0
                    self._reloc_fail_manual_dragged = False
                    self._hmd_standing_ref = None
                    self._hmd_offset_steady_pos = None
                    self._hmd_offset_steady_since = -math.inf
                    self._last_respawn = {
                        **(self._last_respawn or {}),
                        "state": "relocalizing",
                        "recover_reason": why,
                    }
                self._drive_block = None
                self._emit_nav_event("tracking_recovery_started", {"mode": "relocalize", "reason": why})
                return {"ok": True, "mode": "relocalize", "reason": why, "recovering": False}

        if m == "auto":
            if est.get("state") == "localized" and not reloc_pending and not reloc_failed:
                with self._state_lock:
                    self._hmd_standing_ref = None
                    self._hmd_offset_steady_pos = None
                    self._hmd_offset_steady_since = -math.inf
                return {"ok": True, "mode": "already_localized", "reason": why, "recovering": False}
            m = "restart_session"

        if m in ("restart_session", "reanchor"):
            with self._state_lock:
                if self._recovering:
                    return {"ok": True, "mode": "restart_session", "reason": "already_recovering", "recovering": True}
                self._recovering = True
            threading.Thread(
                target=self._recover_restart,
                args=(why, gen),
                name="navmesh-recover",
                daemon=True,
            ).start()
            return {"ok": True, "mode": "restart_session", "reason": why, "recovering": True}

        return {"ok": False, "reason": f"invalid_recover_mode:{m}", "mode": m}

    def _recover_restart(self, reason: str, gen: int | None = None) -> None:
        """在独立线程里安全停止并归档丢追会话，随后以相同启动参数在当前位置立即重建定位段。"""
        owned = gen is None
        try:
            with self._life_lock:
                if gen is not None and gen != self._gen:
                    return
                owned = True
                if self._stop.is_set() or not self.running:
                    return
                args = dict(self._start_args)
                stop_res = self.stop()
                if (isinstance(stop_res, dict) and stop_res.get("still_alive")) or self._has_alive_threads():
                    names = list(stop_res.get("still_alive") or []) if isinstance(stop_res, dict) else []
                    self._fail("tracking_recover", RuntimeError(
                        f"stop timed out; threads still alive: {', '.join(names)}"))
                    return
                start_res = self.start(**args)
                if isinstance(start_res, dict) and start_res.get("ok") is False:
                    return
                self._emit_nav_event("tracking_recovered", {"mode": "restart_session", "reason": reason})
        except Exception as exc:  # noqa: BLE001
            if owned:
                self._fail("tracking_recover", exc)
        finally:
            if owned:
                self._recovering = False

    def stop(self, timeout_s: float = 2.0) -> dict[str, Any]:
        with self._life_lock:
            return self._stop_session(timeout_s)

    def _finalize_stopped_session(self) -> None:
        """建图线程确认退出后的收尾：补写未映射录制积压、关录制、收语义/记忆/跨会话索引。"""
        # 停止前把 _pending 里剩下的关键帧写进录制（不过图、不进回环）：建图线程停在两帧之间时
        # 会把没处理的放回 _pending（见 _mapping_loop）。只写 kf/*.npz + events 行（``unmapped``），
        # 停止不再被积压拖几十秒，录制也不再在积压起点断掉。
        rec = self.recorder
        if rec is not None:
            with self._state_lock:
                pending, self._pending = self._pending, []
            try:
                for kind, item in pending:
                    if kind == "kf":
                        k, pts, T, dist, feat, t_kf, refresh, thumb, imgs = item[:9]
                        fast_turn = bool(item[10]) if len(item) > 10 else False
                        rot_src = str(item[11]) if len(item) > 11 else "hmd"
                        pose_trust = item[12] if len(item) > 12 else None
                        img_age_s = _finite_float_or_none(item[14]) if len(item) > 14 else None
                        ft_ts = _finite_float_or_none(item[15]) if len(item) > 15 else None
                        # T_map 没进位姿图：按最后一个入图关键帧的修正量平移（与逐帧 trail 同口径）。
                        T_map = T if self.loops is None else self.loops.correct(T)
                        rec.keyframe(k, pts, T, T_map, dist, feat, images=imgs, copy_images=False)
                        _gap, _frozen = self._pose_trust(t_kf) if pose_trust is None else pose_trust
                        rec.line("events", {"kind": "kf", "k": k, "t": t_kf, "dist_m": dist,
                                            "loops": [], "refresh": refresh, "done_t": None,
                                            # 原因码（饱和文档 §六·2）：这条路径 = 会话停止时还在 _pending
                                            # 队列里没被建图线程吃掉 ⇒ backlog（积压）。旧录制是 bool true，
                                            # 读侧 `not e.get("unmapped")` 对字符串同样成立，向后兼容。
                                            "unmapped": "backlog",
                                            "img_w": (int(rec.img_max_w) if rec.images else 0),
                                            "pose_gap_s": None if _gap is None else round(_gap, 3),
                                            "pose_frozen": _frozen,
                                            "fast_turn": bool(fast_turn),
                                            "rot_src": str(rot_src),
                                            "img_age_s": None if img_age_s is None else round(img_age_s, 4),
                                            "ft_ts": None if ft_ts is None else round(ft_ts, 4)})
                    elif kind == "trail":
                        k, T_dr, dist, t_tr = item
                        rec.line("events", {"kind": "trail", "k": k, "t": t_tr, "dist_m": dist, "T_dr": T_dr})
                rec.flush()
            except Exception as exc:  # noqa: BLE001
                self._fail("record_flush", exc)
            try:
                rec.close(None if self.loops is None else self.loops.poses())
            except Exception as exc:  # noqa: BLE001
                self._fail("record_close", exc)
            # 终态统计进 meta.json（饱和文档 §六·1）：stereo_drops 此前只在 status() 内存里，
            # 从不落盘 —— 掉帧率只能靠回放猜。现在停止时定格写进 meta['final']。
            try:
                rec.write_meta_tail({
                    "stereo_drops": dict(self._stereo_drops),
                    "keyframes": int(self._keyframes),
                    "kf_frozen": int(self._kf_frozen),
                    "kf_fast_turn": int(self._kf_fast_turn),
                    "kf_airborne_skipped": int(self._kf_airborne_skipped),
                    "kf_extreme_pose_skipped": int(self._kf_extreme_pose_skipped),
                    "kf_lr_mismatch_skipped": int(self._kf_lr_mismatch_skipped),
                    "kf_frozen_frame_skipped": int(self._kf_frozen_frame_skipped),
                    "kf_dashboard_skipped": int(self._kf_dashboard_skipped),
                    "kf_unique": int(self._kf_unique),
                    "kf_refreshed": int(self._kf_refreshed),
                    "map_updates": int(self._map_updates),
                    "map_throttle_skips": int(self._map_throttle_skips),
                    "ft_used": int(self._ft_used),
                    "ft_fallback": int(self._ft_fallback),
                    # 回环覆盖（2026-10-29）：末段未锚定路程。060258 实测 423 m / 48%
                    # —— 那段只有纯航位推算，漂移 5–19 m。导出/导航据此判断哪些区域不可信。
                    "loop_coverage": (None if self._loop_status is None else
                                      {kk: self._loop_status.get(kk) for kk in
                                       ("anchored_kf", "uncovered_m", "uncovered_frac",
                                        "uncovered_since_kf")}),
                    "recorder": {"keyframes": int(rec.keyframes), "dropped": int(rec.dropped),
                                 "mb": round(rec.bytes / 1e6, 1), "stopped": rec.stopped},
                    "stopped_wall": time.time(),
                })
            except Exception as exc:  # noqa: BLE001 - 统计落盘失败不能挡停止
                self._fail("meta_tail", exc)
        # 采纳线程要的 session_id **只有这里还取得到**：_end_memory 会把 _mem 置 None。
        # （2026-10-05 live 实测：线程里再读 self._mem 恒为 None ⇒ xsession_align 永远报
        # memory_gone，采纳从未真正跑过——旧测试直接调线程体，绕开了这个顺序。）
        mem = self._mem
        self._end_semantic()
        self._end_memory()
        self._end_xsession(None if mem is None else str(mem.session_id))

    def _stop_session(self, timeout_s: float) -> dict[str, Any]:
        # 入口立即递增代号并触发本会话 stop_ev/map_ev，不提前清空 self._threads。
        with self._state_lock:
            self._gen += 1
            stop_ev = self._stop
            map_ev = self._map_event
            threads = list(self._threads)
        stop_ev.set()
        map_ev.set()
        self._emit_nav_event("session_stopped")
        for t in threads:
            if t is not threading.current_thread():
                t.join(timeout=timeout_s)
        still_alive = [t for t in threads if t.is_alive()]
        with self._state_lock:
            self._threads = still_alive
        still_names = [t.name for t in still_alive]
        mapping_alive = any(t.name == "navmesh-mapping" for t in still_alive)
        perception_alive = any(t.name == "navmesh-perception" for t in still_alive)
        self._halt()
        if still_names:
            lock_wait = min(0.5, max(0.0, float(timeout_s)))
            if self._nav_lock.acquire(timeout=lock_wait):
                try:
                    self.session.cancel()
                finally:
                    self._nav_lock.release()
            self._fail("stop", RuntimeError(
                f"threads still alive after stop timeout: {', '.join(still_names)}"))
        else:
            with self._nav_lock:
                self.session.cancel()
        if mapping_alive:
            # join 超时：建图线程仍在跑（可能正在无锁读写 loops / _mem_rows / recorder /
            # _semantic / _xs）。跳过无锁收尾并保留存活线程，待其退出后由后续 stop()/start() 补齐。
            self._finalize_pending = True
            st = self.status()
            st["still_alive"] = still_names
            st["mapping_alive"] = True
            if perception_alive:
                st["perception_alive"] = True
            st["ok"] = False
            st["reason"] = "threads_still_alive"
            return st
        self._finalize_stopped_session()
        self._finalize_pending = False
        st = self.status()
        if still_names:
            st["still_alive"] = still_names
            st["mapping_alive"] = False
            if perception_alive:
                st["perception_alive"] = True
            st["ok"] = False
            st["reason"] = "threads_still_alive"
        return st

    def shutdown(self) -> None:
        """后端收工：关掉 LAS2 子进程（可重复调）并有界等待后台线程。``stop()`` 是**会话**停止，不碰它。

        为什么分开：子进程里那份已编译的模型是这里最贵的资产（冷编译 ~5 min），会话重开
        （缩放变化、手动停再启）要直接复用它；只有进程真的要退出时才值得付一次重启代价。
        ST-4：先调 ``close_las2()`` 竖闸门并关闭子进程，再有界等预热线程（否则 ``_poll_prewarm``
        会等满超时）；整体与存活 ``_align_threads`` 共享 ``_SHUTDOWN_BUDGET_S``（< ``service.py`` 的 3.0 s）。
        """
        deadline = time.monotonic() + _SHUTDOWN_BUDGET_S
        try:
            close_las2()
        except Exception as exc:  # noqa: BLE001 - 关闭失败只留痕，不能挡住退出
            self._fail("stereo_close", exc)
        try:
            stop_las2_aoti_build()
        except Exception as exc:  # noqa: BLE001 - 关闭失败只留痕，不能挡住退出
            self._fail("aoti_build_close", exc)
        try:
            prewarm_wait = min(_SHUTDOWN_PREWARM_MAX_S, max(0.0, deadline - time.monotonic()))
            wait_prewarm_thread(prewarm_wait)
        except Exception as exc:  # noqa: BLE001 - 关闭失败只留痕，不能挡住退出
            self._fail("stereo_close", exc)
        with self._state_lock:
            live = [t for t in getattr(self, "_align_threads", ()) if t.is_alive()]
            latest = getattr(self, "_align_thread", None)
            if latest is not None and latest.is_alive() and latest not in live:
                live.append(latest)
            self._align_threads = list(live)
        cur = threading.current_thread()
        for t in live:
            if t is cur or not t.is_alive():
                continue
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            try:
                t.join(timeout=rem)
            except Exception:  # noqa: BLE001 - 关闭路径尽力而为
                pass
        with self._state_lock:
            self._align_threads = [t for t in getattr(self, "_align_threads", ()) if t.is_alive()]

    # ---- 跨会话地点检索（P0）----
    def _begin_xsession(self) -> None:
        """世界索引装载在 tracker 的后台线程里做，查询/验证交由独立 ``navmesh-xsession-query`` 线程执行，
        避免在慢速硬盘上同步读历史 ``kf/*.npz`` 阻塞建图线程。依赖记忆会话（world_key + 目录）。"""
        self._xs = None
        self._xs_q = None
        self._xs_eof = None
        self._xs_stop = None
        self._xs_thread = None
        self._xs_worker_target = None
        self._xs_confirmed = []
        self._xs_dropped = 0
        mem = self._mem
        if mem is None:
            self._xs_reason = self._mem_reason or "memory_not_configured"
            return
        if not self.cfg.xsession.enabled:
            self._xs_reason = "disabled"
            return
        try:
            wdir = mem.dir.parent.parent          # <root>/<world>/sessions/<sid> → <root>/<world>
            xs = XSessionTracker(self.cfg.xsession, wdir, mem.session_id, session_dir=mem.dir,
                                 world_scale=self.cfg.world_scale)
            self._xs = xs
            self._xs_reason = ""
            self._start_xs_worker(xs)
        except Exception as exc:                  # noqa: BLE001 - 检索坏了导航照常
            self._xs, self._xs_reason = None, f"init_error:{type(exc).__name__}"
            self._fail("xsession", exc)
            return
        # 世界先验消费：约束（gauge 的原料）只能从 tracker 来 ⇒ 与 tracker 同生共死。
        # 位姿源：新帧 = mapper（回环修正后）；旧帧 = 索引快照（merged 优先，与其验证口径同源）。
        try:
            if self.cfg.prior.enabled:
                self._prior = PriorConsumer(
                    self.cfg.prior, wdir, world_scale=self.cfg.world_scale,
                    pose_of=self.mapper.pose, pose_of_old=self._xs.old_pose,
                    table_base=self._xs.table_base)
                self.session.prior = self._prior.overlay
        except Exception as exc:                  # noqa: BLE001 - 先验坏了导航照常
            self._prior = None
            self._fail("prior", exc)

    def _start_xs_worker(self, xs: XSessionTracker) -> None:
        """为 ``xs`` 启动单写者后台查询线程，把 ``on_keyframe`` 的磁盘读与验证移出建图线程。"""
        with self._state_lock:
            gen = self._gen
            stop_ev = self._stop
        xs_q: queue.Queue[Any] = queue.Queue(maxsize=256)
        xs_eof = threading.Event()
        xs_stop = threading.Event()
        th = threading.Thread(
            target=self._xs_worker_loop,
            args=(xs, xs_q, xs_eof, xs_stop, gen, stop_ev),
            name="navmesh-xsession-query",
            daemon=True,
        )
        with self._state_lock:
            self._xs_q = xs_q
            self._xs_eof = xs_eof
            self._xs_stop = xs_stop
            self._xs_thread = th
            self._xs_worker_target = xs
            self._xs_confirmed = []
            self._xs_dropped = 0
        th.start()

    def _xs_worker_loop(
        self,
        xs: XSessionTracker,
        xs_q: queue.Queue[Any],
        xs_eof: threading.Event,
        xs_stop: threading.Event,
        gen: int,
        stop_ev: threading.Event,
    ) -> None:
        while not xs_stop.is_set():
            try:
                item = xs_q.get(timeout=0.05 if (xs_eof.is_set() or stop_ev.is_set()) else 0.2)
            except queue.Empty:
                if xs_eof.is_set() or stop_ev.is_set():
                    break
                continue
            if item is None or xs_stop.is_set():
                break
            k, feat, dist_m, R_map, refresh = item
            try:
                confirmed = xs.on_keyframe(k, feat, dist_m, R_map, refresh)
            except Exception as exc:  # noqa: BLE001 - 检索出错禁用自身，不杀建图线程
                with self._state_lock:
                    if not self._is_stale(gen, stop_ev) and self._xs is xs:
                        self._fail_locked("xsession", exc)
                        self._xs = None
                return
            if confirmed:
                with self._state_lock:
                    if not self._is_stale(gen, stop_ev) and self._xs is xs and self._prior is not None:
                        self._xs_confirmed.extend(confirmed)

    def _stop_xs_worker(self, timeout_s: float = 5.0) -> bool:
        """在 ``write_back`` 前排空并等待跨会话查询线程退出；超时则置停止旗并返回 False 防止并发写 ``_words``。"""
        with self._state_lock:
            xs_q = self._xs_q
            xs_eof = self._xs_eof
            xs_stop = self._xs_stop
            xs_th = self._xs_thread
            self._xs_q = None
            self._xs_eof = None
            self._xs_stop = None
            self._xs_thread = None
            self._xs_worker_target = None
            self._xs_confirmed.clear()
        if xs_eof is not None:
            xs_eof.set()
        if xs_q is not None:
            try:
                xs_q.put_nowait(None)
            except queue.Full:
                pass
        if xs_th is None or xs_th is threading.current_thread():
            return True
        budget = max(0.0, float(timeout_s))
        drain_s = min(2.5, budget)
        xs_th.join(timeout=drain_s)
        if xs_th.is_alive():
            if xs_stop is not None:
                xs_stop.set()
            xs_th.join(timeout=max(0.0, budget - drain_s))
        return not xs_th.is_alive()

    # ---- 在线增量 3D 语义 OBB 建图 ----
    def _semantic_target_path(self) -> Path | None:
        if self._mem is not None:
            return Path(self._mem.dir) / "semantic_obbs.json"
        if self.recorder is not None:
            return Path(self.recorder.dir) / "semantic_obbs.json"
        return None

    @staticmethod
    def _semantic_hazard_fingerprint(sm: Any) -> tuple[Any, ...]:
        """读取硬危险与镜面防护几何指纹；无镜面时保持与纯硬危险完全一致的返回格式。"""
        base_fp: tuple[Any, ...] = ()
        fp_fn = getattr(sm, "hazard_fingerprint", None)
        if callable(fp_fn):
            fp = fp_fn()
            base_fp = fp if isinstance(fp, tuple) else tuple(fp)
        else:
            st_fn = getattr(sm, "status", None)
            if callable(st_fn):
                st = st_fn()
                if isinstance(st, dict):
                    cnt = int(st.get("hard_hazards") or 0)
                    base_fp = () if cnt <= 0 else (("hard_hazards_count", cnt),)
        mfp_fn = getattr(sm, "mirror_fingerprint", None)
        if callable(mfp_fn):
            try:
                mfp = mfp_fn()
                mfp_t = mfp if isinstance(mfp, tuple) else tuple(mfp)
                if mfp_t:
                    return base_fp + (("mirrors", mfp_t),)
            except Exception:  # noqa: BLE001
                pass
        return base_fp

    @staticmethod
    def _submit_semantic_vlm(
        worker: Any,
        ticket: Any,
        rgb: np.ndarray,
        pts: np.ndarray,
        intr: PinholeIntrinsics,
        sm: Any,
        *,
        on_committed: Callable[[dict[str, Any]], None],
        should_abort: Callable[[], bool],
        exclude_bboxes_norm: Sequence[tuple[float, float, float, float]] = (),
    ) -> bool:
        submit_fn = worker.submit
        kwargs: dict[str, Any] = {"on_committed": on_committed}
        try:
            params = inspect.signature(submit_fn).parameters
            has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            if "should_abort" in params or has_vk:
                kwargs["should_abort"] = should_abort
            if exclude_bboxes_norm and ("exclude_bboxes_norm" in params or has_vk):
                kwargs["exclude_bboxes_norm"] = tuple(exclude_bboxes_norm)
        except (TypeError, ValueError):
            pass
        return bool(submit_fn(ticket, rgb, pts, intr, sm, **kwargs))

    def _is_semantic_current(
        self,
        sm: Any,
        *,
        gen: int | None = None,
        sid: str | None = None,
        stop_ev: threading.Event | None = None,
    ) -> bool:
        if sm is None:
            return False
        with self._state_lock:
            if self._semantic is not sm:
                return False
            if gen is not None and self._gen != gen:
                return False
            if stop_ev is not None and stop_ev.is_set():
                return False
        # 在 _state_lock 外读取 _session_id（不获取 sm._lock，避免跨模块锁序反转）。
        cur_sid = getattr(sm, "_session_id", None)
        if cur_sid is None:
            cur_sid = getattr(sm, "session_id", None)
        if cur_sid is not None:
            cur_s = str(cur_sid)
            if cur_s.endswith("__closed"):
                return False
            if sid is not None and cur_s != str(sid):
                return False
        return True

    def _sync_semantic_hazards(
        self,
        sm: Any,
        *,
        force_if_any: bool = False,
        prev_fp: tuple[Any, ...] | None = None,
        init_is_change: bool = True,
        gen: int | None = None,
        sid: str | None = None,
        stop_ev: threading.Event | None = None,
    ) -> bool:
        """同步硬危险几何指纹快照；仅当指纹变化（或重投影后仍存在硬危险）时请求重建地图。"""
        if not self._is_semantic_current(sm, gen=gen, sid=sid, stop_ev=stop_ev):
            return False
        fp = self._semantic_hazard_fingerprint(sm)
        has_hazards = bool(fp)
        mp_fn = getattr(sm, "mirror_planes", None)
        mirrors_snap: tuple[dict[str, Any], ...] | None = None
        if callable(mp_fn):
            try:
                mirrors_snap = tuple(mp_fn() or ())
            except Exception:  # noqa: BLE001
                mirrors_snap = None
        with self._state_lock:
            if self._semantic is not sm:
                return False
            if gen is not None and self._gen != gen:
                return False
            if stop_ev is not None and stop_ev.is_set():
                return False
            if mirrors_snap is not None:
                self._mirror_planes_snap = mirrors_snap
            prev = self._semantic_last_hazards
            self._semantic_last_hazards = fp
            if prev is None:
                changed = has_hazards if init_is_change else False
            else:
                changed = (fp != prev)
            if prev_fp is not None and fp != prev_fp:
                changed = True
        if changed or (force_if_any and has_hazards):
            self._request_map_update()
            return True
        return False

    def _disable_semantic_if_current(self, gen: int, stop_ev: threading.Event, reason: str) -> None:
        with self._state_lock:
            if self._is_stale(gen, stop_ev):
                return
            sm, worker = self._semantic, self._semantic_vlm
            if sm is None and worker is None:
                return
            self._semantic = None
            self._semantic_vlm = None
            self._semantic_reason = reason
            self._semantic_last_hazards = None
            self._semantic_last_status = None
            self._mirror_planes_snap = ()
        if worker is not None:
            try:
                worker.shutdown(wait=False)
            except Exception as exc:  # noqa: BLE001
                self._fail_if_current("semantic_stop", exc, gen, stop_ev)
        if sm is not None:
            try:
                sm.close_session()
            except Exception as exc:  # noqa: BLE001
                self._fail_if_current("semantic_close", exc, gen, stop_ev)
        with self._state_lock:
            clear_stamper = (not self._is_stale(gen, stop_ev)) and self._semantic is None
        if clear_stamper:
            self.session.hazard_stamper = None

    def _begin_semantic(self, override: bool | None = None) -> None:
        with self._state_lock:
            gen = self._gen
            self._semantic = None
            self._semantic_reproj_busy = False
            self._semantic_save_busy = False
            self._semantic_vlm = None
            self._semantic_save_path_str = None
            self._semantic_saved_rev = -1
            self._semantic_last_hazards = None
            self._semantic_last_status = None
            self._mirror_planes_snap = ()
        self._semantic_dark_skipped = 0
        self._active_landmark = None
        self._route_look_at = None
        self._semantic_loop_at = -math.inf
        self._semantic_carve_seq = 0
        self._semantic_pose_dirty = False
        self._semantic_moved_accum_m = 0.0
        scfg = self.cfg.semantic
        enabled = scfg.enabled if override is None else bool(override)
        if not enabled:
            with self._state_lock:
                self._semantic_reason = "disabled"
            return
        fac = self._sensors_factory
        if isinstance(fac, type) and not callable(getattr(fac, "read_stereo_rgb", None)):
            with self._state_lock:
                self._semantic_reason = "no_rgb_source"
            return
        base_url, api_key, model, effort = resolve_vlm_config()
        if self._semantic_vlm_fn is None and (not base_url or not api_key):
            with self._state_lock:
                self._semantic_reason = "missing_vlm_api_key"
            return
        try:
            eye_m = float(self.cfg.avatar_ref_eye_height_m or scfg.default_eye_height_m)
            if self._avatar_scale is not None:
                eye_m *= float(self._avatar_scale.get("factor") or 1.0)
            ttl = None if (scfg.revisit_ttl_s is None or scfg.revisit_ttl_s <= 0.0) else float(scfg.revisit_ttl_s)
            eff_scfg = replace(scfg, enabled=True, world_scale=self.cfg.world_scale,
                               default_eye_height_m=max(0.4, eye_m), revisit_ttl_s=ttl)
            sid = f"g{gen}_{self._mem.session_id}" if self._mem is not None else f"g{gen}"
            sm = IncrementalSemanticMap(eff_scfg, session_id=sid)
            worker = SemanticVlmWorker(
                base_url=base_url,
                api_key=api_key,
                model=model,
                reasoning_effort=effort,
                max_workers=eff_scfg.max_in_flight,
                max_landmarks=eff_scfg.max_landmarks,
                dim_far=eff_scfg.dim_far,
                img_size=(eff_scfg.img_width, eff_scfg.img_height),
                timeout_s=eff_scfg.vlm_timeout_s,
                vlm_fn=self._semantic_vlm_fn,
            )
            init_rev = int(sm.revision)
            now = self._clock()
            with self._state_lock:
                self._semantic = sm
                self._semantic_vlm = worker
                self._semantic_reason = ""
                self._semantic_saved_at = now
                self._semantic_saved_rev = init_rev
                self._semantic_last_hazards = None
                self._semantic_last_status = None
            if eff_scfg.stamp_hazards:
                sm_sid = getattr(sm, "_session_id", None)

                def _stamp_haz(ng: Any) -> int:
                    if not self._is_semantic_current(sm, gen=gen, sid=sm_sid):
                        return 0
                    fp_before = self._semantic_hazard_fingerprint(sm)
                    w_list = list(self.mapper.walked())
                    cur = self.session._last_xy
                    if cur is not None:
                        w_list.append(np.asarray([cur, cur], dtype=np.float64))
                    stamped = sm.stamp_hard_hazards(ng, walked=w_list,
                                                    walked_half_m=max(0.20, float(self.cfg.radius_m)))
                    sm_mb = getattr(sm, "stamp_mirror_barriers", None)
                    if callable(sm_mb):
                        kf_xy = [(float(p[0]), float(p[1])) for p in self._kf_poses_snap.values()]
                        m_res = sm_mb(
                            ng,
                            walked=w_list,
                            walked_half_m=min(0.16, max(0.10, float(self.cfg.radius_m) * 0.5)),
                            kf_xy_world=kf_xy,
                        )
                        if isinstance(m_res, dict):
                            self._mirror_wall_cells = int(m_res.get("wall_cells") or 0)
                            self._mirror_erased_cells = int(m_res.get("erased_cells") or 0)
                            stamped += self._mirror_wall_cells
                    self._sync_semantic_hazards(
                        sm, prev_fp=fp_before, init_is_change=False, gen=gen, sid=sm_sid,
                    )
                    return stamped
                self.session.hazard_stamper = _stamp_haz
        except Exception as exc:  # noqa: BLE001 - 语义建图坏了导航照常
            with self._state_lock:
                self._semantic = None
                self._semantic_vlm = None
                self._semantic_reason = f"init_error:{type(exc).__name__}"
                self._semantic_last_hazards = None
                self._semantic_last_status = None
            self._fail("semantic", exc)

    def _on_semantic_committed(
        self,
        res: dict[str, Any],
        *,
        sm: IncrementalSemanticMap | None = None,
        gen: int | None = None,
        sid: str | None = None,
        stop_ev: threading.Event | None = None,
    ) -> None:
        if not isinstance(res, dict) or res.get("accepted") is False:
            return
        with self._state_lock:
            target = self._semantic if sm is None else sm
        if not self._is_semantic_current(target, gen=gen, sid=sid, stop_ev=stop_ev):
            return
        if int(res.get("added") or 0) > 0:
            self._refresh_landmark_goal(sm=target, gen=gen)
            self._emit_nav_event("landmarks_updated", {
                "added": int(res.get("added") or 0),
                "entities": int(res.get("entities") or 0),
                "revision": int(res.get("revision") or 0),
            })
            self._check_find_goal_match(target, gen=gen)
        self._sync_semantic_hazards(target, force_if_any=False, gen=gen, sid=sid, stop_ev=stop_ev)

    def _save_semantic(
        self,
        *,
        sm: IncrementalSemanticMap | None = None,
        force: bool = False,
        path: Path | None = None,
    ) -> None:
        with self._state_lock:
            target = self._semantic if sm is None else sm
            last_rev = self._semantic_saved_rev
        if target is None or not target.cfg.auto_save:
            return
        if not force and int(getattr(target, "revision", 0)) <= last_rev:
            return
        dst = self._semantic_target_path() if path is None else Path(path)
        if dst is None:
            return
        try:
            saved_rev_raw = target.save(dst)
            saved_rev = int(getattr(target, "revision", 0)) if saved_rev_raw is None else int(saved_rev_raw)
            now = self._clock()
            with self._state_lock:
                # 仅在仍属同一语义对象（或显式保存且尚未被新会话替换）时回写，并用 max 防止并发 save 回退 revision。
                if self._semantic is target or (sm is not None and self._semantic is None):
                    self._semantic_saved_at = max(self._semantic_saved_at, now)
                    if saved_rev > self._semantic_saved_rev:
                        self._semantic_saved_rev = saved_rev
                    self._semantic_save_path_str = str(dst)
        except Exception as exc:  # noqa: BLE001
            self._fail("semantic_save", exc)

    def _schedule_semantic_save(self, sm: IncrementalSemanticMap) -> None:
        """周期语义快照在非重叠后台线程落盘，避免 ``_write_atomic`` 的 ``os.fsync`` 阻塞建图线程。"""
        with self._state_lock:
            if self._semantic is not sm or self._semantic_save_busy:
                return
            last_rev = self._semantic_saved_rev
            gen = self._gen
            stop_ev = self._stop
        if not sm.cfg.auto_save or int(getattr(sm, "revision", 0)) <= last_rev:
            return
        dst = self._semantic_target_path()
        if dst is None:
            return
        sid = getattr(sm, "_session_id", None)
        with self._state_lock:
            if self._semantic is not sm or self._semantic_save_busy or self._is_stale(gen, stop_ev):
                return
            self._semantic_save_busy = True

        def _run() -> None:
            try:
                if self._is_semantic_current(sm, gen=gen, sid=sid, stop_ev=stop_ev):
                    self._save_semantic(sm=sm, force=False, path=dst)
            finally:
                with self._state_lock:
                    if self._semantic is sm:
                        self._semantic_save_busy = False

        th = threading.Thread(target=_run, name="navmesh-sem-save", daemon=True)
        with self._state_lock:
            self._semantic_save_thread = th
        try:
            th.start()
        except Exception:
            with self._state_lock:
                if self._semantic is sm:
                    self._semantic_save_busy = False
                if self._semantic_save_thread is th:
                    self._semantic_save_thread = None
            raise

    def _end_semantic(self) -> None:
        with self._state_lock:
            sm = self._semantic
            worker = self._semantic_vlm
            reproj_th = self._semantic_reproj_thread
            self._semantic_reproj_thread = None
            save_th = self._semantic_save_thread
            self._semantic_save_thread = None
        if worker is not None:
            try:
                worker.shutdown(wait=False)
            except Exception as exc:  # noqa: BLE001
                self._fail("semantic_stop", exc)
            with self._state_lock:
                if self._semantic_vlm is worker:
                    self._semantic_vlm = None
        if sm is not None:
            # 先关闭会话阻止后续迟到 commit_vlm_result 混入，再 join 重投影并落盘（close_session 保留实体）。
            try:
                sm.close_session()
            except Exception as exc:  # noqa: BLE001
                self._fail("semantic_close", exc)
        if reproj_th is not None and reproj_th.is_alive() and reproj_th is not threading.current_thread():
            reproj_th.join(timeout=2.0)
        if save_th is not None and save_th.is_alive() and save_th is not threading.current_thread():
            save_th.join(timeout=2.0)
        cleared_cur = sm is None
        if sm is not None:
            if self.loops is not None:
                try:
                    sm.update_poses(self.loops.poses())
                except Exception as exc:  # noqa: BLE001
                    self._fail("semantic_final_poses", exc)
            self._save_semantic(sm=sm, force=True)
            snap_st: dict[str, Any] | None = None
            st_fn = getattr(sm, "status", None)
            if callable(st_fn):
                try:
                    raw_st = st_fn()
                    if isinstance(raw_st, dict):
                        snap_st = dict(raw_st)
                except Exception:  # noqa: BLE001
                    snap_st = None
            vlm_st: dict[str, Any] | None = None
            if worker is not None and callable(getattr(worker, "status", None)):
                try:
                    raw_vlm = worker.status()
                    if isinstance(raw_vlm, dict):
                        vlm_st = raw_vlm
                except Exception:  # noqa: BLE001
                    vlm_st = None
            with self._state_lock:
                if self._semantic is sm:
                    if snap_st is not None:
                        snap_st["enabled"] = True
                        snap_st["active"] = False
                        snap_st["reason"] = "stopped"
                        snap_st["dark_skipped"] = int(self._semantic_dark_skipped)
                        snap_st["saved_path"] = self._semantic_save_path_str
                        snap_st["vlm"] = vlm_st
                        snap_st["active_landmark"] = None
                        self._semantic_last_status = snap_st
                    self._semantic = None
                    self._semantic_reason = "stopped"
                    self._semantic_last_hazards = None
                    cleared_cur = True
        else:
            with self._state_lock:
                self._semantic_last_hazards = None
        if cleared_cur:
            self.session.hazard_stamper = None
            with self._nav_lock:
                self._active_landmark = None
                self._route_look_at = None

    def _schedule_semantic_pose_update(self, moved_world_m: float = 0.0) -> None:
        """回环累计发生明显位移（>=0.12 m）时在后台线程合并异步重投影语义地图，不阻塞建图/A* 线程。"""
        with self._state_lock:
            sm = self._semantic
            gen = self._gen
        if sm is None or self.loops is None:
            return
        if math.isfinite(moved_world_m) and moved_world_m > 0.0:
            self._semantic_moved_accum_m += float(moved_world_m)
        if self._semantic_moved_accum_m >= 0.12:
            self._semantic_pose_dirty = True
        if not self._semantic_pose_dirty:
            return
        now = self._clock()
        with self._state_lock:
            if self._semantic is not sm or self._semantic_reproj_busy or (now - self._semantic_loop_at) < 2.5:
                return
        poses_copy = {int(k): np.asarray(v, dtype=np.float64).copy() for k, v in self.loops.poses().items()}
        with self._state_lock:
            if self._semantic is not sm or self._semantic_reproj_busy:
                return
            self._semantic_pose_dirty = False
            self._semantic_moved_accum_m = 0.0
            self._semantic_reproj_busy = True
            self._semantic_loop_at = now
        sid = getattr(sm, "_session_id", None)

        def _run() -> None:
            try:
                if self._is_semantic_current(sm, gen=gen, sid=sid):
                    upd = sm.update_poses(poses_copy)
                    if self._is_semantic_current(sm, gen=gen, sid=sid):
                        self._refresh_landmark_goal(sm=sm, gen=gen)
                        if isinstance(upd, dict) and upd.get("rebuilt"):
                            self._sync_semantic_hazards(sm, force_if_any=True, gen=gen, sid=sid)
            except Exception as exc:  # noqa: BLE001
                self._fail("semantic_loop", exc)
            finally:
                with self._state_lock:
                    if self._semantic is sm:
                        self._semantic_reproj_busy = False

        th = threading.Thread(target=_run, name="navmesh-sem-reproj", daemon=True)
        with self._state_lock:
            self._semantic_reproj_thread = th
        try:
            th.start()
        except Exception as exc:  # noqa: BLE001
            with self._state_lock:
                if self._semantic is sm:
                    self._semantic_reproj_busy = False
                    self._semantic_reproj_thread = None
            self._fail("semantic_loop", exc)

    @staticmethod
    def _snap_landmark_view(
        ng: Any,
        xy: tuple[float, float],
        *,
        start_lbl: int | None = None,
        max_m: float = 0.85,
    ) -> tuple[tuple[float, float], float] | None:
        """将地标观赏站位吸附到 ``max_m`` 内最近的可达 ``free_center``（不跨 ``OCC`` 墙）。"""
        if ng is None or float(getattr(ng, "radius_m", 0.0) or 0.0) <= 0.0:
            return None
        center = getattr(ng, "center", None)
        labels = getattr(ng, "labels", None)
        grid = getattr(ng, "grid", None)
        if center is None or grid is None or (start_lbl is not None and labels is None):
            return None
        rc0 = ng.to_cell(xy)
        cw = float(ng.meta.cell_world_m)
        h, w = grid.shape
        if ng.inside(rc0) and bool(center[rc0]) and (start_lbl is None or int(labels[rc0]) == start_lbl):
            return (float(xy[0]), float(xy[1])), 0.0
        k = max(1, int(math.ceil(float(max_m) / max(cw, 1e-6))))
        r0, c0 = max(0, rc0[0] - k), max(0, rc0[1] - k)
        r1, c1 = min(h, rc0[0] + k + 1), min(w, rc0[1] + k + 1)
        if r0 >= r1 or c0 >= c1:
            return None
        win = center[r0:r1, c0:c1]
        if start_lbl is not None:
            win = win & (labels[r0:r1, c0:c1] == start_lbl)
        cand = np.argwhere(win)
        if not len(cand):
            return None
        rr = cand[:, 0] + r0
        cc = cand[:, 1] + c0
        ds = np.hypot(rr - rc0[0], cc - rc0[1]) * cw
        order = np.argsort(ds, kind="stable")
        src_is_occ = bool(ng.inside(rc0) and grid[rc0] == OCC)
        for idx in order:
            d_i = float(ds[idx])
            if d_i > float(max_m):
                break
            tr, tc = int(rr[idx]), int(cc[idx])
            steps = int(abs(tr - rc0[0]) + abs(tc - rc0[1])) + 1
            lr = np.floor(np.linspace(rc0[0], tr, steps) + 1e-9).astype(int)
            lc = np.floor(np.linspace(rc0[1], tc, steps) + 1e-9).astype(int)
            inb = (lr >= 0) & (lr < h) & (lc >= 0) & (lc < w)
            if inb.any():
                vals = grid[lr[inb], lc[inb]]
                if src_is_occ and ng.inside(rc0) and len(vals) > 1:
                    # 起点本身压在薄墙上时只检查离开起点后的线段，避免直接跨墙仍可走同一连通分量。
                    if bool((vals[1:] == OCC).any()):
                        continue
                elif bool((vals == OCC).any()):
                    continue
            wx, wy = ng.to_world((tr, tc))
            return (float(wx), float(wy)), d_i
        return None

    def _apply_live_mirror_guard(
        self,
        pts: np.ndarray,
        T_frame: np.ndarray,
        r_ob: np.ndarray,
        *,
        stop_hw: float,
        scale: float,
    ) -> tuple[np.ndarray, tuple[float, float, float] | None, bool]:
        """对实时双目帧施加镜面防护：裁剪镜后虚像点、计算镜面玻璃走廊距离并判定是否近贴满屏照镜。"""
        mirrors = self._mirror_planes_snap
        if not mirrors:
            return pts, None, False
        off = self._offset
        ox = (float(T_frame[0, 3]) + float(off[0])) * float(scale)
        oy = (float(T_frame[1, 3]) + float(off[1])) * float(scale)
        if not (math.isfinite(ox) and math.isfinite(oy)):
            return pts, None, False
        yaw_cur = math.atan2(float(r_ob[1, 0]), float(r_ob[0, 0]))
        pts_eff, n_clip = clip_points_behind_mirrors(
            pts, (ox, oy), r_ob, scale=scale, mirrors=mirrors,
        )
        if n_clip > 0:
            self._mirror_pts_clipped += n_clip
        m_clr = mirror_corridor_clearance(
            (ox, oy), yaw_cur, mirrors, center_half_w_m=stop_hw,
        )
        fov_cov, _ = mirror_view_coverage((ox, oy), yaw_cur, mirrors)
        return pts_eff, m_clr, bool(fov_cov >= 0.45)

    def _clip_kf_points_for_mirrors(self, pts: np.ndarray, T_map: np.ndarray) -> np.ndarray:
        """关键帧入 ``NavMapBuilder`` 前按精确回环位姿裁剪镜后双目虚像点。"""
        mirrors = self._mirror_planes_snap
        if not mirrors or len(pts) == 0:
            return pts
        s = float(self.cfg.world_scale)
        ox, oy = float(T_map[0, 3]) * s, float(T_map[1, 3]) * s
        if not (math.isfinite(ox) and math.isfinite(oy)):
            return pts
        pts_clean, n_clip = clip_points_behind_mirrors(
            pts, (ox, oy), T_map[:3, :3], scale=s, mirrors=mirrors,
        )
        if n_clip > 0:
            self._mirror_pts_clipped += n_clip
        return pts_clean

    def is_mirror_reflection(
        self,
        *,
        xy_m: Sequence[float] | None = None,
        bbox_norm: Sequence[float] | None = None,
        bearing_deg: float | None = None,
        range_source: str | None = None,
        fov_h_deg: float = 102.45,
    ) -> bool:
        """判断视觉人形候选是否为已知镜面中的倒影（真人在镜前不误滤，倒影在镜后或已裁剪的镜框内剔除）。"""
        mirrors = self._mirror_planes_snap
        if not mirrors:
            return False
        est = self._est()
        if est.get("state") != "localized" or est.get("xy") is None:
            return False
        here = (float(est["xy"][0]), float(est["xy"][1]))
        if isinstance(xy_m, (list, tuple)) and len(xy_m) >= 2:
            try:
                tx, ty = float(xy_m[0]), float(xy_m[1])
            except (TypeError, ValueError):
                return False
            if math.isfinite(tx) and math.isfinite(ty):
                return point_behind_mirror(here, (tx, ty), mirrors)
        # 无 3D 坐标（通常因为镜后虚像点已被裁剪而回落到 bbox_angle）：检查视线是否命中镜面且框落在镜面投影内
        th_raw = est.get("theta")
        if th_raw is None or not math.isfinite(float(th_raw)):
            return False
        theta = float(th_raw)
        b_deg: float | None = None
        if isinstance(bearing_deg, (int, float)) and math.isfinite(float(bearing_deg)):
            b_deg = float(bearing_deg)
        elif isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) >= 4:
            cx_n = 0.5 * (float(bbox_norm[0]) + float(bbox_norm[2]))
            b_deg = (0.5 - cx_n) * float(fov_h_deg)
        if b_deg is None:
            return False
        hit = ray_hits_mirror(here, theta + math.radians(b_deg), mirrors, max_range_m=6.5)
        if hit is None:
            return False
        m, d_hit = hit
        # 若可投影镜面 3D 角点到当前画面，进一步核对人物框中心是否真落在镜面矩形内
        with self._state_lock:
            snap = self._stereo_pts_snap
        c8 = m.get("corners_8")
        if (
            isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) >= 4
            and isinstance(c8, list) and len(c8) >= 4
            and snap is not None
        ):
            fx, cx_i, cy_i, w_i, h_i = snap[2]
            if w_i > 0 and h_i > 0 and fx > 1.0:
                ct, st_v = math.cos(theta), math.sin(theta)
                us_n: list[float] = []
                vs_n: list[float] = []
                for pt3 in c8:
                    if len(pt3) < 3:
                        continue
                    dx_w = float(pt3[0]) - here[0]
                    dy_w = float(pt3[1]) - here[1]
                    xc = ct * dx_w + st_v * dy_w
                    if xc <= 0.15:
                        continue
                    yc = -st_v * dx_w + ct * dy_w
                    zc = float(pt3[2])
                    us_n.append((fx * (-yc / xc) + cx_i) / float(w_i))
                    vs_n.append((fx * (-zc / xc) + cy_i) / float(h_i))
                if len(us_n) >= 2:
                    bcx = 0.5 * (float(bbox_norm[0]) + float(bbox_norm[2]))
                    bcy = 0.5 * (float(bbox_norm[1]) + float(bbox_norm[3]))
                    in_u = (min(us_n) - 0.05) <= bcx <= (max(us_n) + 0.05)
                    in_v = (min(vs_n) - 0.06) <= bcy <= (max(vs_n) + 0.06)
                    return bool(in_u and in_v)
        return bool(d_hit <= 6.0 and range_source in (None, "bbox_angle"))

    def _pick_landmark_goal(
        self,
        sm: Any,
        vp: dict[str, Any],
        ng: Any,
        here: tuple[float, float] | None,
    ) -> tuple[dict[str, Any], tuple[float, float], float]:
        """在当前栅格上为地标挑出可达观赏站位：主视点 → 其他观测 ``kf_id`` → 最近不跨墙 ``free_center`` 吸附。

        对镜面地标额外保证安全观赏距离（``>= 1.85 m``），避免贴脸站立导致双目深度与回环被镜面反射占满。
        """
        vx, vy = float(vp["view_xy_world"][0]), float(vp["view_xy_world"][1])
        if ng is None or float(getattr(ng, "radius_m", 0.0) or 0.0) <= 0.0:
            return vp, (vx, vy), 0.0
        start_lbl: int | None = None
        if here is not None:
            sn = ng.snap_to_center(here, 0.5)
            if sn is not None and getattr(ng, "labels", None) is not None:
                start_lbl = int(ng.labels[sn[0]])
        cands: list[dict[str, Any]] = [vp]
        fn_all = getattr(sm, "viewing_poses_world", None)
        if callable(fn_all):
            try:
                seen_kf = {vp.get("best_kf_id")}
                for alt in fn_all(str(vp["entity_id"])):
                    if isinstance(alt, dict) and alt.get("best_kf_id") not in seen_kf:
                        seen_kf.add(alt.get("best_kf_id"))
                        cands.append(alt)
            except Exception:  # noqa: BLE001 - 备选视点查询异常时退回主视点
                pass
        is_mirror_lm = (
            str(vp.get("category") or "").lower() == "mirror"
            or "mirror" in str(vp.get("label") or "").lower()
        )
        exy_raw = vp.get("entity_xy_world")
        if is_mirror_lm and isinstance(exy_raw, (list, tuple)) and len(exy_raw) >= 2:
            ex, ey = float(exy_raw[0]), float(exy_raw[1])
            min_mirror_d = 1.85
            if math.hypot(vx - ex, vy - ey) < min_mirror_d:
                # 1) 优先从历史观测站位挑一个距镜面 1.85..4.0 m 且可达的视点
                for alt_vp in cands[1:]:
                    axy = alt_vp.get("view_xy_world")
                    if not (isinstance(axy, (list, tuple)) and len(axy) >= 2):
                        continue
                    ax_v, ay_v = float(axy[0]), float(axy[1])
                    d_alt = math.hypot(ax_v - ex, ay_v - ey)
                    if min_mirror_d <= d_alt <= 4.0:
                        sn_alt = self._snap_landmark_view(ng, (ax_v, ay_v), start_lbl=start_lbl, max_m=0.65)
                        if sn_alt is not None:
                            gpt, sd = sn_alt
                            if math.hypot(gpt[0] - ex, gpt[1] - ey) >= 1.65:
                                return alt_vp, (round(gpt[0], 3), round(gpt[1], 3)), sd
                # 2) 否则沿镜面前向法向后退至 2.05 m 安全观赏位并吸附到 FREE
                nx_m, ny_m = 0.0, 0.0
                for mp in self._mirror_planes_snap:
                    if str(mp.get("entity_id") or "") == str(vp.get("entity_id") or ""):
                        nxy = mp.get("normal_xy")
                        if isinstance(nxy, (list, tuple)) and len(nxy) >= 2:
                            nx_m, ny_m = float(nxy[0]), float(nxy[1])
                            break
                if math.hypot(nx_m, ny_m) < 0.5:
                    dv_m = math.hypot(vx - ex, vy - ey)
                    if dv_m > 1e-4:
                        nx_m, ny_m = (vx - ex) / dv_m, (vy - ey) / dv_m
                if math.hypot(nx_m, ny_m) >= 0.5:
                    safe_pt = (ex + nx_m * 2.05, ey + ny_m * 2.05)
                    sn_safe = self._snap_landmark_view(ng, safe_pt, start_lbl=start_lbl, max_m=0.85)
                    if sn_safe is not None:
                        gpt, sd = sn_safe
                        if math.hypot(gpt[0] - ex, gpt[1] - ey) >= 1.60:
                            safe_vp = dict(vp)
                            safe_vp["view_xy_world"] = [round(gpt[0], 3), round(gpt[1], 3)]
                            return safe_vp, (round(gpt[0], 3), round(gpt[1], 3)), sd
        # Pass 1：主视点直接可达且连通，零改动返回
        if self._snap_landmark_view(ng, (vx, vy), start_lbl=start_lbl, max_m=0.0) is not None:
            return vp, (vx, vy), 0.0
        # Pass 2：优先选主视点近距吸附（<= 0.6 m）与其他观测站位中吸附距离最短者
        best_choice: tuple[float, dict[str, Any], tuple[float, float], float] | None = None
        for i, cand_vp in enumerate(cands):
            cxy = cand_vp.get("view_xy_world")
            if not (isinstance(cxy, (list, tuple)) and len(cxy) >= 2):
                continue
            pt = (float(cxy[0]), float(cxy[1]))
            max_m = 0.85 if i == 0 else 0.65
            snapped = self._snap_landmark_view(ng, pt, start_lbl=start_lbl, max_m=max_m)
            if snapped is None:
                continue
            gpt, sd = snapped
            # 主视点仅需极小吸附（<= 0.5 m）时直接优先保留主视角
            if i == 0 and sd <= 0.5:
                return cand_vp, (round(gpt[0], 3), round(gpt[1], 3)), sd
            score = sd + (0.0 if i == 0 else 0.05)
            if best_choice is None or score < best_choice[0]:
                best_choice = (score, cand_vp, (round(gpt[0], 3), round(gpt[1], 3)), sd)
        if best_choice is not None:
            return best_choice[1], best_choice[2], best_choice[3]
        return vp, (vx, vy), 0.0

    def _refresh_landmark_goal(
        self,
        *,
        sm: Any = None,
        gen: int | None = None,
        force: bool = False,
    ) -> None:
        """回环、语义合并或规划 ``goal_too_narrow`` 后刷新当前 ``goto_landmark`` 的观赏站位点。"""
        with self._nav_lock:
            with self._state_lock:
                if gen is not None and self._gen != gen:
                    return
                target = self._semantic if sm is None else (sm if self._semantic is sm else None)
            act = dict(self._active_landmark) if self._active_landmark is not None else None
            mode = self.session.mode
            ng = self.session.ng
            cur_goal = self.session.goal_xy()
        if target is None or act is None or act.get("state") != "approaching" or mode != "goto":
            return
        vp = target.viewing_pose_world(str(act["entity_id"]))
        if vp is None:
            if force:
                with self._nav_lock:
                    self._landmark_fallback_tried = True
            return
        est = self._est()
        here = (float(est["xy"][0]), float(est["xy"][1])) if est.get("state") == "localized" and est.get("xy") is not None else None
        chosen_vp, (gx, gy), snap_d = self._pick_landmark_goal(target, vp, ng, here)
        ox, oy = (float(cur_goal[0]), float(cur_goal[1])) if cur_goal is not None else (
            float(act["view_xy_world"][0]), float(act["view_xy_world"][1]),
        )
        old_vp_xy = (float(act["view_xy_world"][0]), float(act["view_xy_world"][1]))
        new_vp_xy = (float(vp["view_xy_world"][0]), float(vp["view_xy_world"][1]))
        shift_vp = math.hypot(new_vp_xy[0] - old_vp_xy[0], new_vp_xy[1] - old_vp_xy[1])
        shift_goal = math.hypot(gx - ox, gy - oy)
        moved_goal = False
        with self._nav_lock:
            with self._state_lock:
                if self._semantic is not target or (gen is not None and self._gen != gen):
                    return
            if self._active_landmark is None or self._active_landmark.get("state") != "approaching":
                return
            self._active_landmark.update(chosen_vp)
            if force:
                self._landmark_fallback_tried = True
                if shift_goal > 0.05:
                    self.session.goto((gx, gy))
                    moved_goal = True
            elif shift_goal > 0.15 or (snap_d > 0.0 and shift_vp > 0.15 and shift_goal > 0.05):
                if shift_vp > 0.15:
                    self._landmark_fallback_tried = False
                self.session.goto((gx, gy))
                moved_goal = True
        if moved_goal:
            self._request_map_update()

    def _end_xsession(self, mem_sid: str | None = None) -> None:
        """会话末把本会话并入世界索引。在 ``_end_memory`` 之后调用（特征已落盘、线程已 join）。

        ``mem_sid`` 由 ``stop()`` 在 **_end_memory 之前**捕获后传入——到这一步内存会话
        对象已被释放（``self._mem is None``），线程里再去读只会拿到 None。
        """
        xs = self._xs
        if xs is None:
            self._stop_xs_worker(timeout_s=1.0)
            return
        if not self._stop_xs_worker(timeout_s=5.0):
            self._fail("xsession_end", RuntimeError("xsession query worker still alive"))
            return
        try:
            wb = xs.write_back(self._mem_table())
        except Exception as exc:                  # noqa: BLE001
            self._fail("xsession_end", exc)
            wb = {}
        # P0.3b：写回成功后后台自动采纳（对齐进历史世界系；对齐失败不拖垮 stop）。
        if not wb.get("written"):
            return
        if mem_sid is None:
            with self._state_lock:
                self._align_out = {"ok": False, "reason": "memory_gone"}
            return
        try:
            # OR-9：在启动线程前按值捕获 world_dir、xsession 配置深拷贝、world_tree 开关与会话 gen，
            # 避免线程运行期间新会话或 _rescale_restart 改写 self.cfg / self._gen 导致尺度错配或串写。
            with self._state_lock:
                gen = self._gen
                cfg = self.cfg
                self._align_out = None
            xsession_cfg = copy.deepcopy(cfg.xsession)
            world_tree = bool(cfg.xsession_world_tree)
            th = threading.Thread(
                target=self._align_xsession,
                args=(mem_sid, xs.world_dir),
                kwargs={"xsession_cfg": xsession_cfg, "world_tree": world_tree, "gen": gen},
                name="navmesh-xsession-align",
                daemon=True,
            )
            with self._state_lock:
                self._align_threads = [t for t in getattr(self, "_align_threads", ()) if t.is_alive()]
                self._align_threads.append(th)
                self._align_thread = th
            try:
                th.start()
            except Exception:
                with self._state_lock:
                    self._align_threads = [t for t in self._align_threads if t is not th and t.is_alive()]
                    if self._align_thread is th:
                        self._align_thread = None
                raise
        except Exception as exc:                  # noqa: BLE001
            self._fail("xsession_align", exc)

    def _fail_align(self, where: str, exc: BaseException, gen: int | None) -> None:
        if gen is None:
            self._fail(where, exc)
            return
        with self._state_lock:
            if getattr(self, "_gen", None) == gen:
                self._fail_locked(where, exc)

    def _align_xsession(
        self,
        mem_sid: str,
        world_dir: Path,
        xsession_cfg: XSessionConfig | None = None,
        *,
        world_tree: bool | None = None,
        gen: int | None = None,
    ) -> None:
        """后台采纳线程体：挑约束最多的旧会话对齐 → 再跑**世界树**收孤立会话。

        两步都要：``align_into_auto`` 只把**本场**挂到它看见最多的那个旧会话上；世界树才看得见
        "别的会话之间的桥"（实测漏过 `050848→035644` 那 18 条够格约束，原因就是 035644 自己
        从没被采纳过）。世界树失败不影响逐对采纳的结果，各自进 status。
        """
        cfg_xs = copy.deepcopy(self.cfg.xsession) if xsession_cfg is None else xsession_cfg
        run_tree = bool(self.cfg.xsession_world_tree) if world_tree is None else bool(world_tree)
        with _align_world_lock(world_dir):
            try:
                out = align_into_auto(world_dir, mem_sid, cfg_xs)
            except Exception as exc:                  # noqa: BLE001 - 采纳只是锦上添花
                self._fail_align("xsession_align", exc, gen)
                out = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"[:200]}
            if run_tree:
                tree = self._world_tree_pass(world_dir, cfg_xs, gen=gen)
                if isinstance(out, dict):
                    out = {**out, "world_tree": tree}
        with self._state_lock:
            if gen is None or getattr(self, "_gen", None) == gen:
                self._align_out = out

    def _world_tree_pass(self, world_dir: Path, xsession_cfg: XSessionConfig | None = None,
                         *, gen: int | None = None) -> dict[str, Any]:
        """世界树 pass（**后台线程**跑，代价是逐桥一次弹性优化，与导航线程无关）。

        只在会话末跑：它要读整张约束图，且会写 ``merged_*.npz``（原子写）与 ``world_tree.json``。
        对自己的会话是否已采纳**不敏感** —— 它收的是"别的会话之间的桥"（正是逐对采纳漏掉的那批）。
        """
        cfg_xs = copy.deepcopy(self.cfg.xsession) if xsession_cfg is None else xsession_cfg
        try:
            out = align_world_tree(world_dir, cfg_xs, world_scale=float(cfg_xs.loop.world_scale))
        except Exception as exc:                  # noqa: BLE001 - 并树失败不影响本场记录
            self._fail_align("xsession_tree", exc, gen)
            return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"[:200]}
        comps = out.get("components") or []
        return {"ok": bool(out.get("ok")), "reason": out.get("reason"),
                "aligned": out.get("aligned"), "skipped": out.get("skipped"),
                "refused": out.get("refused"), "components": len(comps),
                "report": out.get("report")}

    # ---- 持久记忆 ----
    def _begin_memory(self) -> None:
        self._mem = None
        if self.memory is None:
            self._mem_reason = "memory_not_configured"
            return
        try:
            identity = {} if self._world_identity is None else dict(self._world_identity() or {})
            exp_bl = float(self.cfg.expected_baseline_m)
            self._mem, self._mem_reason = self.memory.begin(identity, {
                "world_scale": self.cfg.world_scale,
                "expected_baseline_m": exp_bl if math.isfinite(exp_bl) else None,
                "loop_closure": self.cfg.loop_closure})
        except Exception as exc:  # noqa: BLE001 - 记忆开不了照样导航
            self._mem, self._mem_reason = None, "memory_error"
            self._fail("memory", exc)

    def _mem_table(self) -> dict[str, np.ndarray] | None:
        rows = dict(self._mem_rows)
        if not rows:
            return None
        ids = sorted(rows)
        loops = self.loops
        T_map = [loops.pose(k) if loops is not None and k in loops else rows[k][0] for k in ids]
        return {"ids": np.array(ids), "T_map": np.array(T_map), "T_dr": np.array([rows[k][0] for k in ids]),
                "dist_m": np.array([rows[k][1] for k in ids]), "t_s": np.array([rows[k][2] for k in ids])}

    def _end_memory(self) -> None:
        mem, self._mem = self._mem, None
        if mem is None or self.memory is None:
            return
        extra: dict[str, Any] = {"odometry_m": round(self.dr.dist_m, 2)}
        if self._loop_status is not None:
            extra["loops"] = self._loop_status.get("loops")
        mem.annotate(**extra)
        try:
            # 线程都已 join，loops 不会再变。
            self.memory.end(self._mem_table(), "complete_with_errors" if self._errors else "complete")
            self._mem_reason = "ended"
        except Exception as exc:  # noqa: BLE001
            self._fail("memory_end", exc)

    def _make_matcher(self, fx: float, shape: tuple[int, int] | None = None, *,
                      gen: int | None = None, stop_ev: threading.Event | None = None) -> Any:
        """按 ``cfg.stereo_backend`` 建视差后端；LAS2 载不起来就记错误并退回 SGBM。

        ``shape`` 只给 las2 子进程用：共享内存按采集尺寸开，不给就由它按 capture_width 的
        默认档猜。SGBM 两样都不吃，别往里塞（保持调用干净）。
        """
        kind = self.cfg.stereo_backend
        decoupled = self.cfg.decoupled
        subproc = self.cfg.stereo_subprocess
        degraded = self._stereo_degraded
        try:
            if kind != "sgbm" and not decoupled:
                # 内联路径上首帧编译会把位姿线程卡住几分钟。
                raise RuntimeError(f"stereo_backend={kind!r} requires decoupled=True")
            if kind == "sgbm":
                m = make_stereo_backend("sgbm", fx=fx)
            elif degraded:
                # 本会话的 las2 子进程已经崩过一次（或正在后台重拉编译中，暂由 SGBM 兜底不停机）：
                # 崩溃现场由 _stereo_worker_loop 记在 stereo_worker 下，这里只在非主动重拉时补记降级提示；
                # 建出来的就是 SGBM，matcher 不再为 None，所以本会话只会记这一次。
                if not self._las2_relaunch_pending:
                    self._fail_if_current("stereo_backend",
                                          StereoWorkerError("las2 子进程本会话崩过，改用 SGBM"), gen, stop_ev)
                m = make_stereo_backend("sgbm", fx=fx)
            else:
                m = make_stereo_backend(kind, fx=fx, subprocess=subproc, shape=shape)
        except Exception as exc:  # noqa: BLE001 - 缺 torch / XPU / 权重：退回 SGBM，不能丢掉双目
            if kind == "sgbm":
                raise
            self._fail_if_current("stereo_backend", exc, gen, stop_ev)
            m = make_stereo_backend("sgbm", fx=fx)
        with self._state_lock:
            if gen is None or stop_ev is None or not self._is_stale(gen, stop_ev):
                self._matcher = m
        return m

    def prewarm_shape(self) -> tuple[int, int]:
        """按 ``capture_width`` 猜采集尺寸 (H, W)：现行驱动 1440×810 下 1080 档 = 1080×606。

        LAS2 的编译缓存按补到 32 倍数后的尺寸命中，16:9 附近这个猜法和真实尺寸落同一档
        （720/1080/1440 ⇒ 416×736 / 608×1088 / 832×1440）。真实尺寸是 mip 链上不小于 capture_width 的
        最深一级（驱动 1920×1080 时 1080 档实际拿到 1440×810），猜不中就由会话首帧再编。
        """
        w = int(self._cfg_user.capture_width)
        return round(w * 606 / 1080), w

    def prewarm(self) -> dict[str, Any] | None:
        """后端启动时调：配置是 las2（且走解耦路径）就在后台线程预热，立即返回。否则 None。

        走子进程时这里拉起的是 `.venv_las` 的 3.14 进程，本进程仍不 import torch；预热尺寸
        猜错档只是会话首帧再编一次，不会错算（fx 跟着 capture_width 线性缩放）。
        """
        c = self._cfg_user
        if c.stereo_backend != "las2" or not c.decoupled or not c.stereo_prewarm:
            return None
        # fx 与 prewarm_shape 同一口径：镜像路径 fx@720 = 202.5（openvr_mirror.projection_intrinsics
        # 由 getProjectionRaw 得，见 Docs/FACTS.md），按宽度线性缩放到 720/1080/1440 档 =
        # 202.5 / 303.75 / 405 ⇒ 202.5 / 720 = 0.28125。预热的编译缓存不认 fx，它只影响视差范围。
        fx = float(c.capture_width) * 0.28125
        return las2_prewarm(self.prewarm_shape(), subprocess=c.stereo_subprocess, fx=fx)

    def relaunch_las2(self, *, force: bool = False) -> dict[str, Any]:
        """关闭旧 LAS2 子进程并重新在后台拉起预热；若 navmesh 正在运行，编译期间暂跑 SGBM，
        待新 LAS2 子进程就绪后由双目线程自动热切回 LAS2（不中断当前建图会话）。"""
        c = self.cfg
        if c.stereo_backend != "las2" or not c.decoupled or not c.stereo_subprocess:
            return {
                "ok": False,
                "reason": "las2_subprocess_not_enabled",
                "stereo_backend": self.stereo_backend_status(),
            }
        with self._state_lock:
            running = any(t.is_alive() for t in self._threads) and not self._stop.is_set()
            shape = self._last_stereo_shape or self.prewarm_shape()
            fx = (
                float(self._last_stereo_fx)
                if (self._last_stereo_fx is not None and math.isfinite(float(self._last_stereo_fx)))
                else float(c.capture_width) * 0.28125
            )
            already_pending = bool(self._las2_relaunch_pending)
        if not force and already_pending and las2_prewarm_status().get("state") in ("loading", "compiling"):
            return {
                "ok": True,
                "already_starting": True,
                "relaunching": True,
                "prewarm": las2_prewarm_status(),
                "stereo_backend": self.stereo_backend_status(),
            }
        with self._state_lock:
            running = any(t.is_alive() for t in self._threads) and not self._stop.is_set()
            if running:
                # 运行期先切 SGBM 兜底，避免 80–130 s 预热编译期间每帧抛 StereoBusy 触发 stereo_stale。
                # _las2_relaunch_warm_gen 先置 -1 占位，防止 las2_restart() 返回前双目线程误把旧 worker 的
                # ready 状态当成新 worker 已就绪而提前退出重拉态。
                self._stereo_degraded = True
                self._las2_relaunch_pending = True
                self._las2_relaunch_warm_gen = -1
                self._matcher_reload_seq += 1
            else:
                self._stereo_degraded = False
                self._las2_relaunch_pending = False
                self._las2_relaunch_warm_gen = None
        try:
            res = las2_restart(shape, subprocess=c.stereo_subprocess, fx=fx, force=bool(force))
        except Exception as exc:  # noqa: BLE001
            with self._state_lock:
                self._las2_relaunch_pending = False
                self._las2_relaunch_warm_gen = None
                self._fail_locked("las2_relaunch", exc)
            return {
                "ok": False,
                "reason": "las2_restart_failed",
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "stereo_backend": self.stereo_backend_status(),
            }
        with self._state_lock:
            if self._las2_relaunch_pending:
                got_gen = res.get("gen")
                self._las2_relaunch_warm_gen = int(got_gen) if isinstance(got_gen, int) else 0
            relaunching = bool(self._las2_relaunch_pending)
        return {
            "ok": True,
            "already_starting": bool(res.get("already_starting")),
            "relaunching": relaunching,
            "shape": [int(shape[0]), int(shape[1])],
            "prewarm": res,
            "stereo_backend": self.stereo_backend_status(),
        }

    def build_las2_aoti(self, *, force: bool = False) -> dict[str, Any]:
        """按当前双目尺寸在后台低优先级独立子进程编译 AOTInductor `.pt2` 加速包（不阻塞建图与推理）。"""
        c = self.cfg
        if c.stereo_backend != "las2" or not c.decoupled or not c.stereo_subprocess:
            return {
                "ok": False,
                "reason": "las2_subprocess_not_enabled",
                "stereo_backend": self.stereo_backend_status(),
            }
        with self._state_lock:
            shape = self._last_stereo_shape or self.prewarm_shape()
        res = las2_aoti_build_start(shape, force=bool(force))
        out = dict(res)
        out["shape"] = [int(shape[0]), int(shape[1])]
        out["stereo_backend"] = self.stereo_backend_status()
        return out

    def _stage_summary(self) -> dict[str, Any] | None:
        """最近 ≤64 帧解耦双目的分段 [中位, p90]（ms；``*_cpu`` 是 [均值, p90]）。

        墙钟 vs ``*_cpu``（本线程 CPU 时间）的差 = 这段里**没在跑**的时间：GIL 等待、
        GPU 同步（las2_sync）、被别的进程抢核。LAS2 的 disp 再拆成 upload/launch/sync：
        launch 远大于空载基准而 disp_cpu 不大 ⇒ 等 GIL；sync 大 ⇒ GPU 慢或被抢。
        """
        with self._state_lock:
            rows = list(self._stereo_stages)
        if not rows:
            return None
        out: dict[str, Any] = {"frames": len(rows), "switchinterval_ms": round(sys.getswitchinterval() * 1e3, 3)}
        for k in rows[-1]:
            v = np.array([r.get(k, math.nan) for r in rows], float)
            v = v[np.isfinite(v)]
            if v.size:
                # Windows 的 thread_time 是 15.625 ms 一格：*_cpu 的中位只会落在格点上，改给均值。
                c = float(v.mean()) if k.endswith("_cpu") else float(np.median(v))
                out[k] = [round(c, 1), round(float(np.percentile(v, 90)), 1)]
        return out

    def stereo_backend_status(self) -> dict[str, Any]:
        m = self._matcher
        out: dict[str, Any] = {"configured": self.cfg.stereo_backend}
        if self.cfg.stereo_backend == "las2":
            out["prewarm"] = las2_prewarm_status()
            # 子进程是另一条命：它活没活、编没编成、累计帧数/超时数都只能从这里看，
            # 而父进程侧 active 只反映当前用的适配器（子进程崩了就会显示 sgbm）。
            out["worker"] = las2_worker_status()
            out["degraded"] = bool(self._stereo_degraded)
            out["relaunching"] = bool(self._las2_relaunch_pending)
            out["can_relaunch"] = bool(self.cfg.decoupled and self.cfg.stereo_subprocess)
            out["aoti"] = las2_aoti_status(self._last_stereo_shape or self.prewarm_shape())
        if m is None:
            out["active"] = None          # 还没收到第一帧
        else:
            d = dict(m.describe())
            out["active"] = d.pop("kind", None)
            out.update(d)
        return out

    def _fail_locked(self, where: str, exc: BaseException) -> None:
        self._errors = (self._errors + [f"{where}: {type(exc).__name__}: {exc}"[:300]])[-5:]

    def _fail(self, where: str, exc: BaseException) -> None:
        with self._state_lock:
            self._fail_locked(where, exc)

    def _fail_if_current(self, where: str, exc: BaseException,
                         gen: int | None, stop_ev: threading.Event | None) -> None:
        with self._state_lock:
            if gen is None or stop_ev is None or not self._is_stale(gen, stop_ev):
                self._fail_locked(where, exc)

    def _abort_session_if_current(self, gen: int, stop_ev: threading.Event,
                                  map_ev: threading.Event) -> None:
        """OR-20：感知线程异常退出时停止当前会话的其余线程，且绝不触碰已切换的新代会话。"""
        with self._state_lock:
            if gen != self._gen or stop_ev.is_set():
                return
            self._finalize_pending = True
            stop_ev.set()
            map_ev.set()

    def _halt(self, *, soft: bool = False, force: bool = False) -> None:
        self._last_sent_forward = False
        if not soft and self._arrival_tracker.active:
            self._arrival_tracker.interrupt_settle()
        if self._moving or force:
            self._moving = False
            try:
                if soft:
                    self._soft_stop_motion()
                else:
                    self._stop_motion()
            except Exception as exc:  # noqa: BLE001 - 停车失败要留痕，但不能让线程死掉
                self._fail("stop_motion", exc)

    # ---- 位姿 ----
    def _est(self, offset: np.ndarray | None = None) -> dict[str, Any]:
        with self._state_lock:
            T, at = self._pose, self._pose_at
            off = self._offset if offset is None else offset
            reloc_pending = self._respawn_reloc_pending
            reloc_failed = self._respawn_reloc_failed
        if reloc_pending:
            return {"state": "unknown", "reason": "respawn_relocalizing"}
        if reloc_failed:
            return {"state": "unknown", "reason": "respawn_reloc_failed"}
        # ⚠️ 这里的 max(0.0, ...) **不提供安全性**：max(0.0, 负数) 仍是 0.0，而 0.0 > 阈值
        # 依旧为假 —— 跨域负 age 照样永远判“新鲜”。它只让**报告出来的** age 非负。
        # 真正的防线是两端同域（_pose_at 与 _clock() 都是 perf_counter，见 __init__ 的 clock=
        # 与 _perception_loop 里 tick = _tk.actual）。若将来有人把某一侧换回 monotonic，
        # 这条守卫不会拦住，只能靠 tests/test_pacing_regression.py 的 `mocks_are_effective`
        # 与 status().rates.pacer 的实测值发现。
        if T is None or at is None or max(0.0, self._clock() - at) > self.cfg.pose_stale_s:
            return {"state": "unknown", "reason": "pose_stale"}
        s = self.cfg.world_scale
        x, y = T[0, 3] + off[0], T[1, 3] + off[1]
        return {"state": "localized", "xy": (float(x * s), float(y * s)),
                "theta": math.atan2(T[1, 0], T[0, 0]), "sigma_m": self.cfg.dr_sigma_m}

    # ---- 感知线程 ----
    def _perception_loop(self, gen: int | None = None, stop_ev: threading.Event | None = None,
                         stereo_q: queue.Queue[Any] | None = None,
                         map_ev: threading.Event | None = None) -> None:
        with self._state_lock:
            if gen is None:
                gen = self._gen
            if stop_ev is None:
                stop_ev = self._stop
            if stereo_q is None:
                stereo_q = self._stereo_q
            if map_ev is None:
                map_ev = self._map_event
        c = self.cfg
        s = c.world_scale
        try:
            sensors = self._sensors_factory()
            if self.before_sensors_open is not None:
                self.before_sensors_open()
            info = sensors.open()
        except Exception as exc:  # noqa: BLE001 - SteamVR 没开 / openvr 没装：如实报，不崩 backend
            self._fail_if_current("sensors_open", exc, gen, stop_ev)
            self._abort_session_if_current(gen, stop_ev, map_ev)
            return
        bl_raw = float(sensors.baseline_m)
        bl_finite = round(bl_raw, 4) if math.isfinite(bl_raw) else None
        bl = check_baseline(bl_raw, c)
        if isinstance(info, dict) and "baseline_m" in info and info["baseline_m"] is not None:
            try:
                info_bl = float(info["baseline_m"])
            except (TypeError, ValueError):
                info_bl = math.nan
            if not math.isfinite(info_bl):
                info = {**info, "baseline_m": None}
        with self._state_lock:
            if self._is_stale(gen, stop_ev):
                stale_open = True
            else:
                stale_open = False
                self._sensor_info = info
                self._baseline_check = bl
        if stale_open:
            try:
                sensors.close()
            except Exception as exc:  # noqa: BLE001
                self._fail_if_current("sensors_close", exc, gen, stop_ev)
            return
        mem = self._mem
        if mem is not None:
            # 基线不对的会话也记，但带实测基线：跨会话重定位只拿同基线的记忆比。
            mem.annotate(sensors=info, baseline_m=bl_finite, baseline_check=bl)
        # 需要彩色的有三处：记忆缩略图（要彩色）、录制存档（要与采集端同颜色空间）、
        # LAS2 后端（RGB 比 gray3 精度高 5.5–9.5% EPE）。
        # `read_stereo_rgb` 与 `read_stereo` 是**同一次采集**（只差一次 cvtColor），成本差可忽略。
        # 曾经这里只看 mem，于是“没有世界记忆”的会话录下的原图**永远只有灰度**，下游无法上色。
        raw_read_rgb = getattr(sensors, "read_stereo_rgb", None)
        has_rgb = callable(raw_read_rgb)
        if not has_rgb:
            self._disable_semantic_if_current(gen, stop_ev, "no_rgb_source")
        with self._state_lock:
            sem_active = self._semantic is not None
        need_rgb = (mem is not None or (self.recorder is not None and self.recorder.images)
                    or c.stereo_backend == "las2" or self.policy_frames or self.share_vision
                    or sem_active)
        read_rgb = raw_read_rgb if (need_rgb and has_rgb) else None
        if bl["ok"] is False:
            self._fail_if_current("baseline_mismatch", RuntimeError(
                f"measured {bl['measured_m']} m, expected {bl['expected_m']}±{bl['tol_m']} m "
                "(SteamVR 注册的 AnyaDance 驱动不是自编版？)"), gen, stop_ev)
        rec = self.recorder
        # 关键帧拍上的全部设备位姿 → devices.jsonl（只在录制时）。必须在感知线程读：
        # `_poses` 是本拍 hmd_rotation() 刚填的，与同拍双目帧同一时刻；交给双目线程就晚了。
        snap_devices = getattr(sensors, "snapshot_devices", None) if rec is not None else None
        if rec is not None:
            rec.line("events", {"kind": "sensors", "t": self._clock(), "info": info, "fx": sensors.fx,
                                "cx": sensors.cx, "cy": sensors.cy,
                                "baseline_m": bl_raw if math.isfinite(bl_raw) else None})
        osc_seen = -math.inf
        vert_seen = -math.inf
        vert_start = self._started_at if self._started_at is not None else -math.inf
        param_seen = 0
        matcher = None
        orb = None
        kf_id = -1
        policy = KeyframePolicy(c)
        with self._state_lock:
            if not self._is_stale(gen, stop_ev):
                self._kf_policy = policy
        last_kf_seq: int | None = None
        yaw_hist: list[tuple[float, float]] = []    # 近 ~0.25 s 的 (时刻, 展开 yaw)，算转速
        # 节拍器：绝对截止点，tick 取自 Tick.actual（perf_counter 域，与 self._clock 同域）。
        # 为什么不用 while + Event.wait：那会回到 62 ms（Event.wait 向上取整到 15.625 ms tick）。
        pacer = Pacer(hz=c.pose_hz, clock=self._clock, stop=stop_ev, name="pose")
        pacer.reset()
        # 双目门：绝对累加。相对累加（tick + period）在以实际 tick 为锚时，49.9 ms 的
        # 周期会把 0.1 s 向上取整成 3 个 tick = 6.73 Hz；绝对累加与 tick 无关，实测恒定 10.0 Hz。
        gate = Gate(period_s=c.stereo_period_s)
        gate.reset(self._clock())
        # trail 门同理：相对累加在 tick 与网格不同步时整拍取整，实测 798/800 个间隔
        # 是 0.25 s 而不是 0.2 s（4 Hz vs 5 Hz，与双目门同样的 20% 误差）。
        trail_gate = Gate(period_s=c.trail_period_s)
        trail_gate.reset(self._clock())
        period = 1.0 / c.pose_hz
        prev_yaw: float | None = None
        last_yaw_off = 0.0
        reloc_probe_at = -math.inf
        prev_tick = -math.inf
        none_streak = 0
        rebuild_attempts = 0
        dev_rebuild_attempts = 0
        needs_device_recreate = False
        reported_unavailable = False
        reported_cap = {False: False, True: False}

        def _sensors_has_null_device() -> bool:
            if not (hasattr(sensors, "_device") and hasattr(sensors, "_context")):
                return False
            return not (_has_d3d_ptr(getattr(sensors, "_device", None))
                        and _has_d3d_ptr(getattr(sensors, "_context", None)))

        def _attempt_stereo_rebuild(*, recreate_device: bool, reason: str,
                                    exc: BaseException | None = None) -> bool:
            nonlocal none_streak, rebuild_attempts, dev_rebuild_attempts, needs_device_recreate
            nonlocal reported_unavailable, matcher
            if self._is_stale(gen, stop_ev):
                return False
            if not recreate_device and (needs_device_recreate or _sensors_has_null_device()):
                recreate_device = True
            if recreate_device:
                needs_device_recreate = True
            rebuild_fn = getattr(sensors, "rebuild_eyes", None)
            if not callable(rebuild_fn):
                if not reported_unavailable:
                    reported_unavailable = True
                    self._fail_if_current(
                        "stereo_capture",
                        exc if exc is not None else RuntimeError(f"{reason}; rebuild_eyes unavailable"),
                        gen, stop_ev,
                    )
                return False
            cap = _STEREO_MAX_DEVICE_REBUILDS if recreate_device else _STEREO_MAX_REBUILDS
            used = dev_rebuild_attempts if recreate_device else rebuild_attempts
            if used >= cap:
                if not reported_cap[recreate_device]:
                    reported_cap[recreate_device] = True
                    self._fail_if_current(
                        "stereo_rebuild",
                        RuntimeError(
                            f"{reason}; rebuild cap exhausted ({used}/{cap}, recreate_device={recreate_device})"
                        ),
                        gen, stop_ev,
                    )
                return False
            if recreate_device:
                dev_rebuild_attempts += 1
            else:
                rebuild_attempts += 1
            try:
                ok = bool(rebuild_fn(recreate_device=recreate_device))
            except Exception as rb_exc:  # noqa: BLE001
                if _sensors_has_null_device():
                    needs_device_recreate = True
                self._fail_if_current(
                    "stereo_rebuild",
                    RuntimeError(
                        f"{reason}; rebuild_eyes(recreate_device={recreate_device}) raised: "
                        f"{type(rb_exc).__name__}: {rb_exc}"
                    ),
                    gen, stop_ev,
                )
                return False
            if self._is_stale(gen, stop_ev):
                return False
            if not ok:
                if _sensors_has_null_device():
                    needs_device_recreate = True
                self._fail_if_current(
                    "stereo_rebuild",
                    RuntimeError(f"{reason}; rebuild_eyes(recreate_device={recreate_device}) failed"),
                    gen, stop_ev,
                )
                return False
            if recreate_device:
                needs_device_recreate = _sensors_has_null_device()
            elif _sensors_has_null_device():
                needs_device_recreate = True
            none_streak = 0
            reported_unavailable = False
            matcher = None
            new_bl_raw = float(sensors.baseline_m)
            new_bl_finite = round(new_bl_raw, 4) if math.isfinite(new_bl_raw) else None
            new_bl = check_baseline(new_bl_raw, c)
            fx_v = float(sensors.fx)
            cx_v = float(sensors.cx)
            cy_v = float(sensors.cy)
            sz = getattr(sensors, "size", None)
            with self._state_lock:
                if self._is_stale(gen, stop_ev):
                    return False
                prev_sz = self._sensor_info.get("size") if isinstance(self._sensor_info, dict) else None
                self._stereo_none_streak = 0
                self._stereo_rebuilds += 1
                self._sensor_info = {
                    "size": list(sz) if sz is not None else prev_sz,
                    "fx": round(fx_v, 2) if math.isfinite(fx_v) else None,
                    "cx": round(cx_v, 2) if math.isfinite(cx_v) else None,
                    "cy": round(cy_v, 2) if math.isfinite(cy_v) else None,
                    "baseline_m": new_bl_finite,
                }
                self._baseline_check = new_bl
            if new_bl["ok"] is False:
                self._fail_if_current("baseline_mismatch", RuntimeError(
                    f"measured {new_bl['measured_m']} m, expected {new_bl['expected_m']}±{new_bl['tol_m']} m "
                    "(SteamVR 注册的 AnyaDance 驱动不是自编版？)"), gen, stop_ev)
            return True
        crashed = False
        try:
            for _tk in pacer.ticks():
                if _tk.stopped or self._is_stale(gen, stop_ev):
                    break
                tick = _tk.actual
                self._rate_pose.mark(tick)
                # 每 20 拍刷新一次遥测：status() 要在运行中就能读到，不能只在退出时写。
                if _tk.index % 20 == 0:
                    with self._state_lock:
                        if self._is_stale(gen, stop_ev):
                            break
                        self._pacer_telemetry["pose"] = pacer.telemetry()
                        self._pacer_telemetry["stereo_gate"] = gate.telemetry()
                        self._pacer_telemetry["trail_gate"] = trail_gate.telemetry()
                r = sensors.hmd_rotation()
                if self._is_stale(gen, stop_ev):
                    break
                if r is not None:
                    r_ob = hmd_to_base_rotation(r)
                    yaw_off = float(self._map_yaw_offset_rad)
                    if abs(yaw_off) > 1e-6:
                        r_ob = _rot_z_3x3(yaw_off) @ r_ob
                    if abs(yaw_off - last_yaw_off) > 1e-6:
                        prev_yaw = None
                        yaw_hist.clear()
                        last_yaw_off = yaw_off
                    hist = self._motion_history()
                    if rec is not None:
                        for o in hist:
                            ts = float(o.get("timestamp", -math.inf))
                            if ts > osc_seen:
                                osc_seen = ts
                                rec.line("osc", {"t": ts, "vx": o.get("velocity_x"), "vz": o.get("velocity_z")})
                        # 同一 bundle 的参数共用接收时刻，按 seq 去重。
                        for o in self._param_history():
                            seq = int(o.get("seq", 0))
                            if seq > param_seen:
                                param_seen = seq
                                rec.line("params", {"t": o.get("timestamp"), "n": o.get("name"), "v": o.get("value")})
                        # 2026-10-30: 同时记录 HMD 在追踪站立系里的**位置**（追踪米）。
                        # 这是唯一一条「位置直接读数」通道；其余位移全部来自 OSC 速度积分。
                        # 取不到就不写该字段：老数据没有，解析端必须容忍缺失。
                        _hmd = {"t": tick, "R": np.round(r_ob, 6)}
                        _hp = getattr(sensors, "last_hmd_position", None)
                        if _hp is not None:
                            _hmd["p"] = np.round(_hp, 6).tolist()
                        rec.line("hmd", _hmd)
                    # 无论是否录制都消费竖向历史：enable_vertical=False 时供离地门控跳过跳跃关键帧，
                    # enable_vertical=True 时喂给 DeadReckoner；落盘仅保留本会话开始后的新样本。
                    for o in self._vertical_history():
                        ts = float(o.get("timestamp", -math.inf))
                        if not math.isfinite(ts) or ts <= vert_seen:
                            continue
                        vert_seen = ts
                        src = o.get("source")
                        vy = o.get("velocity_y")
                        gr = o.get("grounded")
                        if src in ("Grounded", None) and gr is not None:
                            self._vert_grounded = bool(gr)
                            self._vert_grounded_at = ts
                        if src in ("VelocityY", None) and vy is not None:
                            vy_f = float(vy)
                            if math.isfinite(vy_f):
                                self._vert_vy = vy_f
                                self._vert_vy_at = ts
                        if rec is not None and ts >= vert_start:
                            rec.line("vert", {"t": ts, "src": src, "vy": vy, "g": gr})
                        if self.dr.enable_vertical and vy is not None and gr is not None:
                            self.dr._advance_z(max(min(float(ts), self._clock()),
                                                   self.dr.vy_at or float(ts)),
                                               float(vy) * self.dr.k)
                            self.dr.vy = float(vy) * self.dr.k
                            self.dr.vy_at = float(ts)
                            self.dr._grounded = bool(gr)
                    # 先喂朝向历史再积分：本帧 yaw 入历史后，区间中点一定能插到值
                    # （否则每帧都会退回"当前朝向"，等于没改）。
                    self.heading_track.push(tick, math.atan2(r_ob[1, 0], r_ob[0, 0]))
                    head = (self.heading_track.at if c.dr_heading_midpoint else None)
                    T = self.dr.update(tick, r_ob, hist, head)
                    yaw_now = math.atan2(T[1, 0], T[0, 0])
                    if prev_yaw is not None:
                        dyaw = math.degrees(_wrap(yaw_now - prev_yaw))
                        if abs(dyaw) > c.yaw_jump_dps * max(tick - prev_tick, period) + c.yaw_jump_min_deg:
                            with self._state_lock:
                                if self._is_stale(gen, stop_ev):
                                    break
                                self._yaw_jump_seq += 1
                                self._yaw_jumps = (self._yaw_jumps + [{
                                    "t_s": round(tick - (self._started_at or tick), 2),
                                    # 用已入队的号：局部 kf_id 在解耦分支永不递增，会永远记 -1
                            # （2026-10-24 审查发现，与 trail 是同一个根因）。
                            "delta_deg": round(dyaw, 1),
                            "keyframe": self._last_committed_kf,
                                    "odometry_m": round(self.dr.dist_m, 2),
                                    # 精确单位旋转 = 驱动收到了别的发送端的中立帧，不是 VRChat 转的。
                                    "neutral": bool(np.allclose(r_ob, np.eye(3), atol=1e-6))}])[-10:]
                    yaw_hist.append((tick, yaw_now if not yaw_hist else
                                     yaw_hist[-1][1] + _wrap(yaw_now - yaw_hist[-1][1])))
                    while len(yaw_hist) > 2 and tick - yaw_hist[1][0] >= 0.25:
                        yaw_hist.pop(0)
                    prev_yaw, prev_tick = yaw_now, tick
                    with self._state_lock:
                        if self._is_stale(gen, stop_ev):
                            break
                        self._pose, self._pose_at = T, tick
                    self._update_fall_state(tick, T)
                    # trail 挂到「最近一个**已入队**的关键帧」上（_last_committed_kf 由
                    # _commit_keyframe 在同一临界区里发布）。
                    # ⚠️ 两个坑都踩过（2026-10-24）：
                    #   ① 用局部 kf_id —— 解耦分支在下面 continue 掉了，它永远 -1 ⇒ 一次都不写；
                    #   ② 用 _kf_next_id-1 —— 那是**正在提交**的那帧，mapper 里还没有，
                    #      add_trail 的 `if k not in self._pose: return` 会静默丢弃；
                    #      且 inline 路径根本不递增 _kf_next_id，kid 恒为 -1 ⇒ 一条都不写。
                    if trail_gate.due(tick):
                        with self._state_lock:
                            if self._is_stale(gen, stop_ev):
                                break
                            kid = self._last_committed_kf
                            if kid >= 0 and not (self._fall_active or self._respawn_reloc_pending or self._respawn_reloc_failed):
                                self._pending.append(("trail", (kid, T.copy(), self.dr.dist_m, tick)))
                    if gate.due(tick):
                        t0 = time.perf_counter()
                        left_rgb = None
                        # ⚠️ `rgb` 必须每轮先置 None 再赋：下面存档原图要读它，
                        # 而在 `read_rgb is None` 的路径上原来根本不绑定这个名字 ——
                        # 直接用就是 NameError，还被感知线程的兜底 except 吃掉，
                        # 表现成“关键帧一个都不落”。
                        rgb = None
                        try:
                            if read_rgb is not None:
                                rgb = read_rgb()
                                pair = rgb
                                left_rgb = None if rgb is None else rgb[0]
                            else:
                                pair = sensors.read_stereo()
                        except Exception as exc:  # noqa: BLE001
                            dev_removed_cls, desc_changed_cls = _mirror_error_types()
                            if isinstance(exc, dev_removed_cls):
                                if self._is_stale(gen, stop_ev):
                                    break
                                hr = getattr(exc, "hr", None)
                                reason_code = getattr(exc, "reason", None)
                                hr_s = f"0x{int(hr) & 0xFFFFFFFF:08x}" if isinstance(hr, int) else repr(hr)
                                rs_s = (f"0x{int(reason_code) & 0xFFFFFFFF:08x}"
                                        if isinstance(reason_code, int) else repr(reason_code))
                                _attempt_stereo_rebuild(
                                    recreate_device=True,
                                    reason=f"D3D11 device removed (hr={hr_s}, reason={rs_s}): {exc}",
                                    exc=exc,
                                )
                                continue
                            if isinstance(exc, desc_changed_cls):
                                if self._is_stale(gen, stop_ev):
                                    break
                                _attempt_stereo_rebuild(
                                    recreate_device=False,
                                    reason=f"mirror descriptor changed: {exc}",
                                    exc=exc,
                                )
                                continue
                            raise
                        if self._is_stale(gen, stop_ev):
                            break
                        if pair is None:
                            none_streak += 1
                            with self._state_lock:
                                if self._is_stale(gen, stop_ev):
                                    break
                                self._stereo_none_streak = none_streak
                            thresh = max(1, int(_STEREO_NONE_REBUILD_THRESHOLD))
                            if none_streak >= thresh and none_streak % thresh == 0:
                                _attempt_stereo_rebuild(
                                    recreate_device=needs_device_recreate or _sensors_has_null_device(),
                                    reason=f"stereo read returned None {none_streak} times consecutively",
                                )
                            continue
                        if none_streak != 0 or reported_unavailable:
                            none_streak = 0
                            reported_unavailable = False
                            with self._state_lock:
                                if self._is_stale(gen, stop_ev):
                                    break
                                self._stereo_none_streak = 0
                        if left_rgb is not None:
                            with self._state_lock:
                                if self._is_stale(gen, stop_ev):
                                    break
                                self._policy_hist.append((tick, left_rgb))
                            # 训练混合 VLA 时必须知道“当时 A* 给了什么先验”，不能在
                            # 离线阶段用未来真实轨迹倒推一条看似正确的路径。和图像共用
                            # 同一个 tick，且把无定位/过期状态也落盘，供训练做失效增强。
                            if rec is not None:
                                try:
                                    _guide = self.policy_guidance(steps=3, step_m=0.8)
                                    _path = _guide.get("path")
                                    rec.line("astar_guidance", {
                                        "t": tick,
                                        "requested": bool(_guide.get("requested", False)),
                                        "control_mode": _guide.get("control_mode", "unknown"),
                                        "valid": bool(_guide.get("valid", False)),
                                        "waypoint": list(_guide.get("waypoint") or (0.0, 0.0)),
                                        "path": (None if _path is None else [
                                            [float(p[0]), float(p[1])] for p in _path
                                            if isinstance(p, (list, tuple)) and len(p) >= 2]),
                                        "mode": int(_guide.get("mode", 0) or 0),
                                        "confidence": _guide.get("confidence"),
                                        "pose_age_s": _guide.get("pose_age_s"),
                                        "sigma_m": _guide.get("sigma_m"),
                                        "reason": _guide.get("reason"),
                                        "source": _guide.get("source", "astar_navmesh"),
                                    })
                                except Exception as exc:  # noqa: BLE001 - 录制不能拖垮感知
                                    self._fail("record_astar_guidance", exc)
                        if self._is_stale(gen, stop_ev):
                            break
                        if pair is not None:
                            dash_fn = getattr(sensors, "is_dashboard_visible", None)
                            dash_vis = False
                            if callable(dash_fn):
                                try:
                                    dash_vis = bool(dash_fn())
                                except Exception:  # noqa: BLE001
                                    dash_vis = False
                            if self._dashboard_visible and not dash_vis:
                                self.dashboard_auto_close.reset()
                            self._dashboard_visible = dash_vis
                            if self.share_vision:
                                from .openvr_source import vrchat_scene
                                visible = (not dash_vis and left_rgb is not None
                                           and vrchat_scene(getattr(sensors, "_compositor", None)))
                                with self._state_lock:
                                    if self._is_stale(gen, stop_ev):
                                        break
                                    self._vision_sample = None
                                    if visible:
                                        width = left_rgb.shape[1]
                                        self._vision_sample = (tick, left_rgb, (sensors.fx / width, sensors.cx / width))
                            if dash_vis:
                                self.dashboard_auto_close.on_visible(tick, lambda: sensors.dashboard_command(), stop_ev)
                                # SteamVR Dashboard 悬浮窗会直接覆盖在镜像眼画面上（实测 20261219_001359
                                # 打出 1.5–3.4 万个近带假障碍点）：跳过 LAS2、近距避障与关键帧入图，
                                # 并由 _control_step 以 drive_block="dashboard_visible" 安全停车。
                                with self._state_lock:
                                    if self._is_stale(gen, stop_ev):
                                        break
                                    self._near, self._near_pts = False, 0
                                    self._near_eye_since = None
                                    self._near_defer_pivot = False
                                yaw_d = math.atan2(r_ob[1, 0], r_ob[0, 0])
                                if policy.decide(tick, T[:2, 3], yaw_d, 0.0) is not None:
                                    policy.undo()
                                    self._kf_dashboard_skipped += 1
                                self._rate_stereo.mark(tick)
                                continue
                            # 双目/关键帧优先用与镜像纹理同帧的合成器 m_HmdPose 旋转，
                            # 不可用或与本拍 r_ob 夹角超过 _FT_MAX_ANGLE_DEG 时回退到 hmd_rotation()（predict=0.0）；
                            # DeadReckoner / self._pose / 控制回路仍保持最新 r_ob / T。
                            r_img_raw = getattr(sensors, "last_stereo_rotation", None)
                            r_img = None
                            if r_img_raw is not None:
                                cand = hmd_to_base_rotation(r_img_raw)
                                if abs(yaw_off) > 1e-6:
                                    cand = _rot_z_3x3(yaw_off) @ cand
                                raw_cos = 0.5 * (float(np.trace(cand.T @ r_ob)) - 1.0)
                                if np.all(np.isfinite(cand)) and math.isfinite(raw_cos):
                                    cos_a = max(-1.0, min(1.0, raw_cos))
                                    if math.degrees(math.acos(cos_a)) <= _FT_MAX_ANGLE_DEG:
                                        r_img = cand
                            r_img_used_ft = r_img is not None
                            if r_img_used_ft:
                                self._ft_used += 1
                            else:
                                r_img = r_ob
                                self._ft_fallback += 1
                            rot_src = "frame_timing" if r_img_used_ft else "hmd"
                            img_age_snap = (getattr(sensors, "last_stereo_img_age_s", None)
                                            if r_img_used_ft else None)
                            ft_ts_snap = (getattr(sensors, "last_stereo_ft_ts", None)
                                          if r_img_used_ft else None)
                            dist_snap = float(self.dr.dist_m)
                            # OR-11 / yaw_jump 因果序号：均在采集拍立刻捕获，避免异步消费时
                            # 读到 OSC 恢复后的新 self.dr 或跨跳变错位。
                            pose_trust_snap = self._pose_trust(tick)
                            jump_seq_snap = int(self._yaw_jump_seq)
                            T_img = T.copy()
                            T_img[:3, :3] = r_img
                            extreme_pose, extreme_reason = self._is_extreme_hmd_pose(r_img, sensors, tick)
                            self._extreme_pose_reason = extreme_reason
                            hand_caps = self._capture_self_hand_capsules(sensors)
                            if c.decoupled:
                                # 只交接，不在这里算视差（见 _stereo_worker_loop）。
                                # 关键帧判定也在这里做：它按 tick 算位移/转角/时长，
                                # 必须在位姿线程的时钟上。切点一并算好递过去。
                                yaw = math.atan2(r_img[1, 0], r_img[0, 0])
                                (t_a, y_a), (t_b, y_b) = yaw_hist[0], yaw_hist[-1]
                                rate = math.degrees(y_b - y_a) / (t_b - t_a) if t_b > t_a else 0.0
                                self._last_yaw_rate_dps = float(rate)
                                with self._state_lock:
                                    if self._is_stale(gen, stop_ev):
                                        break
                                    undo_seq = self._policy_undo_seq
                                    if undo_seq is not None:
                                        self._policy_undo_seq = None
                                if undo_seq is not None and undo_seq == last_kf_seq:
                                    policy.undo()
                                    last_kf_seq = None
                                if self._fall_active:
                                    kf_kind = None
                                elif self._respawn_reloc_pending or self._respawn_reloc_failed:
                                    probe_dt = 0.45 if self._respawn_reloc_pending else 1.5
                                    if (tick - reloc_probe_at) >= probe_dt:
                                        kf_kind = "new"
                                        reloc_probe_at = tick
                                    else:
                                        kf_kind = None
                                else:
                                    kf_kind = policy.decide(tick, T[:2, 3], yaw, rate)
                                    if kf_kind is not None and not c.enable_vertical and self._is_airborne(tick):
                                        policy.undo()
                                        kf_kind = None
                                        self._kf_airborne_skipped += 1
                                    elif kf_kind is not None and extreme_pose:
                                        # 头显大倾角（>40° 如平躺看天花板/深鞠躬）、低蹲/躺卧（<0.72×站立高）或
                                        # 大幅房间偏移（>0.40 m，SLAM DR 未叠加 playspace 平移）时暂停关键帧入图。
                                        policy.undo()
                                        kf_kind = None
                                        self._kf_extreme_pose_skipped += 1
                                self._stereo_seq += 1
                                # 交给实际使用灰度的后端按需转换，丢弃的帧不做转换。
                                # 末尾附带采集时刻的 yaw_rate_dps，避免异步消费时读到 ~80 ms 后的新值。
                                job = (self._stereo_seq, tick, pair[0], pair[1],
                                       None,
                                       rgb, r_img, sensors.fx, sensors.cx, sensors.cy,
                                       sensors.baseline_m, kf_kind, T_img, dist_snap,
                                       float(rate), rot_src, pose_trust_snap, jump_seq_snap,
                                       img_age_snap, ft_ts_snap, hand_caps)
                                if self._is_stale(gen, stop_ev):
                                    break
                                if self._offer_stereo(job, kf_kind is not None, stereo_q=stereo_q):
                                    if kf_kind is not None:
                                        last_kf_seq = self._stereo_seq
                                        # devices 行只给真送进双目线程的关键帧写：被丢的拍不留孤行。
                                        if snap_devices is not None:
                                            snap_devices = self._record_devices(rec, snap_devices, tick)
                                elif kf_kind is not None:
                                    policy.undo()     # 没送到 ⇒ 当没取过，下一拍再判
                                self._rate_stereo.mark(tick)
                                continue
                            if matcher is None:
                                if self._is_stale(gen, stop_ev):
                                    break
                                matcher = self._make_matcher(sensors.fx, gen=gen, stop_ev=stop_ev)
                                if self._is_stale(gen, stop_ev):
                                    break
                            # 内联路径实际只跑 SGBM（_make_matcher 不许 las2 走内联），分支留着防配置漂移。
                            if rgb is not None and matcher.describe()["kind"] == "las2":
                                disp = matcher.compute(rgb[0], rgb[1])
                            else:
                                pair = _gray_pair(*pair)
                                disp = matcher.compute(pair[0], pair[1])
                            if self._is_stale(gen, stop_ev):
                                break
                            # 深度上限 = 建图视距：水平半径 ≥ 前向深度，再远的点建图也会丢。
                            pts = stereo_points(pair[0], pair[1], fx=sensors.fx, cx=sensors.cx, cy=sensors.cy,
                                                baseline_m=sensors.baseline_m, disp=disp,
                                                max_range_m=c.mapper.range_m)
                            if c.self_hand_cull and hand_caps:
                                pts, self_culled = clip_self_hand_points(pts, hand_caps)
                            else:
                                self_culled = 0
                            stop_hw = min(c.radius_m, 0.26) if c.local_avoid else c.radius_m
                            pts_eff, m_clr, mirror_suppress_orb = self._apply_live_mirror_guard(
                                pts, T_img, r_img, stop_hw=stop_hw, scale=s,
                            )
                            near, n, clr, fsafe = _stereo_safety(
                                pts_eff, r_img, c, cam_h=self._cam_h, scale=s, stop_hw=stop_hw,
                                mirror_clearance=m_clr)
                            near, n, clr = self._filter_live_stereo_safety(
                                raw_near=near, raw_pts=n, raw_clr=clr, tick=tick,
                                pts_eff=pts_eff, r_ob=r_img, left_img=pair[0], right_img=pair[1],
                                stop_hw=stop_hw, scale=s, self_culled=self_culled,
                            )
                            yaw = math.atan2(r_img[1, 0], r_img[0, 0])
                            (t_a, y_a), (t_b, y_b) = yaw_hist[0], yaw_hist[-1]
                            rate = math.degrees(y_b - y_a) / (t_b - t_a) if t_b > t_a else 0.0
                            self._last_yaw_rate_dps = float(rate)
                            if self._fall_active:
                                kf_kind = None
                            elif self._respawn_reloc_pending or self._respawn_reloc_failed:
                                probe_dt = 0.45 if self._respawn_reloc_pending else 1.5
                                if (tick - reloc_probe_at) >= probe_dt:
                                    kf_kind = "new"
                                    reloc_probe_at = tick
                                else:
                                    kf_kind = None
                            else:
                                kf_kind = policy.decide(tick, T[:2, 3], yaw, rate)
                                if kf_kind is not None and not c.enable_vertical and self._is_airborne(tick):
                                    policy.undo()
                                    kf_kind = None
                                    self._kf_airborne_skipped += 1
                                elif kf_kind is not None and extreme_pose:
                                    policy.undo()
                                    kf_kind = None
                                    self._kf_extreme_pose_skipped += 1
                            if kf_kind is not None:
                                pair = _gray_pair(*pair)
                            if kf_kind is not None and not stereo_lr_consistent(pair[0], pair[1])[0]:
                                policy.undo()
                                kf_kind = None
                                self._kf_lr_mismatch_skipped += 1
                            inline_fp = None
                            if kf_kind is not None:
                                inline_fp = stereo_frame_fingerprint(pair[0], pair[1])
                                if (kf_kind != "refresh" and inline_fp is not None
                                        and inline_fp == self._last_kf_stereo_fp):
                                    policy.undo()
                                    kf_kind = None
                                    self._kf_frozen_frame_skipped += 1
                            new_kf = kf_kind is not None
                            if new_kf and snap_devices is not None:
                                snap_devices = self._record_devices(rec, snap_devices, tick)
                            feat = None
                            if new_kf and (self.loops is not None or mem is not None):
                                if mirror_suppress_orb:
                                    self._mirror_kf_feats_suppressed += 1
                                else:
                                    # 同一张视差图给 ORB 点深度；只在关键帧上做，约 6 ms。
                                    if orb is None:
                                        orb = cv2.ORB_create(nfeatures=c.loop.orb_features)
                                    feat = extract_features(pair[0], disp, fx=sensors.fx, cx=sensors.cx,
                                                            cy=sensors.cy, baseline_m=sensors.baseline_m,
                                                            orb=orb, max_depth_m=c.loop.max_depth_m)
                            near_state = (near, n, tick, (time.perf_counter() - t0) * 1000.0)
                            self._rate_stereo.mark(tick)
                            with self._state_lock:
                                if self._is_stale(gen, stop_ev):
                                    break
                                self._publish_stereo_safety_locked(near, n, clr, fsafe, tick)
                                self._stereo_ms = near_state[3]
                                self._self_hand_culled_pts = int(self_culled)
                                self._self_hand_capsules_n = len(hand_caps)
                                if self_culled > 0:
                                    self._self_hand_culled_frames += 1
                                self._stereo_pts_snap = (
                                    tick,
                                    pts_eff[::4] if len(pts_eff) > 4000 else pts_eff,
                                    (float(sensors.fx), float(sensors.cx), float(sensors.cy),
                                     int(pair[0].shape[1]), int(pair[0].shape[0])),
                                )
                            if new_kf:
                                if inline_fp is not None:
                                    self._last_kf_stereo_fp = inline_fp
                                self._commit_keyframe(kf_id, pts, T_img, feat, tick, kf_kind,
                                                      mem, left_rgb, rgb, pair,
                                                      intr=(float(sensors.fx), float(sensors.cx), float(sensors.cy),
                                                            int(pair[0].shape[1]), int(pair[0].shape[0])),
                                                      yaw_rate_dps=float(rate),
                                                      dist_m=dist_snap,
                                                      rot_src=rot_src,
                                                      pose_trust=pose_trust_snap,
                                                      yaw_jump_seq=jump_seq_snap,
                                                      img_age_s=img_age_snap,
                                                      ft_ts=ft_ts_snap,
                                                      gen=gen, stop_ev=stop_ev, map_ev=map_ev)
                                kf_id += 1
        except OSError as exc:  # noqa: BLE001 - 原生层崩（SteamVR 被关掉/退出）走这里
            # 本地 VR 上下文已失效，本场不可能自愈：把话说到"该怎么办"，并保留原始错误文本。
            self._fail_if_current("perception", RuntimeError(_steamvr_failed(exc)), gen, stop_ev)
            crashed = True
        except Exception as exc:  # noqa: BLE001 - 线程死了控制线程会因位姿过期而停车
            self._fail_if_current("perception", exc, gen, stop_ev)
            crashed = True
        finally:
            try:
                with self._state_lock:
                    if gen == self._gen:
                        self.dashboard_auto_close.reset()
                    if not self._is_stale(gen, stop_ev):
                        self._dashboard_visible = False
                        self._vision_sample = None
                        self._pacer_telemetry["pose"] = pacer.telemetry()
                        self._pacer_telemetry["stereo_gate"] = gate.telemetry()
                        self._pacer_telemetry["trail_gate"] = trail_gate.telemetry()
                try:
                    sensors.close()
                except Exception as exc:  # noqa: BLE001
                    self._fail_if_current("sensors_close", exc, gen, stop_ev)
            finally:
                if crashed:
                    self._abort_session_if_current(gen, stop_ev, map_ev)

    def _record_devices(self, rec: "SessionRecorder", snap: Any, tick: float) -> Any:
        """写一行 devices.jsonl；``t`` 与该关键帧 events.jsonl 的 ``t`` 逐位相同（同一个 tick），按它配对。

        解耦路径的关键帧号要到双目线程才分配，这里拿不到，所以只靠 ``t`` 配对；
        只在关键帧**真进了双目队列**之后才写（见 ``_offer_stereo``），所以不再有孤行；
        2026-10-25 之前的录制（如 20261025_202630）丢帧会留孤行，离线按 ``t`` 配不上就跳过。
        读失败只停这一路（返回 None），不影响导航和其它录制。
        """
        try:
            rec.line("devices", {"t": tick, "d": snap()})
            return snap
        except Exception as exc:  # noqa: BLE001
            self._fail("record_devices", exc)
            return None

    def _commit_keyframe(self, kf_id: int, pts: Any, T: np.ndarray, feat: Any, tick: float,
                         kf_kind: str, mem: Any, left_rgb: Any, rgb: Any, pair: Any,
                         *, intr: tuple[float, float, float, int, int] | None = None,
                         yaw_rate_dps: float | None = None,
                         dist_m: float | None = None,
                         rot_src: str = "hmd",
                         pose_trust: tuple[float | None, bool] | None = None,
                         yaw_jump_seq: int = 0,
                         img_age_s: float | None = None,
                         ft_ts: float | None = None,
                         gen: int | None = None, stop_ev: threading.Event | None = None,
                         map_ev: threading.Event | None = None) -> None:
        """关键帧入队。内联与解耦两条路径共用，保证行为逐位相同。"""
        with self._state_lock:
            if gen is not None and stop_ev is not None and self._is_stale(gen, stop_ev):
                return
            thumb = None
            if mem is not None:
                src = left_rgb if left_rgb is not None else pair[0]
                thumb = make_thumbnail(src, mem.cfg.thumb_width)
            imgs = None
            if self.recorder is not None and self.recorder.images:
                imgs = ((rgb[0].copy(), rgb[1].copy()) if rgb is not None
                        else (pair[0].copy(), pair[1].copy()))
            yr_val = self._last_yaw_rate_dps if yaw_rate_dps is None else float(yaw_rate_dps)
            ft_thr = (max(float(self.cfg.kf_defer_dps), _FT_FAST_TURN_DPS)
                      if str(rot_src) == "frame_timing"
                      else float(self.cfg.kf_defer_dps))
            fast_turn = (not math.isfinite(yr_val)) or abs(yr_val) > ft_thr
            sem_payload = None
            if self._semantic is not None and kf_kind != "refresh":
                s_rgb = left_rgb if left_rgb is not None else (rgb[0] if rgb is not None else None)
                if s_rgb is not None and intr is not None:
                    sem_payload = (s_rgb.copy(), intr, yr_val)
            dist_val = self.dr.dist_m if dist_m is None else float(dist_m)
            trust_val = (
                self._pose_trust(tick) if pose_trust is None
                else (None if pose_trust[0] is None else float(pose_trust[0]), bool(pose_trust[1]))
            )
            img_age_val = _finite_float_or_none(img_age_s)
            ft_ts_val = _finite_float_or_none(ft_ts)
            self._pending.append(("kf", (kf_id, pts, T.copy(), dist_val, feat, tick,
                                         kf_kind == "refresh", thumb, imgs, sem_payload, fast_turn,
                                         str(rot_src), trust_val, int(yaw_jump_seq),
                                         img_age_val, ft_ts_val)))
            # 发布「已入队」的关键帧号：它与上面的 append 在同一个临界区里，且排在任何
            # 后续 trail 入队之前 ⇒ 建图线程按 _pending 顺序必先见到 kf、再见 trail。
            # trail 必须挂这个号，不能挂 _kf_next_id-1（那是**正在提交**的那一帧，
            # mapper 里还没有它，add_trail 会静默丢弃），也不能挂局部 kf_id（解耦路径
            # 永远停在 -1，inline 路径又根本不递增 _kf_next_id）。
            if not (self._fall_active or self._respawn_reloc_pending or self._respawn_reloc_failed):
                self._last_committed_kf = int(kf_id)
        (self._map_event if map_ev is None else map_ev).set()

    def _reset_avoid(self) -> None:
        self._avoid_stopped = False
        self._avoid_waiting_near = False
        self._avoid_pivot_locked = False
        self._avoid_pivot_since = -math.inf
        self._avoid_pivot_used = False
        self._avoid_clear_until = -math.inf
        self._avoid_clear_dir = 0.0
        self._avoid_clear_xy = None
        self._avoid_osc_times.clear()
        self._avoid_osc_xy = None
        self._avoid_osc_cooldown_until = -math.inf
        self._avoid_bias_ema = 0.0
        self._blind_exit_origin = None
        self._blind_exit_since = -math.inf
        self._blind_exit_scan_since = -math.inf
        self._blind_exit_done_at = -math.inf
        self._blind_exit_done_updates = -1
        self._blind_exit_done_kf = -1
        self._obs_esc_origin = None
        self._obs_esc_since = -math.inf
        self._obs_esc_scan_since = -math.inf
        self._obs_esc_req_at = 0.0
        self._obs_esc_done_at = -math.inf
        self._obs_esc_done_updates = -1
        self._obs_esc_done_kf = -1
        self._push_stall_origin = None
        self._push_stall_s = 0.0
        self._push_stall_prev_t = -math.inf

    def _update_fall_state(self, tick: float, T_dr: np.ndarray) -> None:
        """检测持续自由落体（掉出地图）与落地/重生事件，避免污染既有地图并触发重定位。

        阈值依据 20261218_103650 实测（781 帧/473 m 正常行走：最长离地 0.478 s、最低 vy = -2.834 m/s）：
        仅在 ``air_s >= 1.0 且 min_vy <= -4.5`` 或 ``air_s >= 2.0`` 或 ``min_vy <= -6.5`` 时判为跌落，
        避免把正常跳跃/下台阶误判为掉出地图。
        """
        g = self._vert_grounded
        g_age = tick - self._vert_grounded_at
        vy = float(self._vert_vy) if math.isfinite(self._vert_vy) else 0.0
        vy_age = tick - self._vert_vy_at
        if g is None or g_age < -0.5:
            return
        s = self.cfg.world_scale
        if g is True:
            if self._fall_active:
                self._on_respawn_landed(tick)
                return
            self._ungrounded_since = None
            self._fall_min_vy = 0.0
            if abs(vy) < 1.5 and not (self._respawn_reloc_pending or self._respawn_reloc_failed):
                with self._state_lock:
                    off = self._offset
                wx = float(T_dr[0, 3] + off[0]) * s
                wy = float(T_dr[1, 3] + off[1]) * s
                if math.isfinite(wx) and math.isfinite(wy):
                    self._last_grounded_xy = (wx, wy)
                    self._last_grounded_fwd = (float(T_dr[0, 0]), float(T_dr[1, 0]))
            return
        # g is False（离地）：Grounded 为变化驱动，长下落期间可长达十几秒不重发，
        # 仅当近期仍在接收 VelocityY 或已处于 fall_active / 3 s 窗内时视为有效。
        if g_age > 20.0 or (g_age > 3.0 and not self._fall_active and vy_age > 3.0):
            self._ungrounded_since = None
            return
        if self._ungrounded_since is None:
            self._ungrounded_since = tick
            self._fall_min_vy = vy
            horiz_v = float(np.hypot(*self.dr._v))
            with self._state_lock:
                off_a = self._offset
            self._airborne_events.append({
                "t_s": round(max(0.0, tick - (self._started_at or tick)), 3),
                "vy_mps": round(vy, 3),
                "horiz_speed_mps": round(horiz_v, 3),
                "xy_m": [
                    round(float(T_dr[0, 3] + off_a[0]) * s, 3),
                    round(float(T_dr[1, 3] + off_a[1]) * s, 3),
                ],
            })
        else:
            self._fall_min_vy = min(self._fall_min_vy, vy)
        air_s = tick - self._ungrounded_since
        if not self._fall_active:
            if (air_s >= 1.0 and self._fall_min_vy <= -4.5) or air_s >= 2.0 or self._fall_min_vy <= -6.5:
                with self._state_lock:
                    self._fall_active = True
                    self._fall_pre_xy = self._last_grounded_xy
                    self._fall_pre_fwd = self._last_grounded_fwd
        else:
            # 兜底：若重生瞬间丢了 Grounded=True 的 UDP 包，但 VelocityY 已从高速下落骤停回 0
            if (air_s >= 1.2 and self._fall_min_vy <= -6.5 and abs(vy) <= 0.3
                    and self._vert_vy_at > self._ungrounded_since + 0.5):
                self._vert_grounded = True
                self._vert_grounded_at = tick
                self._on_respawn_landed(tick)

    def _on_respawn_landed(self, tick: float) -> None:
        """跌落后落地/重生：停车、取消旧目标、将跌落前悬崖标为本会话 OCC 危险区，并进入原地视觉重定位。"""
        pre_xy = self._fall_pre_xy or self._last_grounded_xy
        pre_fwd = self._fall_pre_fwd or self._last_grounded_fwd
        min_vy = float(self._fall_min_vy)
        self._ungrounded_since = None
        self._fall_min_vy = 0.0
        with self._nav_lock:
            was_explore = (self.session.mode == "explore")
            has_map = len(self.mapper) > 0
            if pre_xy is not None:
                fx, fy = pre_fwd if pre_fwd is not None else (0.0, 0.0)
                fn = math.hypot(fx, fy)
                r_hz = 0.55
                off = r_hz + float(self.cfg.radius_m) + 0.15
                hx = pre_xy[0] + (fx / fn * off if fn > 1e-6 else 0.0)
                hy = pre_xy[1] + (fy / fn * off if fn > 1e-6 else 0.0)
                self.session.add_fall_hazard(hx, hy, r_hz)
            hz_cnt = len(self.session._fall_hazards)
            self.session.cancel()
            self._active_landmark = None
            self._route_look_at = None
            self._landmark_fallback_tried = False
            self._avoid_reset_gen += 1
            self._nav_goal_id = 0
            self._nav_goal_kind = "idle"
            self._arrival_tracker.reset()
            with self._state_lock:
                self._locomotion_snapshot = None
                self._fall_active = False
                self._fall_hazards_count = hz_cnt
                self._respawn_count += 1
                self._yaw_jump_seq += 1
                can_reloc = bool(self.loops is not None and has_map)
                self._respawn_reloc_pending = can_reloc
                self._respawn_reloc_failed = not can_reloc
                self._respawn_reloc_since = tick
                self._respawn_reloc_resume_explore = was_explore
                self._reloc_probes = 0
                self._reloc_fail_dist0 = float(self.dr.dist_m)
                self._reloc_fail_probes_after_move = 0
                self._reloc_fail_manual_dragged = False
                self._last_respawn = {
                    "t_s": round(tick - (self._started_at or tick), 2),
                    "min_vy": round(min_vy, 2),
                    "pre_xy_m": None if pre_xy is None else [round(pre_xy[0], 2), round(pre_xy[1], 2)],
                    "state": "relocalizing" if can_reloc else "failed",
                    "probes": 0,
                }
        self._blind_exit_used = False
        self._obs_esc_used = False
        self._reset_avoid()
        self._halt()
        self._request_map_update()

    def _is_airborne(self, tick: float) -> bool:
        """enable_vertical=False 时，基于近期 OSC Grounded/VelocityY 判定是否处于离地或剧烈垂向运动。

        设有限时间窗（Grounded=False 有效 3.0 s、|vy|>0.5 有效 0.35 s，容忍 0.5 s 亚拍偏移），
        避免丢 UDP 落地包或陈旧样本永久锁死关键帧；连续下落时 VelocityY 会持续刷新时间戳。
        """
        g_age = tick - self._vert_grounded_at
        if self._vert_grounded is False and -0.5 <= g_age <= 3.0:
            return True
        vy = self._vert_vy
        vy_age = tick - self._vert_vy_at
        if math.isfinite(vy) and abs(vy) > 0.5 and -0.5 <= vy_age <= 0.35:
            return True
        return False

    def _is_extreme_hmd_pose(self, r_ob: np.ndarray, sensors: Any, tick: float) -> tuple[bool, str | None]:
        """判定当前 HMD 姿态是否处于极端倾角、低蹲/躺卧或大幅房间偏移状态。

        任一条件触发时应暂停关键帧入图：
        1. ``r_ob[2, 2] < cos(40°)``：俯仰/滚转合倾角超过 40°（平躺看天花板、深鞠躬、翻滚）；
        2. ``hmd_y < 0.72 * standing_ref_y``：高度显著低于站立参考（建图按固定站立 ``cam_h`` 投影，低头会错移地/墙高程）；
        3. ``hypot(dx, dz) > 0.40 m``：相对站立参考水平偏移过大（``DeadReckoner`` 未叠加 SteamVR 房间平移，防重影墙）。
        """
        cos_tilt = float(r_ob[2, 2])
        if not math.isfinite(cos_tilt) or cos_tilt < _EXTREME_TILT_COS:
            return True, "extreme_tilt"

        hp_raw = getattr(sensors, "last_hmd_position", None)
        if hp_raw is not None:
            try:
                hp = np.asarray(hp_raw, dtype=float).reshape(3)
            except (TypeError, ValueError):
                hp = None
            if hp is not None and bool(np.all(np.isfinite(hp))):
                airborne = self._is_airborne(tick)
                ref = self._hmd_standing_ref
                if ref is None:
                    # 仅在站直且未离地（倾角 <= ~25°、头高 >= 0.6 m）时锁定站立参考，避免平躺/深蹲启动锁错基准。
                    if cos_tilt >= 0.90 and float(hp[1]) >= 0.60 and not airborne:
                        self._hmd_standing_ref = hp.copy()
                        ref = self._hmd_standing_ref
                elif cos_tilt >= 0.94 and not airborne and float(hp[1]) > float(ref[1]) + 0.10:
                    # 若启动时略微弯腰锁低了参考，站直后自动抬升到真实站立高度。
                    self._hmd_standing_ref = hp.copy()
                    ref = self._hmd_standing_ref

                if ref is not None:
                    if float(hp[1]) < float(ref[1]) * _EXTREME_LOW_HEAD_RATIO:
                        self._hmd_offset_steady_pos = None
                        self._hmd_offset_steady_since = -math.inf
                        return True, "low_head"
                    if math.hypot(float(hp[0] - ref[0]), float(hp[2] - ref[2])) > _EXTREME_ROOMSCALE_OFFSET_M:
                        # 短暂大跨步/翻滚/转身偏移立即暂停建图；若在站直落地状态下于新 playspace 位置
                        # 连续稳定停留 >= 3.0 s（如用户手动 Space Drag 拖出或 ARDY 重心归位），自动重锚参考点，
                        # 避免后续全部关键帧被永久跳过。
                        if cos_tilt >= 0.90 and float(hp[1]) >= 0.60 and not airborne:
                            sp = self._hmd_offset_steady_pos
                            if sp is None or math.hypot(float(hp[0] - sp[0]), float(hp[2] - sp[2])) > 0.15:
                                self._hmd_offset_steady_pos = hp.copy()
                                self._hmd_offset_steady_since = tick
                            elif (tick - self._hmd_offset_steady_since) >= 3.0:
                                self._hmd_standing_ref = hp.copy()
                                self._hmd_offset_steady_pos = None
                                self._hmd_offset_steady_since = -math.inf
                                if self._respawn_reloc_failed:
                                    self._reloc_fail_manual_dragged = True
                                return False, None
                        else:
                            self._hmd_offset_steady_pos = None
                            self._hmd_offset_steady_since = -math.inf
                        return True, "roomscale_offset"
                    self._hmd_offset_steady_pos = None
                    self._hmd_offset_steady_since = -math.inf
        return False, None

    def _pose_gap_s(self, t_kf: float) -> float | None:
        """这一帧采集时，OSC 速度已静默多久（秒）；None = 还没收到过样本。"""
        at = self.dr.last_sample_at
        if at is None:
            return None
        return max(0.0, float(t_kf) - float(at))

    def _pose_trust(self, t_kf: float) -> tuple[float | None, bool]:
        """这一帧挂的位姿可不可信：返回 (静默时长 s, `pose_frozen`)。

        ## 为什么「静默超上限」本身**不是**判据（2026-10-28 实测纠正）

        第一版只看 `gap > osc_zoh_max_s`，在本场标出 **35 帧**。逐帧查最后一条 OSC 速度后
        发现 **35 帧全部是 0.000** —— 玩家真的站住了，OSC 是变化驱动、静止本来就不发包，
        ZOH 把位姿保持住恰恰是**正确行为**。按「在动却被冻住」重判，本场 **0 帧**。

        ⇒ 正确判据是 `gap > zoh_max_s` **且** 最后一个样本的速度非零：那是「丢掉了停下那个
        0 包，最后速度被冻住」的情形。它同时是唯一会让位姿与画面错位的情形：
        画面在动（人真在走）、位姿不动。

        ⚠️ 冻结**不等于**丢帧：帧是真的、点云是真的，只是它挂在一个静止的位姿上。
        建图该丢，单帧几何分析可以用 —— 所以只标记、不删。
        """
        gap = self._pose_gap_s(t_kf)
        if gap is None:
            return None, False
        v = float(np.hypot(*self.dr._v))          # 最后一个样本的速度（世界米/秒）
        return gap, bool(gap > self.cfg.osc_zoh_max_s and v > 0.1)

    def _offer_stereo(self, job: tuple, is_keyframe: bool,
                      stereo_q: queue.Queue[Any] | None = None) -> bool:
        """非阻塞地把一帧交给双目线程；返回这一帧是否进了队列。

        槽满时按「关键帧优先、其余取最新」处理：槽里是普通帧 ⇒ 换成这一帧（更新鲜，近距判定
        也更及时）；槽里是关键帧 ⇒ 它不能丢（devices 行已写、策略状态已推进），这一帧让路。
        只有感知线程一个生产者，所以 get_nowait/put_nowait 之间不会有别人往里放。
        """
        q = self._stereo_q if stereo_q is None else stereo_q
        try:
            q.put_nowait(job)
            return True
        except queue.Full:
            pass
        try:
            held = q.get_nowait()
        except queue.Empty:                       # 双目线程刚好取走了
            q.put_nowait(job)
            return True
        if held[11] is not None:                  # 槽里是关键帧：放回去，这一帧丢
            q.put_nowait(held)
            self._stereo_drops["kf" if is_keyframe else "frame"] += 1
            return False
        q.put_nowait(job)
        self._stereo_drops["replaced"] += 1
        return True

    # ---- 双目解耦线程 ----
    def _stereo_worker_loop(self, gen: int | None = None, stop_ev: threading.Event | None = None,
                            stereo_q: queue.Queue[Any] | None = None,
                            map_ev: threading.Event | None = None) -> None:
        """独立线程：视差 → 点云 → 近距判定 → 关键帧。

        **只做重活，不碰采集**：采集留在感知线程，因为 D3D11 立即上下文
        不是线程安全的（见 OpenVRSensors 文档串）。这里拿到的都是已复制好的 numpy 数组。

        关键帧判定（KeyframePolicy）仍在感知线程做 —— 它按 tick 算位移/转角/时长，
        必须在位姿镜的时钟上；这里只消费已经算好的 kf_kind。
        """
        with self._state_lock:
            if gen is None:
                gen = self._gen
            if stop_ev is None:
                stop_ev = self._stop
            if stereo_q is None:
                stereo_q = self._stereo_q
            if map_ev is None:
                map_ev = self._map_event
        c = self.cfg
        s = c.world_scale
        matcher = None
        matcher_key: tuple[float | None, tuple[int, int]] | None = None
        reload_seq = self._matcher_reload_seq
        orb = None
        while not self._is_stale(gen, stop_ev):
            try:
                job = stereo_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if self._is_stale(gen, stop_ev):
                return
            (seq, tick, left, right, _left_gray, rgb, r_ob,
             fx, cx, cy, baseline_m, kf_kind, T, dist_m) = job[:14]
            job_yaw_rate = float(job[14]) if len(job) > 14 else self._last_yaw_rate_dps
            job_rot_src = str(job[15]) if len(job) > 15 else "hmd"
            job_pose_trust = job[16] if len(job) > 16 else None
            job_jump_seq = int(job[17]) if len(job) > 17 else 0
            job_img_age = job[18] if len(job) > 18 else None
            job_ft_ts = job[19] if len(job) > 19 else None
            job_hand_caps = job[20] if len(job) > 20 else ()
            t0 = time.perf_counter()
            c0 = time.thread_time()
            kf_failed = False
            try:
                fx_key = float(fx) if math.isfinite(float(fx)) else None
                cur_shape = (int(left.shape[0]), int(left.shape[1]))
                cur_key = (fx_key, cur_shape)
                if self._last_stereo_shape != cur_shape or self._last_stereo_fx != fx_key:
                    with self._state_lock:
                        if not self._is_stale(gen, stop_ev):
                            self._last_stereo_shape = cur_shape
                            self._last_stereo_fx = fx_key
                # 手动「重新拉起 LAS2」后台预热完成后，自动从临时 SGBM 热切回 LAS2（零停机）。
                if self._las2_relaunch_pending:
                    want_gen = self._las2_relaunch_warm_gen
                    if want_gen is None or want_gen >= 0:
                        pw = las2_prewarm_status()
                        pw_gen = pw.get("gen")
                        gen_ok = (want_gen is None or want_gen == 0 or pw_gen is None or pw_gen >= want_gen)
                        if gen_ok:
                            pw_state = pw.get("state")
                            ws = las2_worker_status()
                            if pw_state in ("ready", "eager") and ws is not None and ws.get("alive"):
                                with self._state_lock:
                                    if not self._is_stale(gen, stop_ev) and self._las2_relaunch_pending:
                                        self._stereo_degraded = False
                                        self._las2_relaunch_pending = False
                                        self._las2_relaunch_warm_gen = None
                                        self._matcher_reload_seq += 1
                            elif pw_state == "failed":
                                with self._state_lock:
                                    if not self._is_stale(gen, stop_ev) and self._las2_relaunch_pending:
                                        self._las2_relaunch_pending = False
                                        self._las2_relaunch_warm_gen = None
                                        self._fail_locked(
                                            "las2_relaunch",
                                            StereoWorkerError(pw.get("error") or "LAS2 重新拉起失败"),
                                        )
                cur_reload = self._matcher_reload_seq
                if cur_reload != reload_seq:
                    reload_seq = cur_reload
                    matcher = None
                    matcher_key = None
                if matcher is None or matcher_key != cur_key:
                    if self._is_stale(gen, stop_ev):
                        return
                    # shape 给子进程开共享内存用：采集尺寸（H, W）只有到帧这里才真的知道。
                    matcher = self._make_matcher(fx, cur_key[1], gen=gen, stop_ev=stop_ev)
                    matcher_key = cur_key
                    if self._is_stale(gen, stop_ev):
                        return
                # LAS2 喂 RGB（比 gray3 EPE 低 5.5–9.5%）；传感器没给 RGB 就退回灰度。SGBM 只吃灰度。
                if rgb is not None and matcher.describe()["kind"] == "las2":
                    disp = matcher.compute(rgb[0], rgb[1])
                else:
                    left, right = _gray_pair(left, right)
                    disp = matcher.compute(left, right)
                t1, c1 = time.perf_counter(), time.thread_time()
                if self._is_stale(gen, stop_ev):
                    return                        # 编译/计算期间会话已停或已换：这一帧不属于新会话
                pts = stereo_points(left, right, fx=fx, cx=cx, cy=cy, baseline_m=baseline_m,
                                    disp=disp, max_range_m=c.mapper.range_m)
                if c.self_hand_cull and job_hand_caps:
                    pts, self_culled = clip_self_hand_points(pts, job_hand_caps)
                else:
                    self_culled = 0
                t2, c2 = time.perf_counter(), time.thread_time()
                stop_hw = min(c.radius_m, 0.26) if c.local_avoid else c.radius_m
                pts_eff, m_clr, mirror_suppress_orb = self._apply_live_mirror_guard(
                    pts, T, r_ob, stop_hw=stop_hw, scale=s,
                )
                near, n, clr, fsafe = _stereo_safety(
                    pts_eff, r_ob, c, cam_h=self._cam_h, scale=s, stop_hw=stop_hw,
                    mirror_clearance=m_clr)
                near, n, clr = self._filter_live_stereo_safety(
                    raw_near=near, raw_pts=n, raw_clr=clr, tick=tick,
                    pts_eff=pts_eff, r_ob=r_ob, left_img=left, right_img=right,
                    stop_hw=stop_hw, scale=s, self_culled=self_culled,
                )
                t3, c3 = time.perf_counter(), time.thread_time()
                stage = {"disp": t1 - t0, "points": t2 - t1, "near": t3 - t2, "total": t3 - t0,
                         "disp_cpu": c1 - c0, "points_cpu": c2 - c1, "near_cpu": c3 - c2,
                         # tick 之后到这里开算：采集复制 + 排队。只有时钟是 perf_counter 时才可比。
                         "since_tick": (t0 - tick) if self._clock is time.perf_counter else math.nan}
                stage = {k: v * 1000.0 for k, v in stage.items()}
                lt = getattr(matcher, "last_timing", None)
                if lt:
                    stage.update({f"las2_{k}": v for k, v in lt.items()})
                stage["n_pts"] = float(len(pts_eff))
                with self._state_lock:
                    if self._is_stale(gen, stop_ev):
                        return
                    self._publish_stereo_safety_locked(near, n, clr, fsafe, tick)
                    self._stereo_ms = (t3 - t0) * 1000.0
                    self._self_hand_culled_pts = int(self_culled)
                    self._self_hand_capsules_n = len(job_hand_caps)
                    if self_culled > 0:
                        self._self_hand_culled_frames += 1
                    self._stereo_stages.append(stage)
                    self._stereo_pts_snap = (
                        tick,
                        pts_eff[::4] if len(pts_eff) > 4000 else pts_eff,
                        (float(fx), float(cx), float(cy), int(left.shape[1]), int(left.shape[0])),
                    )
                if kf_kind is None:
                    continue
                if self._is_stale(gen, stop_ev):
                    return
                # 仅在更新完 _near/_clearance/_stereo_at 之后拦截关键帧，避免单眼全遮挡触发
                # stereo_stale 冻停或阻断 avoid_pivot；通过 kf_failed 复用 OR-15 撤销本次策略。
                left, right = _gray_pair(left, right)
                if not stereo_lr_consistent(left, right)[0]:
                    with self._state_lock:
                        if self._is_stale(gen, stop_ev):
                            return
                        self._kf_lr_mismatch_skipped += 1
                    kf_failed = True
                    continue
                frame_fp = stereo_frame_fingerprint(left, right)
                if kf_kind != "refresh" and frame_fp is not None:
                    with self._state_lock:
                        if self._is_stale(gen, stop_ev):
                            return
                        is_dup_frame = frame_fp == self._last_kf_stereo_fp
                        if is_dup_frame:
                            self._kf_frozen_frame_skipped += 1
                    if is_dup_frame:
                        kf_failed = True
                        continue
                feat = None
                if self.loops is not None or self._mem is not None:
                    if mirror_suppress_orb:
                        self._mirror_kf_feats_suppressed += 1
                    else:
                        if orb is None:
                            orb = cv2.ORB_create(nfeatures=c.loop.orb_features)
                        feat = extract_features(left, disp, fx=fx, cx=cx, cy=cy,
                                                baseline_m=baseline_m, orb=orb,
                                                max_depth_m=c.loop.max_depth_m)
                with self._state_lock:
                    if self._is_stale(gen, stop_ev):
                        return
                    kid = self._kf_next_id
                    self._kf_next_id += 1
                    if frame_fp is not None:
                        self._last_kf_stereo_fp = frame_fp
                    mem_ref = self._mem
                self._commit_keyframe(kid, pts, T, feat, tick, kf_kind, mem_ref,
                                      rgb[0] if rgb is not None else None, rgb, (left, right),
                                      intr=(float(fx), float(cx), float(cy),
                                            int(left.shape[1]), int(left.shape[0])),
                                      yaw_rate_dps=job_yaw_rate,
                                      dist_m=float(dist_m),
                                      rot_src=job_rot_src,
                                      pose_trust=job_pose_trust,
                                      yaw_jump_seq=job_jump_seq,
                                      img_age_s=job_img_age,
                                      ft_ts=job_ft_ts,
                                      gen=gen, stop_ev=stop_ev, map_ev=map_ev)
            except StereoBusy:
                # 子进程还在载入/编译，或上一帧没回来。这是**预期状态**：编译期每 ~100 ms
                # 就有一帧到这里，记错误会把 _errors 刷爆、把真正的故障挤掉。只计数。
                with self._state_lock:
                    if self._is_stale(gen, stop_ev):
                        return
                    self._stereo_drops["busy"] += 1
                kf_failed = True
            except StereoWorkerError as exc:
                # 子进程起不来 / 崩了 / 预热失败：本会话暂退 SGBM，下一帧切到 SGBM；
                # 只关闭当前失效的 matcher 实例，避免误杀用户刚通过 relaunch_las2() 拉起的新子进程，
                # 同时回收已降级子进程的 ~2.3 GB 显存。
                failed_matcher = matcher
                with self._state_lock:
                    if self._is_stale(gen, stop_ev):
                        return
                    intentional_relaunch = bool(self._las2_relaunch_pending)
                    if not intentional_relaunch:
                        self._fail_locked("stereo_worker", exc)
                    self._stereo_degraded = True
                if self.cfg.stereo_backend == "las2" and self.cfg.stereo_subprocess:
                    if failed_matcher is not None and hasattr(failed_matcher, "close"):
                        with contextlib.suppress(Exception):
                            failed_matcher.close()
                    elif not intentional_relaunch:
                        with contextlib.suppress(Exception):
                            close_las2()
                matcher = None
                matcher_key = None
                kf_failed = True
            except Exception as exc:  # noqa: BLE001 - 单帧失败不能带走整个线程
                with self._state_lock:
                    if self._is_stale(gen, stop_ev):
                        return
                    self._fail_locked("stereo", exc)
                kf_failed = True
            finally:
                if kf_failed and kf_kind is not None:
                    with self._state_lock:
                        if not self._is_stale(gen, stop_ev):
                            self._policy_undo_seq = seq
                if not self._is_stale(gen, stop_ev):
                    # 这个 worker 的两端本来就用 perf_counter；旧写法 Event.wait(20 ms) 实测 30.95 ms
                    # （向上取整到 2 个 15.625 ms tick）。sleep_until 不受 tick 影响。
                    deadline = t0 + c.stereo_min_period_s
                    if deadline > time.perf_counter():
                        sleep_until(deadline, clock=time.perf_counter, stop=stop_ev, spin_s=0.0)

    # ---- 建图线程 ----
    def _mapping_loop(self, gen: int | None = None, stop_ev: threading.Event | None = None,
                      map_ev: threading.Event | None = None) -> None:
        with self._state_lock:
            if gen is None:
                gen = self._gen
            if stop_ev is None:
                stop_ev = self._stop
            if map_ev is None:
                map_ev = self._map_event
        try:
            self._mapping_loop_body(gen, stop_ev, map_ev)
        finally:
            with self._state_lock:
                if self._stop is stop_ev:
                    self._map_backlog_seen = sum(1 for kd, _it in self._pending if kd == "kf")

    def _map_interval(self, pending: _MapObservation | None) -> float:
        """只对待发布的新观测缩短节流，单纯重规划和空闲建图保留配置间隔。"""
        c = self.cfg
        base = c.map_min_interval_s
        if pending is None or not c.map_adaptive_refresh or not self.drive_enabled:
            return base
        with self._nav_lock:
            if self.session.mode not in ("goto", "explore"):
                return base
            prev = self._map_observation
            state = self._last_step.get("state")
        if prev is None:
            return base
        with self._state_lock:
            near = self._near or (c.local_avoid and self._clearance[0] < 2.2)
        turned = abs(math.degrees(_wrap(pending.yaw - prev.yaw))) >= c.kf_turn_deg * 0.5
        if near or turned or state in ("turning", "blind_spot_exit", "obstacle_escape", "wait_map"):
            return 0.0
        # 用相邻观测的实际里程估速，不受地图平移校正和线程排队时间影响。
        dt = pending.at_s - prev.at_s
        moved = pending.dist_m - prev.dist_m
        if dt <= 0.0 or moved <= 0.0:
            return base
        # 直行最多多等半个关键帧间距，常规刷新无需比控制周期更密。
        return min(base, max(1.0 / c.control_hz, 0.5 * c.kf_dist_m * dt / moved))

    def _mapping_loop_body(self, gen: int, stop_ev: threading.Event,
                           map_ev: threading.Event) -> None:
        c = self.cfg
        dirty = False
        last_update = -math.inf
        timeout = c.map_min_interval_s
        rec = self.recorder
        pending_offset: np.ndarray | None = None
        pending_obs: _MapObservation | None = None
        loop_updated = False
        loop_poses_dirty = False
        loop_sync_at = -math.inf
        loop_sync_accum_m = 0.0
        batch_kf = 0
        while not self._is_stale(gen, stop_ev):
            map_ev.wait(timeout=timeout)
            map_ev.clear()
            if self._is_stale(gen, stop_ev):
                return
            timeout = c.map_min_interval_s
            with self._state_lock:
                if self._is_stale(gen, stop_ev):
                    return
                pending, self._pending = self._pending, []
            try:
                # mapper / loops 只有本线程写，灌数据和栅格化都不拿 _nav_lock；
                # 控制和 status 只在取意图快照、换结果时和这里抢一下锁。
                # ⚠️ 每批最多处理 map_max_kf_per_batch 个关键帧，剩下的放回队首下一轮再吃。
                # 为什么必须限：建图是「一批 pending 全灌进 mapper，然后 rasterize 一次」。
                # 一旦采集比建图快、pending 积压，下一批就要灌更多帧，单次 rasterize 变成
                # 全量重投 O(积压数) —— 积压又让它更慢，正反馈。
                # 2026-10-26 实机就是这个：610 关键帧只建了 76 次图（平均每批 8 帧），
                # 面板「建图耗时 29551 ms」。实测 418 帧一次性全量 build = 21.9 s，
                # 610 帧外推 ≈ 32 s，与 29551 吻合。
                _kf_seen = 0
                for i, (kind, item) in enumerate(pending):
                    if kind == "kf":
                        if _kf_seen >= c.map_max_kf_per_batch:
                            # 放回队首（保持顺序），同时记下队列里还剩多少 kf 没吃并唤醒下一轮；
                            # 仅在仍属本会话（self._stop is stop_ev）时放回，绝不污染新会话 _pending。
                            with self._state_lock:
                                if not self._is_stale(gen, stop_ev):
                                    self._pending[:0] = pending[i:]
                                    rem_kf = sum(1 for kd, _it in self._pending if kd == "kf")
                                    self._map_backlog_seen = rem_kf
                                else:
                                    if self._stop is stop_ev:
                                        self._pending[:0] = pending[i:]
                                    return
                            if rem_kf > 0:
                                map_ev.set()
                            break
                        _kf_seen += 1
                    if self._is_stale(gen, stop_ev):
                        # 停止：没处理的原样放回 _pending 队首，交给 _stop_session 只写录制。
                        # 积压时一批能有几十帧（20261025_202630 末尾 28 s），整批跑完 join 会超时。
                        with self._state_lock:
                            if self._stop is stop_ev:
                                self._pending[:0] = pending[i:]
                        return
                    if kind == "kf":
                        _tkf0 = time.perf_counter()
                        k, pts, T, dist, feat, t_kf, refresh, thumb, imgs = item[:9]
                        sem_payload = item[9] if len(item) > 9 else None
                        fast_turn = bool(item[10]) if len(item) > 10 else False
                        rot_src = str(item[11]) if len(item) > 11 else "hmd"
                        pose_trust = item[12] if len(item) > 12 else None
                        kf_jump_seq = int(item[13]) if len(item) > 13 else 0
                        kf_img_age_s = _finite_float_or_none(item[14]) if len(item) > 14 else None
                        kf_ft_ts = _finite_float_or_none(item[15]) if len(item) > 15 else None
                        kf_gap, kf_frozen = self._pose_trust(t_kf) if pose_trust is None else pose_trust
                        jumped = kf_jump_seq > self._last_applied_jump_seq
                        refresh = bool(refresh) and not jumped
                        T_arr = np.asarray(T, float)
                        if refresh:
                            prev_kf = self._last_mapped_kf
                            valid_refresh = False
                            if prev_kf is not None and prev_kf[0] == int(k) - 1:
                                T_prev = prev_kf[1]
                                if (T_arr.shape == (4, 4) and T_prev.shape == (4, 4)
                                        and np.all(np.isfinite(T_arr)) and np.all(np.isfinite(T_prev))):
                                    d_world = math.hypot(float(T_arr[0, 3] - T_prev[0, 3]),
                                                         float(T_arr[1, 3] - T_prev[1, 3])) * c.world_scale
                                    yaw_cur = math.atan2(float(T_arr[1, 0]), float(T_arr[0, 0]))
                                    yaw_prev = math.atan2(float(T_prev[1, 0]), float(T_prev[0, 0]))
                                    dyaw_deg = abs(math.degrees(_wrap(yaw_cur - yaw_prev)))
                                    valid_refresh = (d_world <= c.kf_still_m and dyaw_deg <= c.kf_still_deg)
                            if not valid_refresh:
                                refresh = False
                        if self._fall_active:
                            continue
                        if self._respawn_reloc_pending or self._respawn_reloc_failed:
                            # 重生未重定位前严禁把点云写入既有地图；仅尝试视觉重定位（含纯竖轴偏航对齐）并刚性挂回旧段。
                            self._reloc_probes += 1
                            reloc_why = "fast_turn" if fast_turn else ("no_features" if feat is None else "no_loop_closer")
                            if (self.loops is not None and not fast_turn and feat is not None
                                    and callable(getattr(self.loops, "relocalize", None))
                                    and callable(getattr(self.loops, "attach_relocalized", None))):
                                match = self.loops.relocalize(T, feat)
                                if match is not None:
                                    yaw_delta = float(match.get("yaw_offset_rad") or 0.0)
                                    T_attach = T_arr.copy()
                                    if abs(yaw_delta) > 1e-6:
                                        T_attach[:3, :3] = _rot_z_3x3(yaw_delta) @ T_attach[:3, :3]
                                    found_r = self.loops.attach_relocalized(k, T_attach, dist, feat, match)
                                    if found_r:
                                        T_snap = self.loops.pose(k)
                                        self.mapper.add_keyframe(
                                            k, self._clip_kf_points_for_mirrors(pts, T_snap), T_snap,
                                            osc_dist_m=dist, t_s=t_kf,
                                        )
                                        new_off = np.asarray(self.loops.offset(), dtype=float).copy()
                                        moved_r = self.mapper.update_poses(self.loops.poses())
                                        with self._nav_lock:
                                            with self._state_lock:
                                                if not self._is_stale(gen, stop_ev):
                                                    if abs(yaw_delta) > 1e-6:
                                                        self._map_yaw_offset_rad = _wrap(
                                                            float(self._map_yaw_offset_rad) + yaw_delta
                                                        )
                                                        self._map_yaw_rev += 1
                                                    self._offset = new_off
                                                    self._respawn_reloc_pending = False
                                                    self._respawn_reloc_failed = False
                                                    self._reloc_fail_probes_after_move = 0
                                                    self._reloc_fail_manual_dragged = False
                                                    self._last_committed_kf = int(k)
                                                    self._loop_status = self.loops.status()
                                                    self._last_respawn = {
                                                        **(self._last_respawn or {}),
                                                        "state": "relocalized",
                                                        "probes": int(self._reloc_probes),
                                                        "last_reason": "ok",
                                                        "matched_kf": int(match["a"]),
                                                        "inliers": int(match["inliers"]),
                                                        "yaw_offset_deg": round(math.degrees(yaw_delta), 2),
                                                        "new_xy_m": [
                                                            round(float(T_snap[0, 3]) * c.world_scale, 3),
                                                            round(float(T_snap[1, 3]) * c.world_scale, 3),
                                                        ],
                                                    }
                                            resume_exp = self._respawn_reloc_resume_explore
                                            self._respawn_reloc_resume_explore = False
                                            if resume_exp and not self._is_stale(gen, stop_ev):
                                                self.session.explore()
                                                self._avoid_reset_gen += 1
                                        self._last_applied_jump_seq = max(self._last_applied_jump_seq, kf_jump_seq)
                                        self._last_mapped_kf = (int(k), T_attach.copy())
                                        pending_obs = _MapObservation(
                                            int(k), t_kf, dist, math.atan2(T_attach[1, 0], T_attach[0, 0]))
                                        self._keyframes += 1
                                        pending_offset = new_off
                                        loop_updated = True
                                        dirty = True
                                        self._emit_nav_event("tracking_recovered", {
                                            "mode": "relocalized",
                                            "matched_kf": int(match["a"]),
                                            "yaw_offset_deg": round(math.degrees(yaw_delta), 2),
                                        })
                                        if self._semantic is not None and moved_r > 0.0:
                                            self._schedule_semantic_pose_update(moved_r * c.world_scale)
                                        continue
                                    reloc_why = "attach_failed"
                                else:
                                    reloc_why = str(getattr(self.loops, "last_reloc_reason", None) or "no_match")
                            with self._state_lock:
                                if not self._is_stale(gen, stop_ev):
                                    self._last_respawn = {
                                        **(self._last_respawn or {}),
                                        "probes": int(self._reloc_probes),
                                        "last_reason": reloc_why,
                                    }
                            if self._respawn_reloc_pending and (t_kf - self._respawn_reloc_since) >= 14.0:
                                with self._state_lock:
                                    if not self._is_stale(gen, stop_ev):
                                        self._respawn_reloc_pending = False
                                        self._respawn_reloc_failed = True
                                        self._reloc_fail_dist0 = float(self.dr.dist_m)
                                        self._reloc_fail_probes_after_move = 0
                                        self._reloc_fail_manual_dragged = False
                                        self._last_respawn = {**(self._last_respawn or {}), "state": "failed"}
                            elif self._respawn_reloc_failed:
                                # 重定位失败后若用户手动将角色拉出/走到开阔新区域（OSC 行走 >= 1.5 m 或 Playspace 拖拽落稳）
                                # 且连续 2 次视觉重定位仍无法命中旧会话关键帧，自动归档旧会话并原地开新段恢复追踪。
                                moved_after_fail = max(0.0, float(self.dr.dist_m) - float(self._reloc_fail_dist0))
                                if (moved_after_fail >= 1.5 or self._reloc_fail_manual_dragged) and self._vert_grounded is not False and not self._fall_active:
                                    self._reloc_fail_probes_after_move += 1
                                    if self._reloc_fail_probes_after_move >= 2 and self.running and not self._recovering:
                                        self.recover_tracking(mode="restart_session", reason="manual_dragout_auto_recover")
                            continue
                        dirty = True
                        found = []
                        _tkf_l0 = time.perf_counter()
                        if self.loops is None:
                            if jumped:
                                self._last_applied_jump_seq = kf_jump_seq
                            _tkf_l1 = _tkf_l0
                            self.mapper.add_keyframe(
                                k, self._clip_kf_points_for_mirrors(pts, T), T,
                                osc_dist_m=dist, t_s=t_kf,
                            )
                            _tkf_m1 = time.perf_counter()
                        else:
                            # refresh 为原地补帧、fast_turn 为快转帧（frame_timing 阈值 _FT_FAST_TURN_DPS，hmd 维持 kf_defer_dps）：
                            # fast_turn 一律屏蔽 feat（含下方 _xs / mem），避免快转残留偏角帧污染词袋；
                            # refresh 仅在上一关键帧已有特征时跳过 feat，上一帧缺失（如曾被 fast_turn 跳过）时
                            # 允许静止 refresh 补回特征（绝不绕过本帧 fast_turn）。
                            if fast_turn:
                                loop_feat = None
                            elif refresh:
                                has_fn = getattr(self.loops, "has_features", None)
                                prev_has_feat = bool(has_fn(int(k) - 1)) if callable(has_fn) else True
                                loop_feat = None if prev_has_feat else feat
                            else:
                                loop_feat = feat
                            if jumped:
                                break_fn = getattr(self.loops, "break_segment", None)
                                if callable(break_fn):
                                    break_fn()
                                self._last_applied_jump_seq = kf_jump_seq
                            found = self.loops.add_keyframe(k, T, dist, loop_feat)
                            _tkf_l1 = time.perf_counter()
                            # 关键帧按修正后的位姿入图；回环后所有关键帧整体换位姿。
                            T_lp = self.loops.pose(k)
                            self.mapper.add_keyframe(
                                k, self._clip_kf_points_for_mirrors(pts, T_lp), T_lp,
                                osc_dist_m=dist, t_s=t_kf,
                            )
                            _tkf_m1 = time.perf_counter()
                        batch_kf += 1
                        if refresh:
                            # 原地补帧：上一帧的点云让给这帧；它的位姿、轨迹、回环节点都留着。
                            self.mapper.drop_points(k - 1)
                            self._kf_refreshed += 1
                        # 位置去重只对**真正落盘**的帧计数（补帧判在下面，但它不新占一个地点）。
                        # 只在建图线程写 `_kf_unique` / `_kf_last_xy`，感知线程读不到，无竞争。
                        xy2 = np.asarray(T, float)[:2, 3]
                        if self._kf_last_xy is None or not np.allclose(xy2, self._kf_last_xy, atol=1e-6):
                            self._kf_unique += 1
                            self._kf_last_xy = xy2
                        _tkf_mem0 = time.perf_counter()
                        mem = self._mem
                        if mem is not None:
                            self._mem_rows[k] = (T.copy(), float(dist), t_kf - (self._started_at or t_kf))
                            mem_feat = None if fast_turn else feat
                            mem.keyframe(k, mem_feat, thumb, refresh)
                            # 仅作未提供 thumb_ids() 的测试桩回退；真 SessionWriter 以磁盘实际落盘集合为准。
                            des3d = getattr(mem_feat, "des3d", None)
                            if refresh and des3d is not None and len(des3d) > 0:
                                self._thumb_kfs.discard(int(k) - 1)
                            if thumb is not None:
                                self._thumb_kfs.add(int(k))
                        _tkf_xs0 = time.perf_counter()
                        xs = self._xs
                        if xs is not None:
                            xs_feat = None if fast_turn else feat
                            xs_q = self._xs_q
                            if xs_q is not None and self._xs_worker_target is xs:
                                try:
                                    xs_q.put_nowait((k, xs_feat, float(dist), T[:3, :3].copy(), refresh))
                                except queue.Full:
                                    self._xs_dropped += 1
                            else:
                                try:
                                    # 跨会话查询+验证；T 的旋转来自 HMD（yaw 门的外部真值）。
                                    # 返回值 = 本帧确认的约束 —— 先验消费拿它当 gauge 的原料。
                                    confirmed = xs.on_keyframe(k, xs_feat, float(dist), T[:3, :3], refresh)
                                    if confirmed and self._prior is not None:
                                        self._prior.add_constraints(confirmed)
                                except Exception as exc:  # noqa: BLE001 - 检索出错禁用自身，不杀建图线程
                                    with self._state_lock:
                                        if not self._is_stale(gen, stop_ev):
                                            self._fail_locked("xsession", exc)
                                            self._xs = None
                        _tkf_rec0 = time.perf_counter()
                        if rec is not None:
                            rec.keyframe(k, pts, T, T if self.loops is None else self.loops.pose(k), dist, feat,
                                         images=imgs, copy_images=False)
                            # done_t（饱和文档 §六·3）：建图线程**消费**这一帧的时刻。
                            # 异步落盘后它不再等于「文件写完」，而是「位姿/入图/回环已处理完」——
                            # 队列延迟 = done_t − t（采集时刻），这才是饱和分析要的量，
                            # 从此不再依赖 kf 文件 mtime 这种间接证据。
                            _done_t = self._clock()
                            # `pose_gap_s` / `pose_frozen`：这一帧挂的位姿在采集时已静默多久。
                            # 超过 osc_zoh_max_s ⇒ DeadReckoner 停止积分、位姿冻结，而采集照常出帧
                            # ⇒ 画面在动、位姿不动，是「位姿与画面错位」的机器可读证据。
                            # 离线脚本据此能自动剔除，不必再靠 mtime/时间戳肉眼推断。
                            rec.line("events", {"kind": "kf", "k": k, "t": t_kf, "dist_m": dist, "loops": found,
                                                "refresh": refresh, "done_t": _done_t,
                                                "img_w": (int(rec.img_max_w) if rec.images else 0),
                                                "pose_gap_s": None if kf_gap is None else round(kf_gap, 3),
                                                "pose_frozen": bool(kf_frozen),
                                                "fast_turn": bool(fast_turn),
                                                "rot_src": str(rot_src),
                                                "img_age_s": None if kf_img_age_s is None else round(kf_img_age_s, 4),
                                                "ft_ts": None if kf_ft_ts is None else round(kf_ft_ts, 4)})
                        _tkf_up0 = time.perf_counter()
                        if found:
                            max_corr_m = 0.0
                            for fl in found:
                                if not isinstance(fl, dict) or fl.get("correction_m") is None:
                                    max_corr_m = math.inf
                                    break
                                cv_m = abs(float(fl["correction_m"])) * c.world_scale
                                if not math.isfinite(cv_m):
                                    max_corr_m = math.inf
                                    break
                                if cv_m > max_corr_m:
                                    max_corr_m = cv_m
                            loop_poses_dirty = True
                            loop_sync_accum_m = (
                                math.inf if not math.isfinite(max_corr_m)
                                else (loop_sync_accum_m + max_corr_m)
                            )
                            now_lp = self._clock()
                            if ((now_lp - loop_sync_at) >= c.loop_mapper_min_interval_s
                                    or loop_sync_accum_m >= c.loop_mapper_immediate_shift_m):
                                moved = self.mapper.update_poses(self.loops.poses())
                                if moved > 1e-4:
                                    with self._state_lock:
                                        self._map_shift_rev += 1
                                self._last_loop = {"keyframe": k, "loops": found,
                                                   "map_shift_m": round(moved * c.world_scale, 3)}
                                if self._prior is not None:
                                    # 回环改了全表位姿 ⇒ 会话帧内容变了，先验的 gauge 必须重估。
                                    self._prior.note_map_moved()
                                if self._semantic is not None:
                                    self._schedule_semantic_pose_update(moved * c.world_scale)
                                loop_poses_dirty = False
                                loop_sync_accum_m = 0.0
                                loop_sync_at = now_lp
                            else:
                                self._last_loop = {"keyframe": k, "loops": found,
                                                   "map_shift_m": round(max_corr_m, 3),
                                                   "deferred": True}
                        _tkf_sem0 = time.perf_counter()
                        with self._state_lock:
                            sm = self._semantic if not self._is_stale(gen, stop_ev) else None
                            sm_reproj_busy = bool(self._semantic_reproj_busy) if sm is not None else False
                        if sm is not None and not sm_reproj_busy:
                            try:
                                T_sem = T if self.loops is None else self.loops.pose(k)
                                if sem_payload is not None and not refresh:
                                    s_rgb, s_intr, s_yr = sem_payload
                                    fx_s, cx_s, cy_s, w_s, h_s = s_intr
                                    intr_obj = PinholeIntrinsics(w_s, h_s, fx_s, fx_s, cx_s, cy_s)
                                    dark = bool(is_dark_frame(s_rgb, min_mean_luma=sm.cfg.min_luma))
                                    if dark:
                                        self._semantic_dark_skipped += 1
                                    else:
                                        tk = sm.try_reserve_keyframe(
                                            k, pts, T_sem, refresh=False, yaw_rate_dps=s_yr,
                                        )
                                        if tk is not None:
                                            with self._state_lock:
                                                live_worker = (
                                                    self._semantic_vlm
                                                    if (self._semantic is sm and not self._is_stale(gen, stop_ev))
                                                    else None
                                                )
                                            if live_worker is not None:
                                                sid = getattr(sm, "_session_id", None)

                                                def _should_abort(
                                                    _sm: Any = sm,
                                                    _gen: int = gen,
                                                    _stop: threading.Event = stop_ev,
                                                    _sid: Any = sid,
                                                ) -> bool:
                                                    return not self._is_semantic_current(
                                                        _sm, gen=_gen, sid=_sid, stop_ev=_stop,
                                                    )

                                                def _on_done(
                                                    res: dict[str, Any],
                                                    _sm: Any = sm,
                                                    _gen: int = gen,
                                                    _stop: threading.Event = stop_ev,
                                                    _sid: Any = sid,
                                                ) -> None:
                                                    self._on_semantic_committed(
                                                        res, sm=_sm, gen=_gen, sid=_sid, stop_ev=_stop,
                                                    )

                                                excl_boxes: tuple[tuple[float, float, float, float], ...] = ()
                                                pb_fn = getattr(self, "_person_bboxes_fn", None)
                                                if callable(pb_fn):
                                                    try:
                                                        excl_boxes = tuple(pb_fn() or ())
                                                    except Exception:  # noqa: BLE001
                                                        excl_boxes = ()
                                                if not self._submit_semantic_vlm(
                                                    live_worker, tk, s_rgb, pts.copy(), intr_obj, sm,
                                                    on_committed=_on_done, should_abort=_should_abort,
                                                    exclude_bboxes_norm=excl_boxes,
                                                ):
                                                    sm.release_ticket(tk)
                                            else:
                                                sm.release_ticket(tk)
                                    self._semantic_carve_seq += 1
                                    if sm.cfg.enable_carve and not fast_turn and (self._semantic_carve_seq % 4 == 0) and sm.status()["observations"] > 0:
                                        sm.carve_free_space(
                                            k, pts, T_sem, intr_obj,
                                            fast_turn=bool(fast_turn), is_dark=dark,
                                        )
                                else:
                                    upd = sm.update_poses({k: T_sem})
                                    if isinstance(upd, dict) and upd.get("rebuilt"):
                                        self._sync_semantic_hazards(
                                            sm, force_if_any=True, gen=gen, stop_ev=stop_ev,
                                        )
                            except Exception as exc:  # noqa: BLE001 - 语义入帧失败不拖垮建图
                                self._fail_if_current("semantic_kf", exc, gen, stop_ev)
                        _tkf_end = time.perf_counter()
                        _kf_ms = (_tkf_end - _tkf0) * 1000.0
                        if rec is not None and math.isfinite(_kf_ms) and _kf_ms >= 250.0:
                            try:
                                rec.line("events", {
                                    "kind": "kf_slow", "k": int(k), "t": t_kf,
                                    "ms": round(_kf_ms, 1), "refresh": bool(refresh),
                                    "seg": {
                                        "loop": round((_tkf_l1 - _tkf_l0) * 1000.0, 1),
                                        "mapper": round((_tkf_m1 - _tkf_l1) * 1000.0, 1),
                                        "mem": round((_tkf_xs0 - _tkf_mem0) * 1000.0, 1),
                                        "xs": round((_tkf_rec0 - _tkf_xs0) * 1000.0, 1),
                                        "rec": round((_tkf_up0 - _tkf_rec0) * 1000.0, 1),
                                        "up": round((_tkf_sem0 - _tkf_up0) * 1000.0, 1),
                                        "sem": round((_tkf_end - _tkf_sem0) * 1000.0, 1),
                                    },
                                })
                            except Exception:  # noqa: BLE001 - 诊断日志不得拖垮建图线程
                                pass
                        if self.loops is not None:
                            loop_status = self.loops.status()
                            new_off = np.asarray(self.loops.offset(), dtype=float).copy()
                            with self._state_lock:
                                if not self._is_stale(gen, stop_ev):
                                    self._loop_status = loop_status
                                    cur_off = np.asarray(
                                        self._offset if pending_offset is None else pending_offset,
                                        dtype=float,
                                    )
                                    off_changed = (cur_off.shape != new_off.shape
                                                   or not np.allclose(cur_off, new_off, rtol=0.0, atol=1e-9))
                                    if found or off_changed:
                                        pending_offset = new_off
                                        if (not found) or (not loop_poses_dirty):
                                            loop_updated = True
                        self._rate_kf.mark(self._clock())
                        self._keyframes += 1
                        if fast_turn:
                            self._kf_fast_turn += 1
                        if kf_frozen:
                            self._kf_frozen += 1
                        self._last_mapped_kf = (int(k), T_arr.copy())
                        pending_obs = _MapObservation(int(k), t_kf, dist, math.atan2(T_arr[1, 0], T_arr[0, 0]))
                    elif kind == "trail":
                        k, T, dist, t_tr = item
                        if rec is not None:
                            rec.line("events", {"kind": "trail", "k": k, "t": t_tr, "dist_m": dist, "T_dr": T})
                        if self._fall_active or self._respawn_reloc_pending or self._respawn_reloc_failed:
                            continue
                        T_arr = np.asarray(T, dtype=np.float64)
                        tx, ty = float(T_arr[0, 3]), float(T_arr[1, 3])
                        lt = self._last_trail_pt
                        # 在线过滤同关键帧 < 2 cm 的静置重复点（实测占 10 Hz trail 约 90%），
                        # 避免击穿 mapper._walked_cache 并让 build() 随挂机时长线性膨胀；录制日志保持原样。
                        if (lt is not None and lt[0] == k
                                and math.isfinite(tx) and math.isfinite(ty)
                                and math.hypot(tx - lt[1], ty - lt[2]) < 0.02):
                            continue
                        if math.isfinite(tx) and math.isfinite(ty):
                            self._last_trail_pt = (int(k), tx, ty)
                        if self.loops is not None and k in self.loops:
                            # trail 存成相对关键帧的位姿，用该关键帧的修正量换系即可。
                            T = self.loops.correct_at(k, T)
                        self.mapper.add_trail(k, T, osc_dist_m=dist)
                    else:                   # kick：换了目标，立刻重规划
                        dirty = True
                if self._is_stale(gen, stop_ev):
                    return
                if rec is not None:
                    rec.flush()
                if self._is_stale(gen, stop_ev):
                    return
                with self._state_lock:
                    sm_tick = self._semantic
                    last_saved_at = self._semantic_saved_at
                if sm_tick is not None and self._semantic_pose_dirty:
                    self._schedule_semantic_pose_update(0.0)
                if (sm_tick is not None and sm_tick.cfg.auto_save
                        and self._clock() - last_saved_at >= sm_tick.cfg.save_interval_s):
                    self._schedule_semantic_save(sm_tick)
                if self._is_stale(gen, stop_ev):
                    return
                mem = self._mem
                # OR-14：mem 写 navmesh_memory/<world>/sessions/<sid>/poses.npz，
                # 与 navmesh_recordings/<sid>/kf/ 分目录互不覆盖；录制模式也必须周期落盘，
                # 否则进程崩溃时 NavMemoryStore.recover() 会因缺 poses.npz 将整场标为 empty。
                # 仅在 rec.dir 与 mem.dir 规范化后指向同一非空目录时跳过。
                if mem is not None and self._clock() - self._mem_flushed_at >= mem.cfg.pose_flush_s:
                    if rec is not None and _same_dir(rec, mem):
                        self._mem_flushed_at = self._clock()
                    else:
                        # 位姿整表写：回环会改之前所有帧的位姿，逐帧写的会过期。
                        table = self._mem_table()
                        if table is not None and not self._is_stale(gen, stop_ev):
                            mem.poses(table)
                            self._mem_flushed_at = self._clock()
                if self._prior is not None:
                    xs_batch: list[dict[str, Any]] = []
                    with self._state_lock:
                        if self._xs_confirmed and not self._is_stale(gen, stop_ev):
                            xs_batch, self._xs_confirmed = self._xs_confirmed, []
                    if xs_batch:
                        self._prior.add_constraints(xs_batch)
                        dirty = True
                if loop_poses_dirty and self.loops is not None and not self._is_stale(gen, stop_ev):
                    now_ls = self._clock()
                    if ((now_ls - loop_sync_at) >= c.loop_mapper_min_interval_s
                            or loop_sync_accum_m >= c.loop_mapper_immediate_shift_m):
                        moved = self.mapper.update_poses(self.loops.poses())
                        if moved > 1e-4:
                            with self._state_lock:
                                self._map_shift_rev += 1
                        if isinstance(self._last_loop, dict):
                            ll_new = dict(self._last_loop)
                            ll_new["map_shift_m"] = round(moved * c.world_scale, 3)
                            ll_new.pop("deferred", None)
                            self._last_loop = ll_new
                        if self._prior is not None:
                            self._prior.note_map_moved()
                        if self._semantic is not None:
                            self._schedule_semantic_pose_update(moved * c.world_scale)
                        pending_offset = np.asarray(self.loops.offset(), dtype=float).copy()
                        loop_poses_dirty = False
                        loop_sync_accum_m = 0.0
                        loop_sync_at = now_ls
                        loop_updated = True
                        dirty = True
                    else:
                        rem_ls = c.loop_mapper_min_interval_s - (now_ls - loop_sync_at)
                        if rem_ls > 0.0:
                            timeout = min(timeout, rem_ls)
                if dirty and len(self.mapper) and not self._is_stale(gen, stop_ev):
                    # 🔴 2026-10-29 节流自适应：**有积压就不等**。
                    #
                    # 背景（20261029_024332 实测）：服务时间 p50 511 ms 里有 300 ms 是这里
                    # 的 `map_min_interval_s` 死等，真正 compute 只有 186 ms —— 建图线程
                    # **不是算不过来，是被节流器按住**。而积压时（_map_backlog_seen>0）
                    # 等待毫无意义：队列里已经有帧在等，早一秒建图就早一秒排空。
                    #
                    # 判据：本轮被截断放回或上一轮 compute() 结束后队列里剩余的 kf 数 > 0
                    # ⇒ 采集快于建图 ⇒ 跳过本轮节流（直接 compute）；有回环更新时同样绕过节流。
                    # 无积压时，导航中的新观测按运动状态缩短等待，其余沿用原节流。
                    # 本机 20 逻辑核，写线程占约 0.23 核、LAS2 在子进程，节流省不出什么，
                    # 但低核机器/单核场景仍需要它 —— 所以是自适应，不是删掉。
                    backlogged = self._map_backlog_seen > 0
                    self._map_backlog_seen = 0
                    bypass = backlogged or loop_updated
                    interval = 0.0 if bypass else self._map_interval(pending_obs)
                    elapsed = self._clock() - last_update
                    wait = interval - elapsed
                    if wait > 0.0 and not bypass:
                        # 节流中：不等下一个关键帧，时间一到就补这次更新（不 set map_ev，避免空转）。
                        timeout = min(timeout, wait)
                        with self._state_lock:
                            if not self._is_stale(gen, stop_ev):
                                self._map_backlog_seen = sum(1 for kd, _it in self._pending if kd == "kf")
                    else:
                        if elapsed < c.map_min_interval_s:
                            self._map_throttle_skips += 1
                        t0 = time.perf_counter()
                        t_lock0 = time.perf_counter()
                        with self._nav_lock:
                            snap = self.session.snapshot()
                        t_lock1 = time.perf_counter()
                        # 分段计时：29551 ms 这种量级必须能看出花在哪一步，否则只能猜。
                        # 只在本线程写，读侧拿 int/float 无竞争。
                        seg: dict[str, float] = {}
                        est = self._est(offset=pending_offset)
                        t_est = time.perf_counter()
                        res = self.session.compute(est, snap)
                        # compute 把分段写在 session.last_timing 上（不动方法签名，
                        # 否则替换 compute 的测试/诊断代码会 TypeError）。
                        seg.update(getattr(self.session, "last_timing", None) or {})
                        t_comp = time.perf_counter()
                        if self._is_stale(gen, stop_ev):
                            return
                        now_snap = self._clock()
                        ng_cur = res.get("ng") if isinstance(res, dict) else None
                        cur_shape = None if ng_cur is None else getattr(getattr(ng_cur, "grid", None), "shape", None)
                        prev_bg = None if self._layer_snap is None else self._layer_snap.get("bands")
                        shape_changed = bool(
                            cur_shape is not None and prev_bg is not None
                            and getattr(prev_bg, "ndim", 0) == 3 and prev_bg.shape[1:] != cur_shape
                        )
                        need_layers = (
                            self._layer_snap is None
                            or loop_updated
                            or (shape_changed and (now_snap - self._layer_view_at) <= 10.0)
                            or (not backlogged and (now_snap - self._layer_snap_at) >= 1.5)
                        )
                        update_layers = False
                        band_snap = self._band_snap
                        layer_snap = self._layer_snap
                        if need_layers:
                            try:
                                band_snap, layer_snap = self._snapshot_height_layers()
                                self._layer_snap_at = now_snap
                                update_layers = True
                            except Exception as exc:  # noqa: BLE001 - 旁路显示快照不得阻断主图发布
                                self._fail_if_current("height_layers", exc, gen, stop_ev)
                                band_snap, layer_snap = None, None
                                update_layers = True
                        try:
                            walked_snap = tuple(self.mapper.walked())
                            ws_snap = float(self.mapper.cfg.world_scale)
                            kf_poses_snap = {
                                int(k_id): (
                                    float(T_k[0, 3]) * ws_snap,
                                    float(T_k[1, 3]) * ws_snap,
                                    math.atan2(float(T_k[1, 0]), float(T_k[0, 0])),
                                )
                                for k_id, T_k in self.mapper._pose.items()
                                if k_id not in self.mapper._outlier_keys and self.mapper._pose_usable(k_id)
                            }
                            thumb_kfs_snap = frozenset(self._thumb_kfs)
                        except Exception:  # noqa: BLE001 - 标注快照失败不阻断主图发布
                            walked_snap, kf_poses_snap, thumb_kfs_snap = (), {}, frozenset()
                        if self._is_stale(gen, stop_ev):
                            return
                        lm_need_fallback = False
                        with self._nav_lock:
                            if self._is_stale(gen, stop_ev):
                                return
                            self.session.apply(res)
                            if pending_obs is not None:
                                if not bypass and elapsed < c.map_min_interval_s:
                                    self._map_accelerated += 1
                                self._map_observation = pending_obs
                                self._map_published_kf = pending_obs.kf
                                self._map_publish_latency_s = max(0.0, self._clock() - pending_obs.at_s)
                                pending_obs = None
                            if update_layers:
                                self._band_snap = band_snap
                                self._layer_snap = layer_snap
                            self._walked_snap = walked_snap
                            self._kf_poses_snap = kf_poses_snap
                            self._thumb_kfs_snap = thumb_kfs_snap
                            self._frontier_bl_snap = tuple(
                                self.session._resolved_frontier_bl(float(self.session._clock()))
                            )
                            if pending_offset is not None:
                                # 严格遵守锁序 _nav_lock -> _state_lock，与新 ng/follower 原子发布 _offset。
                                with self._state_lock:
                                    if self._is_stale(gen, stop_ev):
                                        return
                                    self._offset = pending_offset
                            res_info = res.get("info") if isinstance(res, dict) else None
                            res_reason = str(res_info.get("reason") or "") if isinstance(res_info, dict) else ""
                            lm_need_fallback = (
                                self.session.mode == "goto"
                                and res_reason in ("goal_too_narrow", "goal_obstacle", "goal_disconnected")
                                and self._active_landmark is not None
                                and self._active_landmark.get("state") == "approaching"
                                and not self._landmark_fallback_tried
                            )
                        pending_offset = None
                        if lm_need_fallback and not self._is_stale(gen, stop_ev):
                            self._refresh_landmark_goal(gen=gen, force=True)
                        was_loop_updated = bool(loop_updated)
                        loop_updated = False
                        t_apply = time.perf_counter()
                        if self._is_stale(gen, stop_ev):
                            return
                        # 括号外的等待（GIL / 锁）单独记：rasterize+build 只要 100 ms 量级，
                        # 若总和远超它，差就出在等锁或等 GIL，不在算法。
                        _measured = sum(seg.values())      # compute 内部各阶段（rasterize/build/plan…）
                        seg["wait_snap"] = (t_lock1 - t_lock0) * 1000.0
                        seg["est"] = (t_est - t_lock1) * 1000.0
                        seg["apply"] = (t_apply - t_comp) * 1000.0
                        # 剩下的既不是算法也不是锁：多半是等 GIL（感知线程在抢）。
                        _total = (t_apply - t0) * 1000.0
                        seg["unaccounted"] = max(0.0, _total - _measured
                                                 - seg["wait_snap"] - seg["est"] - seg["apply"])
                        self._cam_h = self.mapper.cam_h
                        map_ms = (time.perf_counter() - t0) * 1000.0
                        self._map_ms = map_ms
                        self._map_segments = seg
                        last_update = self._clock()
                        if rec is not None and math.isfinite(map_ms) and map_ms >= 500.0:
                            try:
                                seg_out = {
                                    str(sk): round(float(sv), 1)
                                    for sk, sv in seg.items()
                                    if isinstance(sv, (int, float)) and not isinstance(sv, bool) and math.isfinite(sv)
                                }
                                comp_ms = (t_comp - t_est) * 1000.0
                                if math.isfinite(comp_ms):
                                    seg_out.setdefault("comp_ms", round(max(0.0, comp_ms), 1))
                                rec.line("events", {
                                    "kind": "map_slow",
                                    "t": last_update,
                                    "ms": round(map_ms, 1),
                                    "batch_kf": int(batch_kf),
                                    "loop_updated": was_loop_updated,
                                    "seg": seg_out,
                                })
                            except Exception:  # noqa: BLE001 - 诊断日志不得拖垮建图线程
                                pass
                        batch_kf = 0
                        dirty = False
                        self._map_updates += 1
                        # 2026-10-29 修：判据原来是「因 map_max_kf_per_batch 上限被截断的 kf 数」，
                        # 而 20261029_060258 实测每批平均只有 3.23 帧 < 上限 4 ⇒ **永不触发**，
                        # map_throttle_skips 全程 0。真实积压信号是「这一轮处理完后队列里还有」。
                        # 与批次上限无关：只要有帧在等，节流就没有意义。
                        with self._state_lock:
                            if self._is_stale(gen, stop_ev):
                                return
                            backlog = sum(1 for kd, _it in self._pending if kd == "kf")
                            self._map_backlog_seen = backlog
                        if backlog > 0:
                            map_ev.set()
                        cov_hull = 0
                        if isinstance(self._cov, dict) and self._cov.get("available"):
                            cov_hull = int((self._cov.get("metrics") or {}).get("hull_cells") or 0)
                        if (self._cov is None or not self._cov.get("available") or cov_hull == 0
                                or (backlog == 0 and (was_loop_updated or (last_update - self._cov_at) >= 2.0))):
                            self._update_coverage(res)
                            self._cov_at = last_update
                elif not self._is_stale(gen, stop_ev):
                    with self._state_lock:
                        if not self._is_stale(gen, stop_ev):
                            self._map_backlog_seen = sum(1 for kd, _it in self._pending if kd == "kf")
            except Exception as exc:  # noqa: BLE001
                self._fail_if_current("mapping", exc, gen, stop_ev)
                with self._state_lock:
                    if not self._is_stale(gen, stop_ev):
                        self._map_backlog_seen = sum(1 for kd, _it in self._pending if kd == "kf")

    def _request_map_update(self) -> None:
        with self._state_lock:
            self._pending.append(("kick", None))
        self._map_event.set()

    # ---- 控制线程 ----
    def _control_loop(self, gen: int | None = None, stop_ev: threading.Event | None = None) -> None:
        with self._state_lock:
            if gen is None:
                gen = self._gen
            if stop_ev is None:
                stop_ev = self._stop
        c = self.cfg
        period = 1.0 / c.control_hz
        # 与感知循环同一个道理：Event.wait 被 15.625 ms tick 量化，100 ms 的周期实测 109 ms
        # （9.17 Hz）。Pacer 绝对截止点 + sleep，实测 10.00 Hz。
        # spin_s=0：控制环只要不晚于 100 ms 就够，纯 sleep 的 p99 是 0.79 ms，远超需求。
        # 为什么刻意关掉自旋：两个循环同时自旋时（switchinterval=5 ms），位姿的
        # late_p99 会从 0.02 ms 涨到 4.16 ms（双峰，最差 8.10 ms）—— 另一个线程的
        # 自旋抢 GIL。控制环不值得为 0.79 ms 的精度付这个代价。
        pacer = Pacer(hz=c.control_hz, clock=self._clock, stop=stop_ev, name="control", spin_s=0.0)
        pacer.reset()
        for _tk in pacer.ticks():
            if _tk.stopped or self._is_stale(gen, stop_ev):
                break
            tick = _tk.actual
            try:
                self._control_tick(tick)
            except Exception as exc:  # noqa: BLE001 - 控制出错先停车
                self._fail_if_current("control", exc, gen, stop_ev)
                if self._stop is stop_ev:
                    self._halt()
            # 运行中也要能读到（旧写法只在 finally 写 ⇒ 活着的会话里 pacer.control 永远缺失）。
            if _tk.index % 10 == 0:
                with self._state_lock:
                    if self._is_stale(gen, stop_ev):
                        break
                    self._pacer_telemetry["control"] = pacer.telemetry()
        with self._state_lock:
            if not self._is_stale(gen, stop_ev):
                self._pacer_telemetry["control"] = pacer.telemetry()
        if self._stop is stop_ev:
            self._halt()

    def _dispatch_unified_control(self, snap: NavLocomotionSnapshot | None) -> bool | None:
        """传入空快照即交还控制权。返回 True 表示接管，False 表示走旧入口，None 表示本拍必须停。"""
        callback = self._unified_control_cb
        if callback is None:
            return False
        try:
            return bool(callback(snap)) and snap is not None
        except Exception as exc:  # noqa: BLE001
            self._fail("unified_control", exc)
            # 首次交接时回调可能已经写入摇杆，但还没来得及置位 _moving。
            self._halt(force=True)
            return None

    def _control_tick(self, tick: float) -> None:
        c = self.cfg
        with self._nav_lock:
            mode = self.session.mode
            avoid_gen = self._avoid_reset_gen
            act_snap = self._active_landmark
        if avoid_gen != self._avoid_seen_gen:
            self._reset_avoid()
            self._avoid_seen_gen = avoid_gen
        # 这些分支能直接发转向或提前返回，必须抢在它们之前撤回上一目标的轴和转向。
        early_handover = not self.drive_enabled or self._respawn_reloc_pending or self._follow_goal is not None
        if early_handover and self._dispatch_unified_control(None) is None:
            return
        # VLA 是独立控制器时，navmesh 只保留感知/近距安全数据，不执行 A*、
        # PathFollower 或 turn_rate。否则 A* 会从另一条线程继续发转向，
        # 形成两个控制源互相覆盖。
        if not self.drive_enabled:
            self._drive_block = None
            self._reset_avoid()
            self._last_step = {
                "state": "external_policy",
                "reason": "external_policy_owner",
                "forward": 0.0,
                "turn_rate": 0.0,
            }
            return
        if self._fall_active:
            self._drive_block = "falling"
            self._reset_avoid()
            self._halt()
            return
        if self._respawn_reloc_pending:
            block = self._drive_block_reason()
            with self._state_lock:
                stereo_at = self._stereo_at
            if block is None and self._dashboard_visible:
                block = "dashboard_visible"
            if block is None and (stereo_at is None or max(0.0, tick - stereo_at) > c.stereo_stale_s):
                block = "stereo_stale"
            if block is not None:
                self._drive_block = block
                self._reset_avoid()
                self._halt()
                return
            if (tick - self._respawn_reloc_since) >= 14.0:
                with self._state_lock:
                    self._respawn_reloc_pending = False
                    self._respawn_reloc_failed = True
                    self._reloc_fail_dist0 = float(self.dr.dist_m)
                    self._reloc_fail_probes_after_move = 0
                    self._reloc_fail_manual_dragged = False
                    self._last_respawn = {**(self._last_respawn or {}), "state": "failed"}
                self._drive_block = "respawn_reloc_failed"
                self._reset_avoid()
                self._halt()
                return
            scan_rad = math.radians(30.0)
            self._drive_block = None
            with self._nav_lock:
                self._last_step = {
                    "state": "relocalizing",
                    "reason": "respawn_reloc",
                    "forward": 0.0,
                    "turn_rate": round(scan_rad, 3),
                }
            self._moving = True
            self._send_turn(30.0 / c.control_hz)
            return
        if self._respawn_reloc_failed and mode not in ("idle", "done"):
            self._drive_block = "respawn_reloc_failed"
            self._reset_avoid()
            self._halt()
            return
        if self._follow_goal is not None:
            if self._tick_follow_player(tick):
                return
            with self._nav_lock:
                mode = self.session.mode
        if mode in ("idle", "done"):
            # goto 到达后 NavSession 会切回 "idle"（"done" 仅用于 explore 无 frontier）；
            # 用 _last_step["state"] 区分真到达 vs goal_anchor_lost（后者同样回 idle）。
            if act_snap is not None:
                with self._nav_lock:
                    if self.session.mode not in ("idle", "done") or self._active_landmark is not act_snap:
                        return
                    act = self._active_landmark
                    if act is not None and act.get("state") == "approaching":
                        last_st = str((self._last_step or {}).get("state") or "")
                        if last_st not in ("arrived", "align_landmark"):
                            act["state"] = "aborted"
                            if self._find_goal is not None and self._find_goal.get("state") == "found_approaching":
                                self._find_goal["state"] = "aborted"
                            self._emit_nav_event("aborted", {
                                "reason": str(last_st or "aborted"),
                                "landmark": {"entity_id": act.get("entity_id"), "label": act.get("label")},
                            })
                        else:
                            block = self._drive_block_reason()
                            est = self._est()
                            self._drive_block = block
                            if block is None and est.get("state") == "localized":
                                ex, ey = float(act["entity_xy_world"][0]), float(act["entity_xy_world"][1])
                                px, py = float(est["xy"][0]), float(est["xy"][1])
                                tgt_yaw = (math.atan2(ey - py, ex - px)
                                           if math.hypot(ex - px, ey - py) > 0.25
                                           else math.radians(float(act["view_yaw_deg"])))
                                err_deg = math.degrees(_wrap(tgt_yaw - float(est["theta"])))
                                if abs(err_deg) <= 12.0:
                                    act["state"] = "arrived"
                                    if self._find_goal is not None and self._find_goal.get("state") == "found_approaching":
                                        self._find_goal["state"] = "arrived"
                                    self._last_step = {
                                        "state": "arrived",
                                        "reason": str(act["label"]),
                                        "forward": 0.0,
                                        "turn_rate": 0.0,
                                    }
                                    self._emit_nav_event("arrived", {
                                        "reason": "landmark_arrived",
                                        "landmark": {"entity_id": act.get("entity_id"), "label": act.get("label")},
                                        "xy_m": [round(px, 2), round(py, 2)],
                                    })
                                else:
                                    step_deg = max(-45.0 / c.control_hz, min(45.0 / c.control_hz, err_deg))
                                    self._send_turn(step_deg)
                                    self._last_step = {"state": "align_landmark", "reason": str(act["label"]),
                                                       "forward": 0.0,
                                                       "turn_rate": round(math.radians(step_deg * c.control_hz), 3)}
                                    return
                            elif block is not None:
                                act["state"] = "arrived_view"
                                if self._find_goal is not None and self._find_goal.get("state") == "found_approaching":
                                    self._find_goal["state"] = "arrived"
                                self._last_step = {
                                    "state": "arrived_view",
                                    "reason": str(act["label"]),
                                    "forward": 0.0,
                                    "turn_rate": 0.0,
                                }
                                self._emit_nav_event("arrived_view", {
                                    "reason": str(block),
                                    "landmark": {"entity_id": act.get("entity_id"), "label": act.get("label")},
                                })
            if act_snap is None and self._route_look_at is not None:
                with self._nav_lock:
                    rl = self._route_look_at
                    if self.session.mode not in ("idle", "done") or rl is None:
                        return
                    rl_last_st = str((self._last_step or {}).get("state") or "")
                    if rl_last_st not in ("arrived", "align_route"):
                        self._route_look_at = None
                    else:
                        block = self._drive_block_reason()
                        est = self._est()
                        self._drive_block = block
                        if block is None and est.get("state") == "localized" and est.get("xy") is not None:
                            px, py = float(est["xy"][0]), float(est["xy"][1])
                            if rl.get("xy_world") is not None:
                                lx, ly = float(rl["xy_world"][0]), float(rl["xy_world"][1])
                                tgt_yaw = (
                                    math.atan2(ly - py, lx - px)
                                    if math.hypot(lx - px, ly - py) > 0.20
                                    else float(est["theta"])
                                )
                            elif rl.get("yaw_deg") is not None:
                                tgt_yaw = math.radians(float(rl["yaw_deg"]))
                            else:
                                tgt_yaw = float(est["theta"])
                            err_deg = math.degrees(_wrap(tgt_yaw - float(est["theta"])))
                            if abs(err_deg) <= 12.0:
                                self._route_look_at = None
                                self._last_step = {
                                    "state": "arrived",
                                    "reason": "route_arrived",
                                    "forward": 0.0,
                                    "turn_rate": 0.0,
                                }
                                self._emit_nav_event("arrived", {
                                    "reason": "route_arrived",
                                    "xy_m": [round(px, 2), round(py, 2)],
                                })
                            else:
                                step_deg = max(-55.0 / c.control_hz, min(55.0 / c.control_hz, err_deg))
                                self._moving = True
                                self._send_turn(step_deg)
                                self._last_step = {
                                    "state": "align_route",
                                    "reason": "route_look_at",
                                    "forward": 0.0,
                                    "turn_rate": round(math.radians(step_deg * c.control_hz), 3),
                                }
                                return
                        else:
                            self._route_look_at = None
            if mode == "done":
                with self._nav_lock:
                    cur_sgen = int(getattr(self.session, "_gen", 0))
                    if self._explore_done_emitted_gen != cur_sgen:
                        self._explore_done_emitted_gen = cur_sgen
                        done_why = str((self.session.last or {}).get("reason") or "no_frontier")
                        if self._find_goal is not None and self._find_goal.get("state") == "searching":
                            self._find_goal["state"] = "not_found"
                            self._emit_nav_event("target_not_found", {
                                "reason": done_why,
                                "query": self._find_goal.get("query"),
                                "affordance": self._find_goal.get("affordance"),
                                "category": self._find_goal.get("category"),
                            })
                        self._emit_nav_event("explore_done", {"reason": done_why})
            self._drive_block = None
            self._reset_avoid()
            with self._nav_lock:
                _idle_last_st = str((self._last_step or {}).get("state") or "")
            self._halt(soft=bool(mode == "done" or _idle_last_st in ("arrived", "arrived_view", "explore_done")))
            return
        block = self._drive_block_reason()
        est = self._est()
        with self._state_lock:
            stereo_at, near, clr, fsafe = self._stereo_at, self._near, self._clearance, self._floor_safe
            defer_pivot = self._near_defer_pivot
        if block is None and est.get("state") != "localized":
            block = est.get("reason", "pose_stale")
        # 同 _est()：max(0.0, ...) 只保证报告值为非负，**不**能让跨域错误触发出停车。
        # 安全性来自 tick 与 _stereo_at 同域（都是 Pacer 的 Tick.actual / perf_counter）。
        if block is None and self._dashboard_visible:
            # SteamVR Dashboard 遮挡镜像眼，暂停自主移动且不误报 stereo_stale。
            block = "dashboard_visible"
        if block is None and (stereo_at is None or max(0.0, tick - stereo_at) > c.stereo_stale_s):
            # 双目断了就没有近距急停，不能盲走。
            block = "stereo_stale"
        self._drive_block = block
        if block is not None:
            self._reset_avoid()
            self._halt()
            return
        dc, dl, dr = clr
        floor_ok, _floor_n, drop_n, steep_drop = fsafe
        cur_xy = (float(est["xy"][0]), float(est["xy"][1])) if est.get("xy") is not None else None
        _th_raw = est.get("theta")
        th_cur = float(_th_raw) if (_th_raw is not None and math.isfinite(float(_th_raw))) else None
        v_cur = float(np.hypot(*self.dr._v)) if c.local_avoid else 0.0
        # 按当前速度动态拉长急停距离（高速 ~1.6 m，低速 0.70 m），并加 0.20 m 释放滞回防停-走抖动。
        dyn_stop = max(c.stop_ahead_m, 0.45 + 0.30 * v_cur) if c.local_avoid else c.stop_ahead_m
        prev_stopped = self._avoid_stopped
        if c.local_avoid:
            if prev_stopped:
                near_eff = bool(near or steep_drop or dc < (dyn_stop + 0.20))
            else:
                near_eff = bool(near or steep_drop or dc < dyn_stop)
            self._avoid_stopped = near_eff
            # 实际移动离开旧卡点 >=0.45 m 后才解锁转向方向与振荡计数
            if cur_xy is not None and self._avoid_osc_xy is not None:
                if math.hypot(cur_xy[0] - self._avoid_osc_xy[0], cur_xy[1] - self._avoid_osc_xy[1]) >= 0.45:
                    self._avoid_osc_times.clear()
                    self._avoid_osc_xy = None
                    self._avoid_pivot_locked = False
            # 短暂遮挡同样立即停车。证据尚未持续时，不启动额外的绕行转向，也不计入卡死次数。
            entering_near = near_eff and (not prev_stopped or self._avoid_waiting_near)
            self._avoid_waiting_near = bool(entering_near and near and defer_pivot and not steep_drop)
            if self._avoid_waiting_near:
                self._avoid_clear_until = -math.inf
                self._avoid_pivot_used = False
            elif entering_near:
                # 刹停上升沿：锁死本次转向方向（绝不在中途左右反悔），并检测 8 s 内是否原地反复拉锯
                self._avoid_clear_until = -math.inf
                if cur_xy is not None:
                    if self._avoid_osc_xy is None:
                        self._avoid_osc_xy = cur_xy
                    self._avoid_osc_times.append(tick)
                    if (len(self._avoid_osc_times) >= 3
                            and (tick - self._avoid_osc_times[-3]) <= 8.0
                            and math.hypot(cur_xy[0] - self._avoid_osc_xy[0],
                                           cur_xy[1] - self._avoid_osc_xy[1]) < 0.45):
                        self._avoid_osc_cooldown_until = tick + 10.0
                if not self._avoid_pivot_locked:
                    if dc < 9.0:
                        if dl >= dr + 0.15:
                            self._avoid_pivot_sign = 1.0
                        elif dr >= dl + 0.15:
                            self._avoid_pivot_sign = -1.0
                    self._avoid_pivot_locked = True
                self._avoid_pivot_since = tick
                self._avoid_pivot_used = False
            elif prev_stopped and not near_eff:
                # 延后至拿到本拍 out / ng_cur / goal_err_rad 后再决定是否开启 avoid_clear。
                pass
            elif not near_eff and self._avoid_pivot_locked and (tick - self._avoid_pivot_since) > 4.0:
                self._avoid_pivot_locked = False
        else:
            near_eff = bool(near)
            self._reset_avoid()
        released_near = bool(c.local_avoid and prev_stopped and not near_eff)
        with self._nav_lock:
            is_plain_goto = bool(
                mode == "goto"
                and self._nav_goal_kind in ("goto", "goto_relative")
                and act_snap is None
                and self._route_look_at is None
                and self._follow_goal is None
                and self._nav_goal_id > 0
            )
            is_unified_nav = bool(
                is_plain_goto
                or (
                    mode == "explore"
                    and self._nav_goal_kind == "explore"
                    and act_snap is None
                    and self._route_look_at is None
                    and self._follow_goal is None
                    and self._nav_goal_id > 0
                )
            )
            use_two_stage_arrival = bool(
                is_plain_goto
                and (self._motion_feedback_fn is not None or self._unified_control_cb is not None)
            )
            if hasattr(self.session, "defer_goto_arrival"):
                self.session.defer_goto_arrival = use_two_stage_arrival
            out = self.session.step(est, local_stop=near_eff)
            ng_cur = self.session.ng
            map_obs = self._map_observation
            follower_cur = self.session.follower
            goal_xy_cur = self.session.goal_xy()
            goal_id_cur = int(self._nav_goal_id)
            goal_kind_cur = str(self._nav_goal_kind)
            goal_err_rad: float | None = None
            if cur_xy is not None and th_cur is not None and out.get("state") in ("following", "turning"):
                fn_ge = getattr(self.session, "_follower_goal_err", None)
                if callable(fn_ge):
                    ge = fn_ge(cur_xy, th_cur)
                    if ge is not None:
                        goal_err_rad = float(ge[0])
            step_info = {k: out.get(k) for k in
                         ("state", "reason", "forward", "turn_rate")}
            if c.local_avoid and dc < 9.0:
                step_info["clearance_m"] = [round(dc, 2), round(dl, 2), round(dr, 2)]
            step_avoid_gen = self._avoid_reset_gen
            self._last_step = dict(step_info)
        st_out = str(out.get("state") or "")
        if st_out == "arrived" and act_snap is None:
            if not is_plain_goto or self._goal_event_emitted_id != goal_id_cur:
                if is_plain_goto:
                    self._goal_event_emitted_id = goal_id_cur
                self._last_emitted_blocked = None
                self._emit_nav_event("arrived", {
                    "reason": str(out.get("reason") or "goal_reached"),
                    "xy_m": None if cur_xy is None else [round(cur_xy[0], 2), round(cur_xy[1], 2)],
                })
        elif st_out == "blocked":
            blk_r = str(out.get("reason") or "blocked")
            if blk_r != self._last_emitted_blocked:
                self._last_emitted_blocked = blk_r
                self._emit_nav_event("blocked", {
                    "reason": blk_r,
                    "xy_m": None if cur_xy is None else [round(cur_xy[0], 2), round(cur_xy[1], 2)],
                })
        elif st_out in ("following", "turning"):
            self._last_emitted_blocked = None
        if c.local_avoid:
            if out.get("state") == "stalled_scan":
                self._avoid_pivot_used = False
                self._avoid_clear_until = -math.inf
            elif released_near:
                # 刚通过 pivot 把障碍转出检测锥：仅在 pivot 有效窗内（<= 2.6 s）、前方已建栅格无 OCC、
                # 且朝向未与 A* 路径大角度背离（<= 80°）时，才锁定 1.0 s 短暂直行切过障碍边缘，
                # 防止 _stall_scan 转头正对墙体后被 avoid_clear 盲推进 OCC。
                ahead_ok = (ng_cur is None or (cur_xy is not None and th_cur is not None
                            and self._grid_ahead_clear_of_occ(ng_cur, cur_xy, th_cur)))
                err_ok = (goal_err_rad is None or abs(goal_err_rad) <= math.radians(80.0))
                if (self._avoid_pivot_used and (tick - self._avoid_pivot_since) <= 2.6
                        and dc >= dyn_stop + 0.20 and not steep_drop
                        and tick >= self._avoid_osc_cooldown_until
                        and ahead_ok and err_ok):
                    self._avoid_clear_until = tick + 1.0
                    self._avoid_clear_dir = self._avoid_pivot_sign
                    self._avoid_clear_xy = cur_xy
                self._avoid_pivot_used = False
        step_base_len = len(step_info)
        forward = float(out.get("forward") or 0.0)
        turn_rate = float(out.get("turn_rate") or 0.0)
        if steep_drop:
            step_info["drop_stop"] = True
        blind_active = False
        if (mode == "explore" and out.get("state") in ("blocked", "stalled_scan")
                and out.get("reason") in ("start_unknown", "stall_start_unknown")
                and c.cold_start_exit and not self._blind_exit_used
                and not self._is_airborne(tick) and self._vert_grounded is not False
                and cur_xy is not None):
            if self._blind_exit_scan_since == -math.inf:
                self._blind_exit_scan_since = tick
            grid_floor_ok = False
            if (not floor_ok and drop_n == 0 and not steep_drop
                    and not near_eff and dc >= 2.0 and min(dl, dr) >= 0.45):
                th_b = est.get("theta")
                if th_b is not None and math.isfinite(float(th_b)):
                    with self._nav_lock:
                        ng_b = self.session.ng
                    grid_floor_ok = self._cold_start_grid_floor_ahead(ng_b, cur_xy, float(th_b))
            if not near_eff and dc >= 1.5 and min(dl, dr) >= 0.45 and (floor_ok or grid_floor_ok) and not steep_drop:
                if self._blind_exit_origin is None:
                    self._blind_exit_origin = cur_xy
                    self._blind_exit_since = tick
                moved_b = math.hypot(cur_xy[0] - self._blind_exit_origin[0],
                                     cur_xy[1] - self._blind_exit_origin[1])
                if moved_b < 1.6 and (tick - self._blind_exit_since) <= 6.0:
                    forward = 0.35
                    turn_rate = 0.0
                    step_info = {
                        "state": "blind_spot_exit",
                        "reason": "start_unknown",
                        "forward": 0.35,
                        "turn_rate": 0.0,
                        "blind_moved_m": round(moved_b, 2),
                    }
                    if grid_floor_ok and not floor_ok:
                        step_info["floor_fallback"] = True
                    blind_active = True
                else:
                    self._blind_exit_used = True
                    self._blind_exit_done_at = tick
                    self._blind_exit_done_updates = int(self._map_updates)
                    with self._state_lock:
                        self._blind_exit_done_kf = int(self._kf_next_id) - 1
                    self._request_map_update()
            else:
                if (tick - self._blind_exit_scan_since) <= 12.0:
                    scan_r = math.radians(30.0)
                    forward = 0.0
                    turn_rate = scan_r
                    step_info = {
                        "state": "stalled_scan",
                        "reason": "start_unknown_scan",
                        "forward": 0.0,
                        "turn_rate": round(scan_r, 3),
                        "blind_scan": True,
                    }
                    blind_active = True
                else:
                    self._blind_exit_used = True
        elif out.get("reason") not in ("start_unknown", "stall_start_unknown"):
            self._blind_exit_origin = None
            self._blind_exit_since = -math.inf
            self._blind_exit_scan_since = -math.inf
            self._blind_exit_done_at = -math.inf
            self._blind_exit_done_updates = -1
            self._blind_exit_done_kf = -1
            if out.get("state") in ("following", "turning"):
                self._blind_exit_used = False
        if (not blind_active and mode == "explore"
                and out.get("state") in ("blocked", "stalled_scan")
                and out.get("reason") in ("start_unknown", "stall_start_unknown")
                and self._blind_exit_done_at > -math.inf):
            wait_age = tick - self._blind_exit_done_at
            waiting_map = (
                int(self._map_updates) <= self._blind_exit_done_updates
                or int(self._map_published_kf) < self._blind_exit_done_kf
            )
            # 脱盲缓行刚停下时新关键帧可能仍在建图队列里；在拿到包含该帧的新一次 map_updates 前
            # （最多等 6.0 s）先报 wait_map/blind_exit_wait_map，避免上层立刻误判 blocked。
            if 0.0 <= wait_age <= 6.0 and waiting_map:
                forward = 0.0
                turn_rate = 0.0
                step_info = {
                    "state": "wait_map",
                    "reason": "blind_exit_wait_map",
                    "forward": 0.0,
                    "turn_rate": 0.0,
                    "wait_s": round(wait_age, 2),
                }
                blind_active = True
            else:
                self._blind_exit_done_at = -math.inf
                self._blind_exit_done_updates = -1
                self._blind_exit_done_kf = -1
        esc_reasons = ("start_obstacle", "stall_start_obstacle", "start_too_narrow", "stall_start_too_narrow")
        if (not blind_active and mode in ("goto", "explore")
                and out.get("state") in ("blocked", "stalled_scan")
                and out.get("reason") in esc_reasons
                and c.obstacle_escape and not self._obs_esc_used
                and not self._is_airborne(tick) and self._vert_grounded is not False
                and cur_xy is not None and th_cur is not None):
            esc_kind = "start_too_narrow" if "narrow" in str(out.get("reason") or "") else "start_obstacle"
            esc_tgt = self._grid_escape_heading(ng_cur, cur_xy, 2.5)
            esc_yaw = esc_tgt[0] if esc_tgt is not None else None
            if self._obs_esc_scan_since == -math.inf:
                self._obs_esc_scan_since = tick
                if esc_yaw is not None:
                    self._obs_esc_dir = 1.0 if _wrap(esc_yaw - th_cur) >= 0.0 else -1.0
                else:
                    self._obs_esc_dir = 1.0 if dl >= dr else -1.0
            near_center = (ng_cur is not None and hasattr(ng_cur, "snap_to_center")
                           and ng_cur.snap_to_center(cur_xy, 0.35) is not None)
            yaw_ok = (esc_yaw is None or abs(_wrap(esc_yaw - th_cur)) <= math.radians(55.0))
            grid_floor_ok_e = False
            if (not floor_ok and drop_n == 0 and not steep_drop
                    and not near_eff and dc >= 1.5 and min(dl, dr) >= 0.40):
                grid_floor_ok_e = self._cold_start_grid_floor_ahead(ng_cur, cur_xy, th_cur)
            if near_center and self._obs_esc_origin is not None:
                self._obs_esc_used = True
                self._obs_esc_done_at = tick
                self._obs_esc_done_updates = int(self._map_updates)
                with self._state_lock:
                    self._obs_esc_done_kf = int(self._kf_next_id) - 1
                self._request_map_update()
            elif (not near_eff and dc >= 1.15 and min(dl, dr) >= 0.40
                  and (floor_ok or grid_floor_ok_e) and not steep_drop
                  and yaw_ok and self._grid_ahead_safe_for_escape(ng_cur, cur_xy, th_cur)):
                if self._obs_esc_origin is None:
                    self._obs_esc_origin = cur_xy
                    self._obs_esc_since = tick
                    self._obs_esc_req_at = 0.0
                moved_e = math.hypot(cur_xy[0] - self._obs_esc_origin[0],
                                     cur_xy[1] - self._obs_esc_origin[1])
                esc_stalled = (tick - self._obs_esc_since) >= 1.8 and moved_e < 0.08
                if not esc_stalled and moved_e < 1.2 and (tick - self._obs_esc_since) <= 5.0:
                    forward = 0.30
                    if esc_yaw is not None:
                        err_e = _wrap(esc_yaw - th_cur)
                        turn_rate = float(np.clip(err_e * 1.2, -math.radians(35.0), math.radians(35.0)))
                    else:
                        turn_rate = 0.0
                    if moved_e >= self._obs_esc_req_at + 0.35:
                        self._obs_esc_req_at = moved_e
                        self._request_map_update()
                    step_info = {
                        "state": "obstacle_escape",
                        "reason": esc_kind,
                        "forward": 0.30,
                        "turn_rate": round(turn_rate, 3),
                        "escape_moved_m": round(moved_e, 2),
                    }
                    blind_active = True
                else:
                    if esc_stalled and c.bump_barrier_detect and th_cur is not None:
                        bump_r = 0.35
                        bump_off = bump_r + float(getattr(self.session, "radius_m", 0.25)) + 0.15
                        bx_w = cur_xy[0] + math.cos(th_cur) * bump_off
                        by_w = cur_xy[1] + math.sin(th_cur) * bump_off
                        with self._nav_lock:
                            note_fn = getattr(self.session, "note_physical_bump", None)
                            if callable(note_fn):
                                note_fn(bx_w, by_w, radius_m=bump_r, promote_hits=1)
                        self._emit_nav_event("bump_barrier", {"xy_m": [round(bx_w, 2), round(by_w, 2)], "source": "obstacle_escape"})
                        forward = 0.0
                        turn_rate = 0.0
                    self._obs_esc_used = True
                    self._obs_esc_done_at = tick
                    self._obs_esc_done_updates = int(self._map_updates)
                    with self._state_lock:
                        self._obs_esc_done_kf = int(self._kf_next_id) - 1
                    self._request_map_update()
            else:
                if (tick - self._obs_esc_scan_since) <= 12.0:
                    scan_r = self._obs_esc_dir * math.radians(40.0)
                    forward = 0.0
                    turn_rate = scan_r
                    step_info = {
                        "state": "stalled_scan",
                        "reason": "start_obstacle_scan",
                        "forward": 0.0,
                        "turn_rate": round(scan_r, 3),
                        "obstacle_escape_scan": True,
                    }
                    blind_active = True
                else:
                    self._obs_esc_used = True
        elif out.get("reason") not in esc_reasons:
            self._obs_esc_origin = None
            self._obs_esc_since = -math.inf
            self._obs_esc_scan_since = -math.inf
            self._obs_esc_req_at = 0.0
            self._obs_esc_done_at = -math.inf
            self._obs_esc_done_updates = -1
            self._obs_esc_done_kf = -1
            if out.get("state") in ("following", "turning"):
                self._obs_esc_used = False
        if (not blind_active and mode in ("goto", "explore")
                and out.get("state") in ("blocked", "stalled_scan")
                and out.get("reason") in esc_reasons
                and self._obs_esc_done_at > -math.inf):
            wait_age_e = tick - self._obs_esc_done_at
            waiting_map_e = (
                int(self._map_updates) <= self._obs_esc_done_updates
                or int(self._map_published_kf) < self._obs_esc_done_kf
            )
            if 0.0 <= wait_age_e <= 4.0 and waiting_map_e:
                forward = 0.0
                turn_rate = 0.0
                step_info = {
                    "state": "wait_map",
                    "reason": "obstacle_escape_wait_map",
                    "forward": 0.0,
                    "turn_rate": 0.0,
                    "wait_s": round(wait_age_e, 2),
                }
                blind_active = True
            else:
                self._obs_esc_done_at = -math.inf
                self._obs_esc_done_updates = -1
                self._obs_esc_done_kf = -1
        if blind_active:
            with self._nav_lock:
                if self._avoid_reset_gen == step_avoid_gen:
                    self._last_step = dict(step_info)
        elif c.local_avoid and dc < 9.0:
            in_clear = (not near_eff and tick < self._avoid_clear_until
                        and dc >= c.stop_ahead_m + 0.15 and self._avoid_clear_dir != 0.0)
            if in_clear and cur_xy is not None and self._avoid_clear_xy is not None:
                if math.hypot(cur_xy[0] - self._avoid_clear_xy[0], cur_xy[1] - self._avoid_clear_xy[1]) >= 0.50:
                    self._avoid_clear_until = -math.inf
                    in_clear = False
            if in_clear and out.get("state") in ("following", "turning"):
                still_ok = (not steep_drop
                            and (ng_cur is None or (cur_xy is not None and th_cur is not None
                                 and self._grid_ahead_clear_of_occ(ng_cur, cur_xy, th_cur)))
                            and (goal_err_rad is None or abs(goal_err_rad) <= math.radians(80.0)))
                if not still_ok:
                    self._avoid_clear_until = -math.inf
                    in_clear = False
            if in_clear and out.get("state") in ("following", "turning"):
                # 脱困切过窗口：即使 PathFollower 要求原地 turning 往回拐，也先向前缓行半步、
                # 并禁止朝刚绕开的障碍侧回转，直到该侧也空旷或已前进 0.50 m。
                forward = float(np.clip(max(forward, 0.35), 0.35, 0.50))
                blocked_side = dr if self._avoid_clear_dir > 0.0 else dl
                if turn_rate * self._avoid_clear_dir < 0.0 and blocked_side < 1.8:
                    turn_rate = 0.0
                step_info["avoid_clear"] = True
            elif forward > 0.0 and not near_eff:
                # P0: 将 0.28 最低前进轴限制在巡航段（remain > 0.80 m），抵近终点段放开以便按停距提前制动。
                rem_out = out.get("remaining_m")
                in_cruise_floor = (
                    rem_out is None
                    or not math.isfinite(float(rem_out))
                    or float(rem_out) > CRUISE_FLOOR_MIN_REMAIN_M
                )
                walk_floor = min(forward, CRUISE_MIN_FORWARD_AXIS) if in_cruise_floor else 0.0
                if dc < 2.2:
                    slow = float(np.clip((dc - dyn_stop) / max(0.45, 2.2 - dyn_stop), 0.25, 1.0))
                    forward = max(walk_floor, forward * slow)
                    step_info["avoid_slow"] = round(slow, 2)
                # 窄通道限速（两侧余隙最大值 1.5 -> 0.8 m 线性过渡到 0.45，避免硬阶跃与反复停-走）
                side_max = max(dl, dr) if (math.isfinite(dl) and math.isfinite(dr)) else math.inf
                if side_max < 1.5:
                    frac = float(np.clip((side_max - 0.8) / (1.5 - 0.8), 0.0, 1.0))
                    narrow_cap = 0.45 + (1.0 - 0.45) * frac
                    if forward > narrow_cap:
                        forward = max(walk_floor, narrow_cap)
                        step_info["avoid_narrow"] = True
                # 2.0 m 内或真正贴身（<0.62 m）窄侧距内：用较平缓的 EMA 居中，
                # 避免单帧侧向毛刺（旧 0.45 权重 1 帧即冲过 0.30 触发急躲）或 0.7–0.95 m 远的路边家具引发无故左右闪避。
                narrow = (dl < 1.2 and dr < 1.2)
                side_min = min(dl, dr)
                diff_thr = 0.24 if narrow else 0.35
                front_open = (dc >= 2.0)
                side_trigger_m = 0.62 if front_open else 0.95
                if (dc < 2.0 or side_min < side_trigger_m) and abs(dl - dr) > diff_thr:
                    if front_open:
                        closeness = float(np.clip((side_trigger_m - side_min) / max(0.25, side_trigger_m - 0.18), 0.0, 0.85))
                        bias_gain = 0.55
                    else:
                        closeness = float(np.clip((2.0 - min(dc, side_min + 0.65)) / 1.35, 0.2, 1.0))
                        bias_gain = 0.75
                    raw_bias = float(np.clip((dl - dr) / 1.00, -1.0, 1.0)) * closeness
                    self._avoid_bias_ema = 0.72 * self._avoid_bias_ema + 0.28 * raw_bias
                    max_tr = math.radians(65.0)
                    turn_rate = float(np.clip(turn_rate + self._avoid_bias_ema * bias_gain, -max_tr, max_tr))
                    step_info["avoid_turn"] = round(turn_rate, 3)
                else:
                    self._avoid_bias_ema *= 0.5
            elif near_eff and v_cur < 1.5 and (near or dc < dyn_stop + 0.05):
                pivot_can_run = (
                    not self._avoid_waiting_near and tick >= self._avoid_osc_cooldown_until
                    and (tick - self._avoid_pivot_since) <= 2.2
                )
                is_local_turn = (out.get("state") == "turning" and out.get("reason") == "local_obstacle_turn")
                # avoid_pivot（±45°/s）一旦启动，在 2.2 s 窗与 |err| <= 75° 内禁止 local_obstacle_turn（∓90°/s）
                # 反向把头甩回 20° 边界内（消除 s12 实测 ~3.3 Hz 的 ±4.5°/∓9.0° 高频抖头）；
                # 若 A* 规划了 > 75° 的大角度绕行或 2.2 s 窗已过，则立即让位并关闭本次 pivot 防在边界反复拉锯。
                pivot_fight = (
                    self._avoid_pivot_used and pivot_can_run and is_local_turn
                    and turn_rate * self._avoid_pivot_sign < 0.0
                    and goal_err_rad is not None and abs(goal_err_rad) <= math.radians(75.0)
                )
                if pivot_can_run and ((out.get("state") == "stopped" and out.get("reason") == "local_obstacle" and turn_rate == 0.0) or pivot_fight):
                    if self._avoid_pivot_used or max(dl, dr) > 1.25 or (abs(dl - dr) > 0.15 and max(dl, dr) > 0.85):
                        self._avoid_pivot_used = True
                        forward = 0.0
                        turn_rate = self._avoid_pivot_sign * math.radians(45.0)
                        step_info["avoid_pivot"] = round(turn_rate, 3)
                elif is_local_turn and turn_rate * self._avoid_pivot_sign < 0.0:
                    self._avoid_pivot_used = False
                    self._avoid_pivot_since = -math.inf
            if len(step_info) != step_base_len:
                with self._nav_lock:
                    if self._avoid_reset_gen == step_avoid_gen:
                        self._last_step = dict(step_info)
        # 透明玻璃 / 空气墙 / 贴墙硬顶碰壁闭环：
        # 只要下发前推（>= 0.05）且未触发近距急停（含 avoid_slow 压低速度与 0.7~1.2 m 盲区及斜向贴墙抖动），
        # 持续 1.8 s（低速 <0.25 m/s）或 2.2 s（碰撞体滑移抖动）净位移 < 0.12 m -> 立刻停车、打物理障碍并重规划。
        # 若底层 ARDY 仍处于 awaiting_walk_start（尚未真正向 VRChat 推摇杆），暂停累计碰壁时长避免误打假障碍。
        awaiting_walk_start = False
        aw_fn = self._awaiting_walk_start_fn
        if callable(aw_fn):
            try:
                awaiting_walk_start = bool(aw_fn())
            except Exception:
                awaiting_walk_start = False
        if (c.bump_barrier_detect and not blind_active and forward >= 0.05
                and not near_eff and (out.get("state") == "following" or step_info.get("avoid_clear"))
                and cur_xy is not None and th_cur is not None and ng_cur is not None
                and tick >= self._push_bump_cd_until):
            if awaiting_walk_start:
                if self._push_stall_origin is None:
                    self._push_stall_origin = cur_xy
                self._push_stall_prev_t = tick
            elif self._push_stall_origin is None:
                self._push_stall_origin = cur_xy
                self._push_stall_s = 0.0
                self._push_stall_prev_t = tick
            elif math.hypot(cur_xy[0] - self._push_stall_origin[0], cur_xy[1] - self._push_stall_origin[1]) >= 0.12:
                self._push_stall_origin = cur_xy
                self._push_stall_s = 0.0
                self._push_stall_prev_t = tick
            else:
                dt_p = tick - self._push_stall_prev_t
                if 0.0 < dt_p <= 0.5:
                    self._push_stall_s += dt_p
                self._push_stall_prev_t = tick
                stall_thr_s = 1.8 if v_cur < 0.25 else 2.2
                if self._push_stall_s >= stall_thr_s:
                    bump_r = 0.35
                    bump_off = bump_r + float(getattr(self.session, "radius_m", 0.25)) + 0.15
                    bx_w = cur_xy[0] + math.cos(th_cur) * bump_off
                    by_w = cur_xy[1] + math.sin(th_cur) * bump_off
                    with self._nav_lock:
                        note_fn = getattr(self.session, "note_physical_bump", None)
                        if callable(note_fn):
                            note_fn(bx_w, by_w, radius_m=bump_r, promote_hits=1)
                        step_info["bump_barrier_added"] = [round(bx_w, 2), round(by_w, 2)]
                        if self._avoid_reset_gen == step_avoid_gen:
                            self._last_step = dict(step_info)
                    self._push_stall_origin = None
                    self._push_stall_s = 0.0
                    self._push_stall_prev_t = -math.inf
                    self._push_bump_cd_until = tick + 2.5
                    forward = 0.0
                    self._emit_nav_event("bump_barrier", {"xy_m": [round(bx_w, 2), round(by_w, 2)]})
                    self._request_map_update()
        else:
            self._push_stall_origin = None
            self._push_stall_s = 0.0
            self._push_stall_prev_t = -math.inf
        # 使用本拍实际跟随的地图。仅限制普通前进，不改变停车、转向和独立的脱困动作。
        map_cap = None
        if (c.map_adaptive_refresh and map_obs is not None and mode in ("goto", "explore")
                and st_out == "following" and not blind_active and not near_eff and not steep_drop
                and forward > 0.0):
            map_cap = map_obs.forward_cap(tick, self.dr.dist_m, c.kf_dist_m)
        # 发布同一时刻一致的 10 Hz 导航运动快照（供 P0/P1 50 Hz 控制器与影子对比共用）
        nav_snap = self._build_locomotion_snapshot(
            tick=tick,
            mode=mode,
            goal_id=goal_id_cur,
            goal_kind=goal_kind_cur,
            goal_xy_m=goal_xy_cur,
            follower=follower_cur,
            out=out,
            step_info=step_info,
            forward_axis=forward,
            turn_rate_rps=turn_rate,
            est=est,
            near_eff=near_eff,
            steep_drop=steep_drop,
            clr=clr,
            goal_err_rad=goal_err_rad,
            map_speed_cap_mps=map_cap,
        )
        if map_cap is not None:
            forward = nav_snap.desired_forward_axis
            step_info.update(map_speed_cap_mps=round(map_cap, 3), forward=forward)
            with self._nav_lock:
                if self._avoid_reset_gen == step_avoid_gen:
                    self._last_step = dict(step_info)
        with self._state_lock:
            self._locomotion_snapshot = nav_snap

        # P1 统一接管（普通 NavMesh goto / goto_relative 与自主 explore）：单回调原子交接，避免同一拍分别写转向和前进。
        owner_snap = nav_snap if is_unified_nav and not blind_active else None
        if owner_snap is not None or not early_handover:
            taken_over = self._dispatch_unified_control(owner_snap)
            if taken_over is None:
                return
            if taken_over:
                self._moving = bool(
                    nav_snap.state in ("following", "turning", "arriving")
                    or forward > 0.0
                    or abs(turn_rate) > 0.0
                )
                return

        # P0 两阶段到达确认（旧版/影子模式同样生效）：进入容差后先保留目标停稳，确认后才清目标并发一次 arrived。
        if is_plain_goto and st_out == "arriving":
            self._halt(soft=bool(not near_eff and not steep_drop))
            if self._motion_feedback_fn is not None:
                try:
                    fb_sample, axes_zero_now = self._motion_feedback_fn()
                except Exception:
                    fb_sample = MotionFeedbackSample(available=False, reason="feedback_read_error")
                    axes_zero_now = False
                arr_res = self._arrival_tracker.update(
                    now_s=tick,
                    goal_id=goal_id_cur,
                    in_goal_tol=True,
                    axes_zero=bool(axes_zero_now),
                    feedback=fb_sample,
                    pose_xy_m=nav_snap.pose_xy_m,
                    pose_at_s=nav_snap.pose_at_s,
                    pose_stale=nav_snap.pose_stale,
                    grounded=nav_snap.grounded,
                    falling=nav_snap.falling,
                    airborne=nav_snap.airborne,
                    odometry_m=nav_snap.odometry_m,
                    map_shift_rev=nav_snap.map_shift_rev,
                )
                if arr_res.status == "arrived":
                    self.confirm_goal_arrived(
                        goal_id_cur,
                        first_tol_to_settled_m=arr_res.first_tol_to_settled_m,
                        first_tol_odometry_m=arr_res.first_tol_odometry_m,
                        first_tol_map_correction_m=arr_res.first_tol_map_correction_m,
                    )
                elif arr_res.status == "unconfirmed":
                    self.abort_goal_unconfirmed(goal_id_cur, arr_res.reason or "settle_timeout")
            return
        elif is_plain_goto and self._arrival_tracker.active:
            # 曾进入容差后离开：通知确认器重置本轮停稳计时并触发短路径重验
            self._arrival_tracker.update(
                now_s=tick,
                goal_id=goal_id_cur,
                in_goal_tol=False,
                axes_zero=True,
                feedback=MotionFeedbackSample(available=False, reason="left_tolerance"),
                pose_xy_m=nav_snap.pose_xy_m,
                pose_at_s=nav_snap.pose_at_s,
                pose_stale=nav_snap.pose_stale,
                grounded=nav_snap.grounded,
                falling=nav_snap.falling,
                airborne=nav_snap.airborne,
                odometry_m=nav_snap.odometry_m,
                map_shift_rev=nav_snap.map_shift_rev,
            )

        # 旧版/影子模式短步门控：在 0.30..0.65 m 内若因高避障偏置关闭路点且短路径未通过校验，禁止退回无终点巡航推杆
        if is_plain_goto and forward > 0.0 and ng_cur is not None:
            dist_short = (
                nav_snap.direct_goal_dist_m
                if nav_snap.direct_goal_dist_m is not None
                else nav_snap.effective_remaining_m()
            )
            if (
                dist_short is not None
                and nav_snap.goal_tol_m < dist_short <= 0.65
                and not nav_snap.path_waypoints_usable
                and nav_snap.path_waypoints_block_reason in ("avoid_bias_high", "local_avoid_override")
                and not nav_snap.short_step_allowed
            ):
                forward = 0.0
                step_info["short_step_block"] = (
                    nav_snap.short_step_block_reason or nav_snap.path_waypoints_block_reason
                )
                with self._nav_lock:
                    if self._avoid_reset_gen == step_avoid_gen:
                        self._last_step = dict(step_info)

        if forward <= 0.0 and turn_rate == 0.0:
            _soft_wait_map = bool(
                st_out == "wait_map"
                and str(step_info.get("reason") or "") in ("replanning", "frontier_pause", "need_plan", "")
            )
            self._halt(soft=bool((st_out == "arrived" or _soft_wait_map) and not near_eff and not steep_drop))
            return
        self._moving = True
        if forward <= 0.0 and self._last_sent_forward:
            # 行走切入原地转向（forward 归零但 turn_rate 非零）：立刻停止前向移动，
            # 防止旧的 400 ms move_hold_ms 继续向前推杆导致边原地转边滑步。
            self._last_sent_forward = False
            try:
                if near_eff or steep_drop:
                    self._stop_motion()
                else:
                    self._soft_stop_motion()
            except Exception as exc:  # noqa: BLE001
                self._fail("stop_motion", exc)
        if turn_rate != 0.0:
            # correction_deg 相对**当前实际** yaw 算目标，每拍重发不会累加超调。
            self._send_turn(math.degrees(turn_rate) / c.control_hz)
        if forward > 0.0:
            self._last_sent_forward = True
            self._send_move(min(1.0, forward), c.move_hold_ms)

    def follow_route(
        self,
        waypoints: Sequence[Sequence[float]],
        *,
        look_at_xy: Sequence[float] | None = None,
        look_at_yaw_deg: float | None = None,
        clamp: bool = True,
    ) -> dict[str, Any]:
        """沿模型自绘的 2..8 个途经锚点（nav_map_xy_world_m）做 A* 安全胶合并 10 Hz 连续跟踪，终点可选自动朝向 look_at_xy。"""
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        raw_pts: list[tuple[float, float]] = []
        for item in waypoints or ():
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    fx, fy = float(item[0]), float(item[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fx) and math.isfinite(fy):
                    if not raw_pts or math.hypot(fx - raw_pts[-1][0], fy - raw_pts[-1][1]) >= 0.35:
                        raw_pts.append((fx, fy))
                    if len(raw_pts) >= 8:
                        break
        if not raw_pts:
            return {"ok": False, "reason": "waypoints_required"}

        look_xy_clean: list[float] | None = None
        if isinstance(look_at_xy, (list, tuple)) and len(look_at_xy) >= 2:
            try:
                lx, ly = float(look_at_xy[0]), float(look_at_xy[1])
                if math.isfinite(lx) and math.isfinite(ly):
                    look_xy_clean = [round(lx, 3), round(ly, 3)]
            except (TypeError, ValueError):
                look_xy_clean = None
        look_yaw_clean: float | None = None
        if look_at_yaw_deg is not None:
            try:
                lyaw = float(look_at_yaw_deg)
                if math.isfinite(lyaw):
                    look_yaw_clean = round(lyaw, 1)
            except (TypeError, ValueError):
                look_yaw_clean = None

        with self._nav_lock:
            ng = self.session.ng
        est = self._est()
        here_xy: tuple[float, float] | None = (
            (float(est["xy"][0]), float(est["xy"][1]))
            if est.get("state") == "localized" and est.get("xy") is not None
            else None
        )
        safe_pts: list[tuple[float, float]] = []
        clamped_any = False
        if clamp and ng is not None and here_xy is not None:
            prev_pt = here_xy
            for pt in raw_pts:
                if ng.classify(pt) == "free_center":
                    safe_pt = pt
                else:
                    sn = ng.snap_to_center(pt, 1.4)
                    if sn is not None:
                        safe_pt = ng.to_world(sn[0])
                        clamped_any = True
                    else:
                        hit = clamp_ray_to_center(ng, prev_pt, pt, stop_on_gap=False)
                        if hit is not None:
                            safe_pt = hit[0]
                            clamped_any = True
                        else:
                            continue
                if not safe_pts or math.hypot(safe_pt[0] - safe_pts[-1][0], safe_pt[1] - safe_pts[-1][1]) >= 0.35:
                    safe_pts.append((round(float(safe_pt[0]), 3), round(float(safe_pt[1]), 3)))
                    prev_pt = safe_pts[-1]
            if not safe_pts:
                return {
                    "ok": False,
                    "reason": "no_reachable_waypoints",
                    "requested_waypoints": [[round(p[0], 2), round(p[1], 2)] for p in raw_pts],
                }
        else:
            safe_pts = [(round(p[0], 3), round(p[1], 3)) for p in raw_pts]

        with self._nav_lock:
            if self._respawn_reloc_pending:
                return {"ok": False, "reason": "respawn_relocalizing"}
            if self._respawn_reloc_failed:
                return {"ok": False, "reason": "respawn_reloc_failed"}
            if not len(self.mapper):
                return {"ok": False, "reason": "no_keyframes_yet"}
            self._active_landmark = None
            self._find_goal = None
            self._follow_goal = None
            self._landmark_fallback_tried = False
            self._blind_exit_used = False
            self._obs_esc_used = False
            self._avoid_reset_gen += 1
            self._nav_goal_id = next(self._goal_id_seq)
            self._nav_goal_kind = "route"
            self._arrival_tracker.reset()
            if look_xy_clean is not None or look_yaw_clean is not None:
                self._route_look_at = {
                    "xy_world": look_xy_clean,
                    "yaw_deg": look_yaw_clean,
                    "state": "approaching",
                }
            else:
                self._route_look_at = None
            self.session.goto_route(safe_pts)
        self._request_map_update()

        total_m = 0.0
        cur_p = here_xy or safe_pts[0]
        for p in safe_pts:
            total_m += math.hypot(p[0] - cur_p[0], p[1] - cur_p[1])
            cur_p = p
        eta = self._estimate_goal_eta(safe_pts[-1][0], safe_pts[-1][1])
        return {
            "ok": True,
            "mode": "goto",
            "route": True,
            "waypoints_xy_m": [[p[0], p[1]] for p in safe_pts],
            "goal_xy_m": [safe_pts[-1][0], safe_pts[-1][1]],
            "look_at_xy": look_xy_clean,
            "look_at_yaw_deg": look_yaw_clean,
            "clamped": clamped_any,
            "route_length_m": round(total_m, 2),
            "eta_s": round(max(float(eta.get("eta_s") or 0.0), total_m / 1.15), 1),
            "event_seq": self.event_seq(),
        }

    # ---- 对外 API（导航系世界米）----
    def goto(
        self,
        x: float,
        y: float,
        *,
        clamp: bool = False,
        _goal_kind: str = "goto",
    ) -> dict[str, Any]:
        if not (math.isfinite(x) and math.isfinite(y)):
            return {"ok": False, "reason": "target_not_finite"}
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        tx, ty = float(x), float(y)
        clamped = False
        clamp_reason: str | None = None
        if clamp:
            with self._nav_lock:
                ng = self.session.ng
            est = self._est()
            if ng is None or est.get("state") != "localized" or est.get("xy") is None:
                return {
                    "ok": False,
                    "reason": "no_map_yet" if ng is None else str(est.get("reason") or "not_localized"),
                }
            here = (float(est["xy"][0]), float(est["xy"][1]))
            hit = clamp_ray_to_center(ng, here, (tx, ty), stop_on_gap=False)
            if hit is None:
                if ng.snap_to_center(here, 0.5) is None:
                    return {
                        "ok": False, "reason": f"start_{ng.classify(here)}",
                        "clamped": False,
                        "requested_xy_m": [round(tx, 3), round(ty, 3)],
                    }
                return {
                    "ok": False, "reason": "no_reachable_point_toward_goal",
                    "requested_xy_m": [round(tx, 3), round(ty, 3)],
                }
            (tx, ty), _d, clamped, clamp_reason = hit
        with self._nav_lock:
            if self._respawn_reloc_pending:
                return {"ok": False, "reason": "respawn_relocalizing"}
            if self._respawn_reloc_failed:
                return {"ok": False, "reason": "respawn_reloc_failed"}
            if not len(self.mapper):
                return {"ok": False, "reason": "no_keyframes_yet"}
            self._active_landmark = None
            self._route_look_at = None
            self._find_goal = None
            self._follow_goal = None
            self._landmark_fallback_tried = False
            self._blind_exit_used = False
            self._obs_esc_used = False
            self._avoid_reset_gen += 1
            self._nav_goal_id = next(self._goal_id_seq)
            self._nav_goal_kind = str(_goal_kind or "goto")
            self._arrival_tracker.reset()
            self.session.goto((float(tx), float(ty)))
        self._request_map_update()
        eta = self._estimate_goal_eta(float(tx), float(ty))
        resp: dict[str, Any] = {
            "ok": True, "mode": "goto",
            "goal_xy_m": [round(tx, 3), round(ty, 3)] if clamp else [float(tx), float(ty)],
            **eta,
        }
        if clamp:
            resp["clamped"] = bool(clamped)
            resp["requested_xy_m"] = [round(float(x), 3), round(float(y), 3)]
            resp["clamp_reason"] = clamp_reason
        return resp

    _REL_DIR_DEG: dict[str, float] = {
        "front": 0.0, "forward": 0.0, "ahead": 0.0, "f": 0.0,
        "front-left": 45.0, "front_left": 45.0, "fl": 45.0,
        "left": 90.0, "l": 90.0,
        "back-left": 135.0, "back_left": 135.0, "bl": 135.0,
        "back": 180.0, "backward": 180.0, "behind": 180.0, "b": 180.0,
        "back-right": -135.0, "back_right": -135.0, "br": -135.0,
        "right": -90.0, "r": -90.0,
        "front-right": -45.0, "front_right": -45.0, "fr": -45.0,
    }
    _COMPASS_DIR_DEG: dict[str, float] = {
        "e": 0.0, "east": 0.0,
        "ne": 45.0, "northeast": 45.0,
        "n": 90.0, "north": 90.0,
        "nw": 135.0, "northwest": 135.0,
        "w": 180.0, "west": 180.0,
        "sw": -135.0, "southwest": -135.0,
        "s": -90.0, "south": -90.0,
        "se": -45.0, "southeast": -45.0,
    }

    def expression_motion_block(self, forward: float, right: float) -> str | None:
        """播放中每拍复核，保留松杆距离。"""
        speed = math.hypot(forward, right)
        if speed <= 0.0:
            return None
        k = (0.45 + 0.35 * speed) / speed
        return self.expression_path_limit([(forward * k, right * k)])[1]

    def expression_path_limit(self, path: list[tuple[float, float]]) -> tuple[float, str | None]:
        """按角色局部坐标的折线逐格检查，返回连续可走长度和首个阻断原因。"""
        if not self.running or not self.drive_enabled or self._moving:
            return 0.0, "navmesh_unavailable"
        block = self._drive_block_reason()
        if block:
            return 0.0, block
        with self._nav_lock:
            if self.session.mode not in ("idle", "done") or self._route_look_at is not None:
                return 0.0, "navigation_busy"
            ng = self.session.ng
        with self._state_lock:
            at, near, floor = self._stereo_at, self._near, self._floor_safe
        if self._dashboard_visible or at is None or not 0 <= self._clock() - at <= self.cfg.stereo_stale_s:
            return 0.0, "stereo_unavailable"
        if self._fall_active or self._recovering:
            return 0.0, "fall_or_recovery"
        est = self._est()
        if ng is None or est.get("state") != "localized" or est.get("xy") is None or est.get("theta") is None:
            return 0.0, "not_localized"
        x, y = est["xy"]
        theta = float(est["theta"])
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # 已走过的地面即便双目暂时看不到，也可由 NavGrid.build 认定为中心格。
        # 起点和沿途用同一判据。窄处仍只允许从观测空地向外退，真实障碍始终优先。
        def traversable(cell: tuple[int, int]) -> bool:
            if not ng.inside(cell):
                return False
            raw = ng.grid[cell]
            return raw == FREE or (raw == UNK and bool(ng.center[cell]))

        rc = ng.to_cell((x, y))
        if not traversable(rc):
            return 0.0, "start_not_free"
        # 不吸附到远处格子。狭窄起点只能沿已知地面、净空不减的方向退回中心区。
        centered = bool(ng.center[rc])
        clearance = float(ng.clearance[rc])
        step = max(0.01, ng.meta.cell_world_m * 0.45)
        pf = pr = length = 0.0
        for fwd, right in path:
            if not math.isfinite(fwd) or not math.isfinite(right):
                return length, "invalid_trajectory"
            df, dr = fwd - pf, right - pr
            dist = math.hypot(df, dr)
            if dist > 8.0:
                return length, "invalid_trajectory"
            # 双目近障和地面采样均朝前，后退、侧移仍严格验证实际经过的地图格。
            if fwd > 0 and fwd >= 0.5 * abs(right):
                if near:
                    return length, "front_obstacle"
                if floor[3] or (not floor[0] and floor[2] > 0):
                    return length, "front_drop"
            count = max(1, math.ceil(dist / step))
            for i in range(1, count + 1):
                a, b = pf + df*i/count, pr + dr*i/count
                rc = ng.to_cell((x + cos_t*a + sin_t*b, y + sin_t*a - cos_t*b))
                if not traversable(rc):
                    return length, "corridor_blocked"
                gap = float(ng.clearance[rc])
                if not ng.center[rc]:
                    if centered or gap < clearance or length >= 0.35:
                        return length, "corridor_blocked"
                else:
                    centered = True
                clearance = gap
                length += dist / count
            pf, pr = fwd, right
        return (length, None) if centered else (0.0, "no_exit")

    def goto_relative(
        self,
        *,
        direction: str | None = None,
        bearing_deg: float | None = None,
        dist_m: float = 3.0,
    ) -> dict[str, Any]:
        """沿相对自身方位（``front/left/...`` 或 ``bearing_deg``）或罗盘方位（``N/NE/...``）安全推进 ``dist_m``。

        仅沿当前 ``NavGrid`` 已知连通 ``FREE`` 中心区射线前向步进，遇 ``OCC``/``UNK`` 自动停在安全边界前。
        """
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        if not math.isfinite(float(dist_m)) or float(dist_m) < 0.35:
            return {"ok": False, "reason": "dist_m_too_small", "min_dist_m": 0.35}
        req_d = min(30.0, float(dist_m))
        with self._nav_lock:
            ng = self.session.ng
        est = self._est()
        if ng is None or est.get("state") != "localized" or est.get("xy") is None:
            return {
                "ok": False,
                "reason": "no_map_yet" if ng is None else str(est.get("reason") or "not_localized"),
            }
        here = (float(est["xy"][0]), float(est["xy"][1]))
        th_raw = est.get("theta")
        theta = float(th_raw) if (th_raw is not None and math.isfinite(float(th_raw))) else None
        world_ang: float | None = None
        dir_label: str
        if direction is not None and str(direction).strip():
            key = str(direction).strip().lower()
            if key in self._COMPASS_DIR_DEG:
                world_ang = math.radians(self._COMPASS_DIR_DEG[key])
                dir_label = key.upper()
            elif key in self._REL_DIR_DEG:
                if theta is None:
                    return {"ok": False, "reason": "heading_unavailable"}
                world_ang = theta + math.radians(self._REL_DIR_DEG[key])
                dir_label = key
            else:
                return {"ok": False, "reason": "invalid_direction", "direction": str(direction)}
        elif bearing_deg is not None:
            if theta is None:
                return {"ok": False, "reason": "heading_unavailable"}
            if not math.isfinite(float(bearing_deg)):
                return {"ok": False, "reason": "invalid_bearing"}
            world_ang = theta + math.radians(float(bearing_deg))
            dir_label = f"{float(bearing_deg):+.0f}deg"
        else:
            return {"ok": False, "reason": "direction_or_bearing_required"}
        assert world_ang is not None
        raw_target = (here[0] + math.cos(world_ang) * req_d, here[1] + math.sin(world_ang) * req_d)
        hit = clamp_ray_to_center(ng, here, raw_target, stop_on_gap=True)
        if hit is None:
            if ng.snap_to_center(here, 0.5) is None:
                return {
                    "ok": False, "reason": f"start_{ng.classify(here)}",
                    "direction": dir_label, "requested_dist_m": round(req_d, 2),
                }
            return {
                "ok": False, "reason": "blocked_in_direction",
                "direction": dir_label, "requested_dist_m": round(req_d, 2),
            }
        (gx, gy), act_d, clamped, clamp_reason = hit
        res = self.goto(gx, gy, _goal_kind="goto_relative")
        return {
            **res,
            "mode": "goto_relative",
            "direction": dir_label,
            "requested_dist_m": round(req_d, 2),
            "actual_dist_m": round(act_d, 2),
            "clamped": bool(clamped),
            "clamp_reason": clamp_reason,
        }

    def explore(self) -> dict[str, Any]:
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        with self._nav_lock:
            if self._respawn_reloc_pending:
                return {"ok": False, "reason": "respawn_relocalizing"}
            if self._respawn_reloc_failed:
                return {"ok": False, "reason": "respawn_reloc_failed"}
            self._active_landmark = None
            self._route_look_at = None
            self._find_goal = None
            self._follow_goal = None
            self._landmark_fallback_tried = False
            self._blind_exit_used = False
            self._obs_esc_used = False
            self._avoid_reset_gen += 1
            self._nav_goal_id = next(self._goal_id_seq)
            self._nav_goal_kind = "explore"
            self._arrival_tracker.reset()
            self.session.explore()
        self._request_map_update()
        return {"ok": True, "mode": "explore", "event_seq": self.event_seq()}

    def cancel(self, *, soft: bool = False) -> dict[str, Any]:
        with self._nav_lock:
            self._active_landmark = None
            self._route_look_at = None
            if self._find_goal is not None and self._find_goal.get("state") in ("searching", "found_approaching"):
                self._find_goal["state"] = "cancelled"
            self._find_goal = None
            if self._follow_goal is not None and self._follow_goal.get("state") not in ("arrived", "lost", "cancelled"):
                self._follow_goal["state"] = "cancelled"
            self._follow_goal = None
            self._landmark_fallback_tried = False
            self._blind_exit_used = False
            self._obs_esc_used = False
            self._avoid_reset_gen += 1
            self._nav_goal_id = 0
            self._nav_goal_kind = "idle"
            self._arrival_tracker.reset()
            self.session.cancel()
        with self._state_lock:
            self._locomotion_snapshot = None
        self._halt(soft=bool(soft))
        self._emit_nav_event("cancelled")
        return {"ok": True, "mode": "idle", "event_seq": self.event_seq()}

    # ---- 语义地标对外 API（供高层 LLM 与 /navmesh UI）----
    def semantic_status(self) -> dict[str, Any]:
        with self._state_lock:
            sm = self._semantic
            worker = self._semantic_vlm
            reason = self._semantic_reason
            last_status = self._semantic_last_status
            saved_path = self._semantic_save_path_str
        if sm is None:
            if last_status is not None:
                return dict(last_status)
            return {
                "enabled": bool(self.cfg.semantic.enabled),
                "active": False,
                "reason": reason,
                "revision": 0,
                "entities": 0,
                "active_landmark": None,
                "saved_path": saved_path,
            }
        st = sm.status()
        st["enabled"] = True
        st["active"] = bool(self.running and not str(sm.session_id).endswith("__closed"))
        st["reason"] = "" if st["active"] else (reason or "stopped")
        st["dark_skipped"] = int(self._semantic_dark_skipped)
        st["saved_path"] = saved_path
        st["vlm"] = worker.status() if worker is not None else None
        with self._nav_lock:
            st["active_landmark"] = dict(self._active_landmark) if self._active_landmark is not None else None
        return st

    def semantic_landmarks(
        self,
        *,
        query: str | None = None,
        category: str | None = None,
        navigable_only: bool = False,
        include_neighbors: bool = True,
        include_overhead: bool = False,
        include_props: bool = True,
        affordance: str | None = None,
    ) -> dict[str, Any]:
        sm = self._semantic
        if sm is None:
            return {
                "available": False,
                "reason": self._semantic_reason,
                "revision": 0,
                "entities": [],
                "frontiers": [],
                "active_landmark": None,
            }
        est = self._est()
        here = tuple(est["xy"]) if est.get("state") == "localized" else None
        has_q = bool(query and str(query).strip())
        aff_q = None if affordance is None or not str(affordance).strip() else str(affordance).strip().lower()
        if has_q:
            ents = sm.query_landmark(
                str(query),
                ref_xy_world=here,
                navigable_only=navigable_only,
                include_neighbors=include_neighbors,
                include_overhead=include_overhead,
            )
            if category:
                ents = [e for e in ents if e.get("category") == category]
            if not include_props:
                ents = [e for e in ents if e.get("tier") != "prop"]
            if aff_q is not None:
                ents = [e for e in ents if aff_q in (e.get("affordances") or ())]
        else:
            list_kw: dict[str, Any] = {
                "navigable_only": navigable_only,
                "category": category or None,
                "include_neighbors": include_neighbors,
                "include_overhead": include_overhead,
            }
            try:
                lp = inspect.signature(sm.list_landmarks).parameters
                has_vk = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in lp.values())
                if not include_props and ("include_props" in lp or has_vk):
                    list_kw["include_props"] = False
                if aff_q is not None and ("affordance" in lp or has_vk):
                    list_kw["affordance"] = aff_q
            except (TypeError, ValueError):
                pass
            ents = sm.list_landmarks(**list_kw)
            if not include_props:
                ents = [e for e in ents if e.get("tier") != "prop"]
            if aff_q is not None:
                ents = [e for e in ents if aff_q in (e.get("affordances") or ())]
        if here is not None:
            for e in ents:
                e["dist_m"] = round(math.hypot(e["center_map_world"][0] - here[0],
                                               e["center_map_world"][1] - here[1]), 2)
        f_list: list[dict[str, Any]] = []
        if here is not None:
            with self._nav_lock:
                ng = self.session.ng
            if ng is not None:
                try:
                    all_ents = sm.list_landmarks() if has_q else ents
                    for fr in frontiers(ng, here, limit=6):
                        fx_f, fy_f = float(fr.goal_xy_m[0]), float(fr.goal_xy_m[1])
                        near_lbl = None
                        near_d = 4.0
                        for e in all_ents:
                            d = math.hypot(e["center_map_world"][0] - fx_f, e["center_map_world"][1] - fy_f)
                            if d < near_d:
                                near_d = d
                                near_lbl = f"{e['label']} ({d:.1f}m)"
                        f_list.append({
                            "goal_xy_m": [round(fx_f, 2), round(fy_f, 2)],
                            "dist_m": round(float(fr.path_dist_m), 2),
                            "size_m": round(float(fr.size_m), 2),
                            "near": near_lbl,
                        })
                except Exception:  # noqa: BLE001
                    pass
        with self._nav_lock:
            act = dict(self._active_landmark) if self._active_landmark is not None else None
        return {
            "available": True,
            "revision": sm.revision,
            "entities": ents,
            "frontiers": f_list,
            "active_landmark": act,
        }

    def goto_landmark(
        self,
        entity_id: str | None = None,
        query: str | None = None,
        *,
        _from_find: bool = False,
    ) -> dict[str, Any]:
        """导航到语义地标的观赏站位点（``best_kf_id`` 的 ``FREE`` 位置），回环自动刷新终点，到达后转向地标。

        ``entity_id`` 同时兼容第一人称 3D SoM 编号（如 ``#1`` / ``M1``）。
        """
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        sm = self._semantic
        if sm is None:
            return {"ok": False, "reason": f"semantic_inactive:{self._semantic_reason}"}
        target_eid = str(entity_id).strip() if entity_id else ""
        if target_eid and (target_eid.startswith("#") or (len(target_eid) >= 2 and target_eid[0] in ("M", "m") and target_eid[1:].isdigit())):
            resolved_mark = self.resolve_som_mark(target_eid)
            if resolved_mark is None:
                return {"ok": False, "reason": "som_mark_not_found", "mark": target_eid}
            target_eid = str(resolved_mark["entity_id"])
        if not target_eid:
            q = str(query or "").strip()
            if not q:
                return {"ok": False, "reason": "entity_id_or_query_required"}
            est = self._est()
            here = tuple(est["xy"]) if est.get("state") == "localized" else None
            hits = sm.query_landmark(q, ref_xy_world=here)
            if not hits:
                return {"ok": False, "reason": "landmark_not_found", "query": q}
            target_eid = str(hits[0]["entity_id"])
        vp = sm.viewing_pose_world(target_eid)
        if vp is None:
            return {"ok": False, "reason": "landmark_not_found", "entity_id": target_eid}
        est = self._est()
        here = (float(est["xy"][0]), float(est["xy"][1])) if est.get("state") == "localized" and est.get("xy") is not None else None
        with self._nav_lock:
            ng_snap = self.session.ng
        chosen_vp, (gx, gy), snap_d = self._pick_landmark_goal(sm, vp, ng_snap, here)
        with self._nav_lock:
            if not len(self.mapper):
                return {"ok": False, "reason": "no_keyframes_yet"}
            if self._respawn_reloc_pending:
                return {"ok": False, "reason": "respawn_relocalizing"}
            if self._respawn_reloc_failed:
                return {"ok": False, "reason": "respawn_reloc_failed"}
            self._active_landmark = {**chosen_vp, "state": "approaching"}
            if not _from_find:
                self._find_goal = None
            self._follow_goal = None
            self._landmark_fallback_tried = False
            self._blind_exit_used = False
            self._obs_esc_used = False
            self._last_step = {}
            self._avoid_reset_gen += 1
            self._nav_goal_id = next(self._goal_id_seq)
            self._nav_goal_kind = "landmark"
            self._arrival_tracker.reset()
            self.session.goto((gx, gy))
        self._request_map_update()
        eta = self._estimate_goal_eta(gx, gy)
        resp: dict[str, Any] = {
            "ok": True, "mode": "goto_landmark",
            "landmark": dict(chosen_vp), "goal_xy_m": [gx, gy],
            **eta,
        }
        if snap_d > 0.0:
            resp["goal_snapped_m"] = round(snap_d, 3)
        return resp

    # ---- 事件流、复合搜索技能（find_and_goto）、3D SoM 标注与增量/恢复建议 ----
    def event_seq(self) -> int:
        with self._event_cond:
            return int(self._event_seq)

    def _emit_nav_event(self, kind: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        now = self._clock()
        t_s = 0.0 if self._started_at is None else round(max(0.0, now - self._started_at), 2)
        with self._event_cond:
            self._event_seq += 1
            ev: dict[str, Any] = {"seq": int(self._event_seq), "t_s": t_s, "kind": str(kind)}
            if data:
                ev.update(data)
            self._events.append(ev)
            self._event_cond.notify_all()
            return ev

    def wait_events(
        self,
        *,
        since: int = 0,
        wait_s: float = 0.0,
        kinds: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """长轮询导航事件流（``seq > since``），消除高层 LLM 高频轮询并支持异步唤醒。"""
        since_i = max(0, int(since))
        w_s = max(0.0, min(30.0, float(wait_s)))
        kind_set = {str(k).strip().lower() for k in (kinds or ()) if str(k).strip()} or None
        deadline = time.monotonic() + w_s

        def _collect() -> list[dict[str, Any]]:
            out_ev: list[dict[str, Any]] = []
            for ev in self._events:
                if int(ev["seq"]) <= since_i:
                    continue
                if kind_set is not None and str(ev.get("kind") or "").lower() not in kind_set:
                    continue
                out_ev.append(dict(ev))
            return out_ev

        with self._event_cond:
            matched = _collect()
            while not matched and w_s > 0.0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._event_cond.wait(timeout=min(rem, 1.0))
                matched = _collect()
                if any(ev.get("kind") == "session_stopped" for ev in self._events if int(ev["seq"]) > since_i):
                    break
            cur_seq = int(self._event_seq)
        return {
            "ok": True,
            "seq": cur_seq,
            "events": matched,
            "timed_out": bool(w_s > 0.0 and not matched),
        }

    def _estimate_goal_eta(self, gx: float, gy: float) -> dict[str, Any]:
        est = self._est()
        dist_m: float | None = None
        eta_s: float | None = None
        if est.get("state") == "localized" and est.get("xy") is not None:
            d = math.hypot(float(gx) - float(est["xy"][0]), float(gy) - float(est["xy"][1]))
            if math.isfinite(d):
                dist_m = round(d, 2)
                eta_s = round(max(0.8, d / 1.1 + 0.8), 1)
        return {"est_dist_m": dist_m, "est_eta_s": eta_s, "event_seq": self.event_seq()}

    @staticmethod
    def _match_find_goal(
        sm: IncrementalSemanticMap,
        *,
        query: str | None = None,
        affordance: str | None = None,
        category: str | None = None,
        here: tuple[float, float] | None = None,
    ) -> dict[str, Any] | None:
        q = str(query or "").strip()
        aff = str(affordance or "").strip().lower() or None
        cat = str(category or "").strip().lower() or None
        hits: list[dict[str, Any]] = []
        if q:
            raw = list(sm.query_landmark(q, ref_xy_world=here, navigable_only=True, include_neighbors=False) or ())
            for h in raw:
                if cat and str(h.get("category") or "").lower() != cat:
                    continue
                if aff and aff not in [str(a).lower() for a in (h.get("affordances") or ())]:
                    continue
                hits.append(h)
        elif aff or cat:
            hits = list(sm.list_landmarks(
                category=cat, affordance=aff, navigable_only=True,
                include_neighbors=False, include_overhead=False,
            ) or ())
            if here is not None:
                hits.sort(key=lambda e: (
                    0 if e.get("tier") != "prop" else 1,
                    math.hypot(float(e["center_map_world"][0]) - here[0], float(e["center_map_world"][1]) - here[1])
                    if e.get("center_map_world") else 999.0,
                ))
        return hits[0] if hits else None

    def find_and_goto(
        self,
        *,
        query: str | None = None,
        affordance: str | None = None,
        category: str | None = None,
        auto_explore: bool = True,
    ) -> dict[str, Any]:
        """复合技能「找并去」：先查语义图直达，未找到则自动探索并在 VLM 认出后毫秒级无缝转导航。"""
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        q = str(query or "").strip() or None
        aff = str(affordance or "").strip().lower() or None
        cat = str(category or "").strip().lower() or None
        if not (q or aff or cat):
            return {"ok": False, "reason": "query_affordance_or_category_required"}
        sm = self._semantic
        if sm is None:
            return {"ok": False, "reason": f"semantic_inactive:{self._semantic_reason}"}
        est = self._est()
        here = (float(est["xy"][0]), float(est["xy"][1])) if est.get("state") == "localized" and est.get("xy") is not None else None
        hit = self._match_find_goal(sm, query=q, affordance=aff, category=cat, here=here)
        if hit is not None:
            fg = {
                "query": q, "affordance": aff, "category": cat,
                "state": "found_approaching",
                "started_at": self._clock(),
                "matched_entity": {"entity_id": hit.get("entity_id"), "label": hit.get("label")},
            }
            with self._nav_lock:
                self._find_goal = fg
            res = self.goto_landmark(entity_id=str(hit["entity_id"]), _from_find=True)
            if not res.get("ok"):
                with self._nav_lock:
                    self._find_goal = None
                return res
            return {**res, "mode": "find_and_goto", "phase": "approaching", "found_immediately": True}
        if not auto_explore:
            return {"ok": False, "reason": "landmark_not_found", "query": q, "affordance": aff, "category": cat}
        exp_res = self.explore()
        if not exp_res.get("ok"):
            return exp_res
        with self._nav_lock:
            self._find_goal = {
                "query": q, "affordance": aff, "category": cat,
                "state": "searching",
                "started_at": self._clock(),
                "matched_entity": None,
            }
        ev = self._emit_nav_event("find_started", {"query": q, "affordance": aff, "category": cat})
        return {
            "ok": True,
            "mode": "find_and_goto",
            "phase": "searching",
            "found_immediately": False,
            "query": q,
            "affordance": aff,
            "category": cat,
            "event_seq": int(ev["seq"]),
        }

    # ---- 社交跟随（10 Hz 本地闭环：保持社交距离、停驻面向、拐角追寻与原方向扫视找回）----
    @staticmethod
    def _select_follow_candidate(
        visible: Sequence[dict[str, Any]],
        *,
        target: str | None = None,
        locked_id: str | None = None,
        last_xy: tuple[float, float] | None = None,
    ) -> dict[str, Any] | None:
        cands = [p for p in visible if isinstance(p, dict)]
        if not cands:
            return None
        if locked_id:
            for p in cands:
                if str(p.get("id") or "") == locked_id:
                    return p
        t_raw = str(target or "").strip()
        t_low = t_raw.lower()
        if t_low and t_low not in ("nearest", "auto", "any"):
            if len(t_low) >= 2 and t_low[0] == "p" and t_low[1:].isdigit():
                idx = int(t_low[1:]) - 1
                if 0 <= idx < len(cands):
                    return cands[idx]
            for p in cands:
                if str(p.get("id") or "").lower() == t_low or str(p.get("tag") or "").lower() == t_low:
                    return p
            for p in cands:
                if t_low in str(p.get("tag") or "").lower() or t_low in str(p.get("id") or "").lower():
                    return p
            # 已锁定过且 ReID 换号时，仅允许在旧位置 2.5 m 内按空间连续性重锁，避免跳锁到完全无关的人
            if last_xy is not None:
                near_c = [
                    p for p in cands
                    if isinstance(p.get("xy_m"), (list, tuple)) and len(p["xy_m"]) >= 2
                    and math.hypot(float(p["xy_m"][0]) - last_xy[0], float(p["xy_m"][1]) - last_xy[1]) <= 2.5
                ]
                if near_c:
                    return min(near_c, key=lambda p: math.hypot(float(p["xy_m"][0]) - last_xy[0], float(p["xy_m"][1]) - last_xy[1]))
            return None
        if last_xy is not None:
            near_c = [
                p for p in cands
                if isinstance(p.get("xy_m"), (list, tuple)) and len(p["xy_m"]) >= 2
                and math.hypot(float(p["xy_m"][0]) - last_xy[0], float(p["xy_m"][1]) - last_xy[1]) <= 2.5
            ]
            if near_c:
                return min(near_c, key=lambda p: math.hypot(float(p["xy_m"][0]) - last_xy[0], float(p["xy_m"][1]) - last_xy[1]))
        return min(
            cands,
            key=lambda p: (
                float(p["dist_m"]) if isinstance(p.get("dist_m"), (int, float)) else 999.0,
                abs(float(p.get("bearing_deg") or 0.0)),
            ),
        )

    @staticmethod
    def _standoff_goal_for_player(
        here: tuple[float, float],
        player_xy: tuple[float, float],
        stop_dist_m: float,
        ng: Any,
    ) -> tuple[float, float]:
        dx, dy = here[0] - player_xy[0], here[1] - player_xy[1]
        d = math.hypot(dx, dy)
        if d <= 1e-4:
            return here
        ux, uy = dx / d, dy / d
        gx = player_xy[0] + ux * stop_dist_m
        gy = player_xy[1] + uy * stop_dist_m
        if ng is not None and hasattr(ng, "classify") and hasattr(ng, "snap_to_center"):
            if ng.classify((gx, gy)) != "free":
                sn = ng.snap_to_center((gx, gy), 1.0)
                if sn is not None and hasattr(ng, "to_world"):
                    wx, wy = ng.to_world(sn[0])
                    return float(wx), float(wy)
        return float(gx), float(gy)

    def follow_player(
        self,
        *,
        target: str | None = None,
        stop_dist_m: float = 1.6,
        resume_dist_m: float | None = None,
        max_lost_s: float = 12.0,
        approach_once: bool = False,
    ) -> dict[str, Any]:
        """启动 10 Hz 社交跟随（或 ``approach_once=True`` 单次走近玩家）。

        保持 ``stop_dist_m`` 社交距离，停驻时自动面向对方；玩家远离超过 ``resume_dist_m`` 时再跟上，
        拐弯出视野时先走到最后 3D 位置并沿其离屏方向扫视找回，超时发射 ``player_lost`` 事件。
        """
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        prov = self._players_provider
        if not callable(prov):
            return {"ok": False, "reason": "players_provider_unavailable"}
        sd = max(0.9, min(4.0, float(stop_dist_m)))
        rd_raw = (sd + 0.6) if resume_dist_m is None else float(resume_dist_m)
        rd = max(sd + 0.35, min(6.0, rd_raw))
        ml = max(4.0, min(45.0, float(max_lost_s)))
        t_clean = None if target is None or not str(target).strip() else str(target).strip()

        try:
            pinfo = prov() or {}
        except Exception:  # noqa: BLE001
            pinfo = {}
        visible = list(pinfo.get("visible") or ())
        pick = self._select_follow_candidate(visible, target=t_clean)
        now = self._clock()
        init_xy: list[float] | None = None
        init_dist: float | None = None
        init_bearing: float | None = None
        locked_id: str | None = None
        locked_tag: str | None = None
        if pick is not None:
            locked_id = str(pick.get("id") or "") or None
            locked_tag = str(pick.get("tag") or locked_id or "player")
            if isinstance(pick.get("xy_m"), (list, tuple)) and len(pick["xy_m"]) >= 2:
                init_xy = [float(pick["xy_m"][0]), float(pick["xy_m"][1])]
            if isinstance(pick.get("dist_m"), (int, float)):
                init_dist = float(pick["dist_m"])
            if isinstance(pick.get("bearing_deg"), (int, float)):
                init_bearing = float(pick["bearing_deg"])
        elif not visible:
            # 视野里暂时没人，但若房内有玩家则允许直接进入短时扫视找人；确认空房则直接拒收。
            if pinfo.get("vrchat_log_active") and int(pinfo.get("in_world_count") or 0) == 0:
                return {"ok": False, "reason": "no_other_players_in_world"}
        init_state = "chasing" if pick is not None else "scanning"
        if pick is not None and init_dist is not None and init_dist <= sd + 0.15:
            init_state = "holding"

        with self._nav_lock:
            if self._respawn_reloc_pending:
                return {"ok": False, "reason": "respawn_relocalizing"}
            if self._respawn_reloc_failed:
                return {"ok": False, "reason": "respawn_reloc_failed"}
            self._active_landmark = None
            self._route_look_at = None
            self._find_goal = None
            self._landmark_fallback_tried = False
            self._blind_exit_used = False
            self._obs_esc_used = False
            self._avoid_reset_gen += 1
            self._nav_goal_id = 0
            self._nav_goal_kind = "follow"
            self._arrival_tracker.reset()
            with self._state_lock:
                self._locomotion_snapshot = None
            self.session.cancel()
            fg: dict[str, Any] = {
                "target": t_clean,
                "locked_id": locked_id,
                "tag": locked_tag or t_clean or "nearest",
                "state": init_state,
                "approach_once": bool(approach_once),
                "stop_dist_m": round(sd, 2),
                "resume_dist_m": round(rd, 2),
                "max_lost_s": round(ml, 1),
                "started_at": now,
                "last_seen_at": now,
                "last_xy_m": init_xy,
                "last_dist_m": None if init_dist is None else round(init_dist, 2),
                "last_bearing_deg": init_bearing,
                "last_goal_xy": None,
                "last_goal_at": -math.inf,
                "scan_dir": 1.0 if (init_bearing is None or init_bearing >= 0.0) else -1.0,
                "scan_accum_deg": 0.0,
                "reached_emitted": False,
            }
            self._follow_goal = fg
            if init_state == "chasing" and init_xy is not None:
                est = self._est()
                if est.get("state") == "localized" and est.get("xy") is not None:
                    here = (float(est["xy"][0]), float(est["xy"][1]))
                    sxy = self._standoff_goal_for_player(here, (init_xy[0], init_xy[1]), sd, self.session.ng)
                    self.session.goto(sxy)
                    fg["last_goal_xy"] = [round(sxy[0], 3), round(sxy[1], 3)]
                    fg["last_goal_at"] = now
                    self._request_map_update()
        ev = self._emit_nav_event("follow_started", {
            "target": fg["tag"],
            "state": init_state,
            "approach_once": bool(approach_once),
            "dist_m": fg["last_dist_m"],
        })
        eta_s = None if init_dist is None else round(max(0.8, max(0.0, init_dist - sd) / 1.1 + 0.8), 1)
        return {
            "ok": True,
            "mode": "approach_player" if approach_once else "follow_player",
            "state": init_state,
            "target": fg["tag"],
            "locked_id": locked_id,
            "stop_dist_m": round(sd, 2),
            "resume_dist_m": round(rd, 2),
            "est_dist_m": None if init_dist is None else round(max(0.0, init_dist - sd), 2),
            "est_eta_s": eta_s,
            "event_seq": int(ev["seq"]),
        }

    def _tick_follow_player(self, tick: float) -> bool:
        """社交跟随 10 Hz 步进：返回 ``True`` 表示本拍控制已完全处理；返回 ``False`` 表示交由下方 A* + 避障推进。"""
        with self._nav_lock:
            fg = self._follow_goal
        if not isinstance(fg, dict):
            return False
        st = str(fg.get("state") or "")
        if st in ("arrived", "lost", "cancelled"):
            return False

        c = self._cfg_eff
        block = self._drive_block_reason()
        with self._state_lock:
            stereo_at, clr = self._stereo_at, self._clearance
        if block is None and self._dashboard_visible:
            block = "dashboard_visible"
        if block is None and (stereo_at is None or max(0.0, tick - stereo_at) > c.stereo_stale_s):
            block = "stereo_stale"
        if block is not None:
            self._drive_block = block
            self._reset_avoid()
            self._halt()
            return True
        self._drive_block = None

        est = self._est()
        loc_ok = est.get("state") == "localized" and est.get("xy") is not None and est.get("theta") is not None
        here = (float(est["xy"][0]), float(est["xy"][1])) if loc_ok else None
        theta = float(est["theta"]) if loc_ok else None

        prov = self._players_provider
        visible: list[dict[str, Any]] = []
        if callable(prov):
            try:
                pinfo = prov() or {}
                visible = list(pinfo.get("visible") or ())
            except Exception:  # noqa: BLE001
                visible = []

        last_xy_raw = fg.get("last_xy_m")
        last_xy = (float(last_xy_raw[0]), float(last_xy_raw[1])) if (isinstance(last_xy_raw, list) and len(last_xy_raw) >= 2) else None
        pick = self._select_follow_candidate(
            visible, target=fg.get("target"), locked_id=fg.get("locked_id"), last_xy=last_xy,
        )
        sd = float(fg["stop_dist_m"])
        rd = float(fg["resume_dist_m"])
        ml = float(fg["max_lost_s"])
        once = bool(fg.get("approach_once"))

        if pick is not None:
            was_missing = st in ("seeking_last_known", "scanning")
            fg["locked_id"] = str(pick.get("id") or "") or fg.get("locked_id")
            if pick.get("tag"):
                fg["tag"] = str(pick["tag"])
            fg["last_seen_at"] = tick
            fg["scan_accum_deg"] = 0.0
            b_deg = float(pick["bearing_deg"]) if isinstance(pick.get("bearing_deg"), (int, float)) else None
            if b_deg is not None and math.isfinite(b_deg):
                fg["last_bearing_deg"] = b_deg
                fg["scan_dir"] = 1.0 if b_deg >= 0.0 else -1.0

            pxy_raw = pick.get("xy_m")
            dist_raw = pick.get("dist_m")
            pxy: tuple[float, float] | None = None
            dist_m: float | None = float(dist_raw) if isinstance(dist_raw, (int, float)) and math.isfinite(float(dist_raw)) else None
            if isinstance(pxy_raw, (list, tuple)) and len(pxy_raw) >= 2:
                nx, ny = float(pxy_raw[0]), float(pxy_raw[1])
                if math.isfinite(nx) and math.isfinite(ny):
                    if last_xy is not None and math.hypot(nx - last_xy[0], ny - last_xy[1]) <= 2.5:
                        alpha = 0.45
                        pxy = (alpha * nx + (1.0 - alpha) * last_xy[0], alpha * ny + (1.0 - alpha) * last_xy[1])
                    else:
                        pxy = (nx, ny)
                    fg["last_xy_m"] = [round(pxy[0], 3), round(pxy[1], 3)]
                    if here is not None:
                        dist_m = math.hypot(pxy[0] - here[0], pxy[1] - here[1])
            if dist_m is not None:
                fg["last_dist_m"] = round(dist_m, 2)

            if was_missing:
                self._emit_nav_event("player_reacquired", {"target": fg["tag"], "dist_m": fg["last_dist_m"]})

            # 判断是否已在社交舒适距离内
            in_comfort = (dist_m is not None and dist_m <= (sd + 0.15 if st != "holding" else rd))
            if in_comfort:
                if st != "holding":
                    fg["state"] = "holding"
                    with self._nav_lock:
                        if self.session.mode != "idle":
                            self.session.cancel()
                if not fg.get("reached_emitted"):
                    fg["reached_emitted"] = True
                    if not once:
                        self._emit_nav_event("player_reached", {
                            "target": fg["tag"], "dist_m": fg["last_dist_m"],
                        })
                # 停驻时自动平稳转向面向玩家
                err_deg: float | None = None
                if here is not None and theta is not None and pxy is not None:
                    tgt_yaw = math.atan2(pxy[1] - here[1], pxy[0] - here[0])
                    err_deg = math.degrees(_wrap(tgt_yaw - theta))
                elif b_deg is not None:
                    err_deg = b_deg
                if err_deg is not None and abs(err_deg) > 12.0:
                    step_deg = max(-45.0 / c.control_hz, min(45.0 / c.control_hz, err_deg))
                    self._moving = True
                    self._send_turn(step_deg)
                    with self._nav_lock:
                        self._last_step = {
                            "state": "follow_facing",
                            "reason": str(fg["tag"]),
                            "forward": 0.0,
                            "turn_rate": round(math.radians(step_deg * c.control_hz), 3),
                            "dist_m": fg["last_dist_m"],
                        }
                    return True
                self._halt(soft=True)
                if once:
                    fg["state"] = "arrived"
                    with self._nav_lock:
                        self._last_step = {
                            "state": "arrived",
                            "reason": f"player_approached:{fg['tag']}",
                            "forward": 0.0,
                            "turn_rate": 0.0,
                            "dist_m": fg["last_dist_m"],
                        }
                        self._follow_goal = None
                    self._emit_nav_event("arrived", {
                        "reason": "player_approached",
                        "target": fg["tag"],
                        "dist_m": fg["last_dist_m"],
                    })
                    return True
                with self._nav_lock:
                    self._last_step = {
                        "state": "follow_holding",
                        "reason": str(fg["tag"]),
                        "forward": 0.0,
                        "turn_rate": 0.0,
                        "dist_m": fg["last_dist_m"],
                    }
                return True

            # 需要追近（dist > stop_dist 或从 holding 越过 resume_dist）
            if st == "holding":
                self._emit_nav_event("player_resumed", {"target": fg["tag"], "dist_m": fg["last_dist_m"]})
            fg["state"] = "chasing"
            if pxy is not None and here is not None:
                with self._nav_lock:
                    sxy = self._standoff_goal_for_player(here, pxy, sd, self.session.ng)
                    lg = fg.get("last_goal_xy")
                    goal_age = tick - float(fg.get("last_goal_at") or -math.inf)
                    moved_far = (lg is None) or (
                        math.hypot(sxy[0] - float(lg[0]), sxy[1] - float(lg[1])) >= 0.55
                    )
                    need_replan = (
                        lg is None
                        or (self.session.mode != "goto" and (st != "chasing" or moved_far or goal_age >= 0.8))
                        or (moved_far and goal_age >= 0.8)
                    )
                    if need_replan:
                        self.session.goto(sxy)
                        fg["last_goal_xy"] = [round(sxy[0], 3), round(sxy[1], 3)]
                        fg["last_goal_at"] = tick
                        self._request_map_update()
                    in_goto = (self.session.mode == "goto")
                if in_goto:
                    return False  # 交给下方 A* + local_avoid 执行安全绕障移动
                # 目标暂不可达冷却期：避免 10 Hz 刷重规划，原地转向面向玩家等待重规划窗口
                if theta is not None:
                    err_deg = math.degrees(_wrap(math.atan2(pxy[1] - here[1], pxy[0] - here[0]) - theta))
                    if abs(err_deg) > 12.0:
                        step_deg = max(-45.0 / c.control_hz, min(45.0 / c.control_hz, err_deg))
                        self._moving = True
                        self._send_turn(step_deg)
                        with self._nav_lock:
                            self._last_step = {
                                "state": "follow_facing",
                                "reason": f"{fg['tag']}:replan_wait",
                                "forward": 0.0,
                                "turn_rate": round(math.radians(step_deg * c.control_hz), 3),
                                "dist_m": fg["last_dist_m"],
                            }
                        return True
                self._halt()
                return True
            # 无双目 3D 点兜底：仅按 2D 方位角转向，正对且前方空旷时缓行半步
            if b_deg is not None and abs(b_deg) > 15.0:
                step_deg = max(-45.0 / c.control_hz, min(45.0 / c.control_hz, b_deg))
                self._moving = True
                self._send_turn(step_deg)
                with self._nav_lock:
                    self._last_step = {
                        "state": "follow_facing",
                        "reason": f"{fg['tag']}:bbox_angle",
                        "forward": 0.0,
                        "turn_rate": round(math.radians(step_deg * c.control_hz), 3),
                    }
                return True
            dc = float(clr[0])
            if dc >= sd + 0.5 and dc < 9.0:
                self._moving = True
                self._send_move(0.35, c.move_hold_ms)
                with self._nav_lock:
                    self._last_step = {
                        "state": "follow_creep",
                        "reason": f"{fg['tag']}:bbox_angle",
                        "forward": 0.35,
                        "turn_rate": 0.0,
                    }
                return True
            self._halt()
            return True

        # ---- 视野里暂时看不到目标：先追到最后已知 3D 点，再沿离屏方向扫视找回 ----
        lost_for = max(0.0, tick - float(fg.get("last_seen_at") or tick))
        if lost_for >= ml:
            fg["state"] = "lost"
            with self._nav_lock:
                self.session.cancel()
                self._last_step = {
                    "state": "player_lost",
                    "reason": "lost_timeout",
                    "forward": 0.0,
                    "turn_rate": 0.0,
                }
                self._follow_goal = None
            self._halt()
            self._emit_nav_event("player_lost", {
                "target": fg["tag"], "reason": "lost_timeout", "lost_s": round(lost_for, 1),
            })
            return True

        if st != "scanning" and last_xy is not None and here is not None:
            d_last = math.hypot(last_xy[0] - here[0], last_xy[1] - here[1])
            if d_last > 1.0:
                if st != "seeking_last_known":
                    fg["state"] = "seeking_last_known"
                    with self._nav_lock:
                        sxy = self._standoff_goal_for_player(here, last_xy, 0.7, self.session.ng)
                        self.session.goto(sxy)
                        fg["last_goal_xy"] = [round(sxy[0], 3), round(sxy[1], 3)]
                        fg["last_goal_at"] = tick
                        self._request_map_update()
                    return False  # 用 A* 走到玩家拐弯消失处
                with self._nav_lock:
                    still_seeking = (self.session.mode == "goto")
                if still_seeking:
                    return False
                # 已到吸边拐角或 A* 判定不可达：直接切入扫视找回，避免反复派发同一拐点死循环

        # 已到最后位置或无已知坐标：原地沿玩家离屏方向扫视找回（最多 360°）
        fg["state"] = "scanning"
        with self._nav_lock:
            if self.session.mode != "idle":
                self.session.cancel()
        accum = float(fg.get("scan_accum_deg") or 0.0)
        if accum >= 360.0:
            fg["state"] = "lost"
            with self._nav_lock:
                self._last_step = {
                    "state": "player_lost",
                    "reason": "scan_exhausted",
                    "forward": 0.0,
                    "turn_rate": 0.0,
                }
                self._follow_goal = None
            self._halt()
            self._emit_nav_event("player_lost", {
                "target": fg["tag"], "reason": "scan_exhausted", "lost_s": round(lost_for, 1),
            })
            return True
        step_deg = float(fg.get("scan_dir") or 1.0) * (40.0 / c.control_hz)
        fg["scan_accum_deg"] = accum + abs(step_deg)
        self._moving = True
        self._send_turn(step_deg)
        with self._nav_lock:
            self._last_step = {
                "state": "follow_scanning",
                "reason": str(fg["tag"]),
                "forward": 0.0,
                "turn_rate": round(math.radians(step_deg * c.control_hz), 3),
                "lost_s": round(lost_for, 1),
            }
        return True

    def _check_find_goal_match(self, sm: IncrementalSemanticMap, *, gen: int | None = None) -> None:
        with self._nav_lock:
            fg = dict(self._find_goal) if isinstance(self._find_goal, dict) else None
        if fg is None or fg.get("state") != "searching":
            return
        if gen is not None and gen != self._gen:
            return
        est = self._est()
        here = (float(est["xy"][0]), float(est["xy"][1])) if est.get("state") == "localized" and est.get("xy") is not None else None
        hit = self._match_find_goal(
            sm,
            query=fg.get("query"),
            affordance=fg.get("affordance"),
            category=fg.get("category"),
            here=here,
        )
        if hit is None:
            return
        with self._nav_lock:
            if self._find_goal is None or self._find_goal.get("state") != "searching":
                return
            self._find_goal["state"] = "found_approaching"
            self._find_goal["matched_entity"] = {"entity_id": hit.get("entity_id"), "label": hit.get("label")}
        res = self.goto_landmark(entity_id=str(hit["entity_id"]), _from_find=True)
        if res.get("ok"):
            self._emit_nav_event("target_found", {
                "landmark": {"entity_id": hit.get("entity_id"), "label": hit.get("label")},
                "goal_xy_m": res.get("goal_xy_m"),
                "est_dist_m": res.get("est_dist_m"),
            })

    def resolve_som_mark(self, mark: str) -> dict[str, Any] | None:
        raw = str(mark or "").strip().upper()
        if raw.startswith("M") and raw[1:].isdigit():
            raw = f"#{raw[1:]}"
        elif raw.isdigit():
            raw = f"#{raw}"
        with self._nav_lock:
            entry = self._som_marks.get(raw)
            return dict(entry) if isinstance(entry, dict) else None

    def annotate_first_person_som(
        self,
        bgr_img: np.ndarray,
        *,
        players: Sequence[dict[str, Any]] = (),
        max_width: int = 640,
        jpeg_quality: int = 82,
    ) -> dict[str, Any]:
        """将视野内 3D 主地标、可见玩家与三向走廊余隙以 Set-of-Mark（``#1..#k``）叠加到第一人称画面。"""
        if bgr_img is None or bgr_img.ndim != 3 or bgr_img.shape[0] < 32 or bgr_img.shape[1] < 32:
            return {"ok": False, "available": False, "reason": "invalid_image"}
        h0, w0 = int(bgr_img.shape[0]), int(bgr_img.shape[1])
        mw = max(240, min(1280, int(max_width)))
        if w0 > mw:
            scale = mw / float(w0)
            img = cv2.resize(bgr_img, (mw, max(32, int(round(h0 * scale)))), interpolation=cv2.INTER_AREA)
        else:
            img = bgr_img.copy()
        H, W = int(img.shape[0]), int(img.shape[1])

        with self._state_lock:
            snap = self._stereo_pts_snap
            clr = self._clearance
            pose_snap = None if self._pose is None else self._pose.copy()
        if snap is not None and len(snap) >= 3 and snap[2][3] > 0 and snap[2][4] > 0 and snap[2][0] > 1.0:
            fx0, cx0, cy0, ws0, hs0 = snap[2]
            fx = float(fx0) * (W / float(ws0))
            fy = float(fx0) * (H / float(hs0))
            cx = float(cx0) * (W / float(ws0))
            cy = float(cy0) * (H / float(hs0))
        else:
            fx = (W * 0.5) / math.tan(math.radians(102.45 * 0.5))
            fy = fx
            cx, cy = W * 0.5, H * 0.5

        est = self._est()
        loc_ok = est.get("state") == "localized" and est.get("xy") is not None and est.get("theta") is not None
        here = (float(est["xy"][0]), float(est["xy"][1])) if loc_ok else None
        theta = float(est["theta"]) if loc_ok else None
        # center_map_world[2] 已处于眼高为 0 的世界米系（地面约 -1.0..-1.2 m），不再重复减去 cam_h；
        # 仅在启用了竖直追踪位移时扣减当前相机相对会话起点的 Z 偏移。
        cam_z_w = 0.0
        if pose_snap is not None and pose_snap.shape == (4, 4) and math.isfinite(float(pose_snap[2, 3])):
            cam_z_w = float(pose_snap[2, 3]) * float(self.cfg.world_scale)

        with self._nav_lock:
            ng_snap = self.session.ng

        def _los_clear(origin_xy: tuple[float, float], target_xy: tuple[float, float], dist_m: float) -> bool:
            if ng_snap is None or not hasattr(ng_snap, "grid") or not hasattr(ng_snap, "to_cell") or not hasattr(ng_snap, "inside"):
                return True
            end_d = dist_m - 0.55
            if end_d <= 0.40:
                return True
            g_arr = ng_snap.grid
            ux = (target_xy[0] - origin_xy[0]) / max(dist_m, 1e-6)
            uy = (target_xy[1] - origin_xy[1]) / max(dist_m, 1e-6)
            occ_run = 0
            d = 0.35
            while d <= end_d:
                rc = ng_snap.to_cell((origin_xy[0] + ux * d, origin_xy[1] + uy * d))
                if ng_snap.inside(rc) and int(g_arr[rc[0], rc[1]]) == OCC:
                    occ_run += 1
                    if occ_run >= 2:
                        return False
                else:
                    occ_run = 0
                d += 0.15
            return True

        marks: list[dict[str, Any]] = []
        marks_cache: dict[str, dict[str, Any]] = {}
        sm = self._semantic
        if sm is not None and here is not None and theta is not None:
            try:
                ents = list(sm.list_landmarks(include_props=False, include_neighbors=False, include_overhead=False) or ())
            except Exception:  # noqa: BLE001
                ents = []
            ct, st_v = math.cos(theta), math.sin(theta)
            proj_cands: list[tuple[float, int, int, float, dict[str, Any]]] = []
            for e in ents:
                cw = e.get("center_map_world")
                if not cw or len(cw) < 2:
                    continue
                ex, ey = float(cw[0]), float(cw[1])
                ez = float(cw[2]) if len(cw) >= 3 else -0.3
                dx_w, dy_w = ex - here[0], ey - here[1]
                xc = ct * dx_w + st_v * dy_w
                yc = -st_v * dx_w + ct * dy_w
                zc = ez - cam_z_w
                if xc < 0.45 or xc > 7.5:
                    continue
                dist_m = math.hypot(dx_w, dy_w)
                if not _los_clear(here, (ex, ey), dist_m):
                    continue
                u = int(round(fx * (-yc / xc) + cx))
                v = int(round(fy * (-zc / xc) + cy))
                if 16 <= u <= (W - 16) and 18 <= v <= (H - 34):
                    has_aff = 1 if (e.get("affordances") or ()) else 0
                    score = dist_m - 1.2 * has_aff
                    proj_cands.append((score, u, v, dist_m, e))
            proj_cands.sort(key=lambda it: (it[0], str(it[4].get("entity_id") or "")))
            placed_anchors: list[tuple[int, int]] = []
            placed_pills: list[tuple[int, int, int, int]] = []

            def _pill_hits(rect: tuple[int, int, int, int]) -> bool:
                rx1, ry1, rx2, ry2 = rect
                for px1, py1, px2, py2 in placed_pills:
                    if rx1 < px2 + 3 and rx2 + 3 > px1 and ry1 < py2 + 3 and ry2 + 3 > py1:
                        return True
                return False

            for _sc, u, v, dist_m, e in proj_cands:
                if len(marks) >= 10:
                    break
                if any(abs(u - pu) < 14 and abs(v - pv) < 14 for pu, pv in placed_anchors):
                    continue
                mid = f"#{len(marks) + 1}"
                affs = [str(a) for a in (e.get("affordances") or ())][:2]
                lbl = " ".join(str(e.get("label") or "?").split())[:18]
                aff_s = f"({','.join(affs)})" if affs else ""
                tag_txt = f"{mid} {lbl} {dist_m:.1f}m{aff_s}"
                (tw, th_t), _ = cv2.getTextSize(tag_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
                pw, ph = tw + 6, th_t + 6
                bx1 = max(2, min(W - pw - 2, u - pw // 2))
                cand_ys = (v - ph - 8, v + 8, v - 2 * ph - 14, v + ph + 14)
                chosen_rect: tuple[int, int, int, int] | None = None
                for cy1 in cand_ys:
                    if cy1 < 2 or (cy1 + ph) > (H - 30):
                        continue
                    rect = (bx1, cy1, bx1 + pw, cy1 + ph)
                    if not _pill_hits(rect):
                        chosen_rect = rect
                        break
                if chosen_rect is None:
                    continue
                placed_anchors.append((u, v))
                placed_pills.append(chosen_rect)
                bx1, by1, bx2, by2 = chosen_rect
                rec_m = {
                    "mark": mid,
                    "entity_id": str(e.get("entity_id") or ""),
                    "label": lbl,
                    "dist_m": round(dist_m, 1),
                    "affordances": affs,
                    "px": [u, v],
                    "pill_box": [bx1, by1, bx2, by2],
                }
                marks.append(rec_m)
                marks_cache[mid] = rec_m
                col = (245, 220, 60) if affs else (70, 200, 255)  # BGR: cyan-ish / amber
                if by2 < v - 10 or by1 > v + 10:
                    anchor_edge_y = by2 if by2 < v else by1
                    cv2.line(img, (u, v), (max(bx1 + 4, min(bx2 - 4, u)), anchor_edge_y), col, 1, cv2.LINE_AA)
                cv2.circle(img, (u, v), 5, (15, 15, 15), -1, cv2.LINE_AA)
                cv2.circle(img, (u, v), 3, col, -1, cv2.LINE_AA)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), (20, 20, 20), -1)
                cv2.rectangle(img, (bx1, by1), (bx2, by2), col, 1)
                cv2.putText(img, tag_txt, (bx1 + 3, by1 + th_t + 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

        with self._nav_lock:
            self._som_marks = marks_cache
            f_choices = dict(self._frontier_choices)
            kf_poses = self._kf_poses_snap
            mode_s = str(self.session.mode)

        # 叠加可见真人框（绿框）
        vis_p_out: list[dict[str, Any]] = []
        for idx_p, p in enumerate(players or (), 1):
            if not isinstance(p, dict):
                continue
            bx = p.get("bbox")
            if isinstance(bx, (list, tuple)) and len(bx) >= 4:
                x1 = max(0, min(W - 1, int(round(float(bx[0]) * W))))
                y1 = max(0, min(H - 1, int(round(float(bx[1]) * H))))
                x2 = max(x1 + 1, min(W - 1, int(round(float(bx[2]) * W))))
                y2 = max(y1 + 1, min(H - 1, int(round(float(bx[3]) * H))))
                cv2.rectangle(img, (x1, y1), (x2, y2), (80, 235, 110), 2)
                d_s = f" {p['dist_m']:.1f}m" if isinstance(p.get("dist_m"), (int, float)) else ""
                ptxt = f"P{idx_p} {str(p.get('tag') or 'player')[:14]}{d_s}"
                (tw, th_t), _ = cv2.getTextSize(ptxt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                ty1 = max(2, y1 - th_t - 6)
                cv2.rectangle(img, (x1, ty1), (min(W - 1, x1 + tw + 6), ty1 + th_t + 5), (20, 45, 25), -1)
                cv2.putText(img, ptxt, (x1 + 3, ty1 + th_t + 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 140), 1, cv2.LINE_AA)
            vis_p_out.append({k: v for k, v in p.items() if k != "bbox"})

        # 底栏 26px 3D 余隙与最近前沿方向 HUD
        bar_h = 26
        cv2.rectangle(img, (0, H - bar_h), (W, H), (18, 20, 24), -1)
        dc, dl, dr = (float(clr[0]), float(clr[1]), float(clr[2]))
        c_txt = f"L:{dl:.1f}m  C:{dc:.1f}m  R:{dr:.1f}m" if dc < 9.0 else "L:?  C:?  R:?"
        c_col = (90, 230, 120) if dc >= 1.4 else ((80, 200, 255) if dc >= 0.85 else (80, 95, 255))
        cv2.putText(img, c_txt, (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, c_col, 1, cv2.LINE_AA)
        right_parts = [f"mode={mode_s}"]
        if here is not None and theta is not None and f_choices:
            best_f = None
            best_d = 999.0
            for fid, fr in f_choices.items():
                gx, gy = self._resolve_kf_anchor(fr, kf_poses)
                dd = math.hypot(gx - here[0], gy - here[1])
                if dd < best_d:
                    best_d = dd
                    d_lbl, b_deg = self._bearing_label(here, theta, (gx, gy))
                    best_f = f"{fid}:{dd:.1f}m {d_lbl or ''}({b_deg}d)"
            if best_f:
                right_parts.append(best_f)
        r_txt = " | ".join(right_parts)
        (rw, _), _ = cv2.getTextSize(r_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(img, r_txt, (max(190, W - rw - 8), H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 220, 230), 1, cv2.LINE_AA)

        ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), max(50, min(95, int(jpeg_quality)))])
        if not ok_enc:
            return {"ok": False, "available": False, "reason": "jpeg_encode_failed"}
        return {
            "ok": True,
            "available": True,
            "image_size": [W, H],
            "jpeg_bytes": buf.tobytes(),
            "marks": marks,
            "players": vis_p_out,
            "clearance_m": [round(dc, 2), round(dl, 2), round(dr, 2)] if dc < 9.0 else None,
        }

    @staticmethod
    def _entity_seq_num(entity_id: Any) -> int:
        s = str(entity_id or "")
        m = re.search(r"(\d+)$", s)
        return int(m.group(1)) if m else 0

    def spatial_delta(self, *, since_entity_seq: int = 0, since_event_seq: int = 0) -> dict[str, Any]:
        """返回自上次游标以来新发现的 3D 地标与导航事件增量，供高层 LLM 快速感知变化。"""
        s_ent = max(0, int(since_entity_seq))
        s_ev = max(0, int(since_event_seq))
        sm = self._semantic
        new_lms: list[dict[str, Any]] = []
        latest_ent = s_ent
        if sm is not None:
            try:
                ents = list(sm.list_landmarks(include_neighbors=False, include_overhead=False) or ())
            except Exception:  # noqa: BLE001
                ents = []
            for e in ents:
                seq_n = self._entity_seq_num(e.get("entity_id"))
                if seq_n > latest_ent:
                    latest_ent = seq_n
                if seq_n > s_ent:
                    new_lms.append({
                        "id": str(e.get("entity_id") or ""),
                        "label": str(e.get("label") or "?"),
                        "tier": str(e.get("tier") or "major"),
                        "affordances": list(e.get("affordances") or ()),
                    })
        new_lms.sort(key=lambda x: self._entity_seq_num(x["id"]))
        ev_res = self.wait_events(since=s_ev, wait_s=0.0)
        return {
            "latest_entity_seq": latest_ent,
            "new_landmarks": new_lms[:12],
            "new_landmarks_total": len(new_lms),
            "event_seq": int(ev_res["seq"]),
            "events": list(ev_res["events"])[-12:],
        }

    def recovery_options(self) -> list[dict[str, Any]]:
        """生成 2–4 条可直接执行的脱困/备选动作建议（卡住/失败时随回执附带，省去 LLM 再查一轮）。"""
        with self._state_lock:
            dc, dl, dr = self._clearance
        with self._nav_lock:
            z_choices = dict(self._zone_choices)
            f_choices = dict(self._frontier_choices)
            kf_poses = self._kf_poses_snap
        est = self._est()
        here = (float(est["xy"][0]), float(est["xy"][1])) if est.get("state") == "localized" and est.get("xy") is not None else None
        opts: list[dict[str, Any]] = []
        # 1) 双目实时最空旷方向短步脱离
        if dc < 9.0:
            best_dir, best_c = max((("front", dc), ("left", dl), ("right", dr)), key=lambda it: it[1])
            if best_c >= 1.1:
                opts.append({
                    "action": "goto",
                    "direction": best_dir,
                    "dist_m": round(min(2.0, max(0.8, best_c - 0.5)), 1),
                    "reason": f"clear_{best_dir}_{best_c:.1f}m",
                })
        # 2) 最近已探安全区 Z# / origin
        if here is not None and z_choices:
            z_list = []
            for zid, z in z_choices.items():
                gx, gy = self._resolve_kf_anchor(z, kf_poses)
                dd = math.hypot(gx - here[0], gy - here[1])
                if dd >= 1.0:
                    z_list.append((dd, zid, z.get("room_zone")))
            if z_list:
                z_list.sort()
                dd, zid, rz = z_list[0]
                opts.append({"action": "goto", "zone": zid, "dist_m": round(dd, 1), "reason": f"nearest_zone:{rz or zid}"})
        # 3) 最近前沿 F#
        if here is not None and f_choices:
            f_list = []
            for fid, fr in f_choices.items():
                gx, gy = self._resolve_kf_anchor(fr, kf_poses)
                f_list.append((math.hypot(gx - here[0], gy - here[1]), fid))
            if f_list:
                f_list.sort()
                opts.append({"action": "goto", "frontier": f_list[0][1], "dist_m": round(f_list[0][0], 1), "reason": "nearest_frontier"})
        if not opts:
            opts.append({"action": "explore", "reason": "resume_frontier_exploration"})
        return opts[:4]

    @staticmethod
    def _bearing_label(here: tuple[float, float], theta: float | None,
                       target: tuple[float, float]) -> tuple[str | None, int | None]:
        """将目标点相对当前位姿朝向转为 8 方位标签（左手顺时针为负、逆时针左转为正）与整数度。"""
        if theta is None or not math.isfinite(float(theta)):
            return None, None
        dx = float(target[0]) - float(here[0])
        dy = float(target[1]) - float(here[1])
        if dx * dx + dy * dy <= 1e-9:
            return "front", 0
        rel = (math.atan2(dy, dx) - float(theta) + math.pi) % (2.0 * math.pi) - math.pi
        deg = int(round(math.degrees(rel)))
        sectors = ("front", "front-left", "left", "back-left", "back", "back-right", "right", "front-right")
        idx = int(math.floor((math.degrees(rel) + 22.5) / 45.0)) % 8
        return sectors[idx], deg

    @staticmethod
    def _pick_frontier_thumb_kf(gx: float, gy: float,
                                kf_poses: dict[int, tuple[float, float, float]],
                                thumb_kfs: frozenset[int],
                                *, authoritative: bool = False) -> int | None:
        """选一张离目标 0.6–8.0 m 且朝向该目标的已存缩略图关键帧（无朝向匹配时回退最近缩略图帧）。"""
        if not kf_poses:
            return None
        if authoritative:
            pool = [(k, p) for k, p in kf_poses.items() if k in thumb_kfs]
        else:
            pool = [(k, p) for k, p in kf_poses.items() if k in thumb_kfs] if thumb_kfs else list(kf_poses.items())
        if not pool:
            return None
        best_k: int | None = None
        best_s = -1.0
        near_k: int | None = None
        near_d = 8.0
        for k, (kx, ky, kyaw) in pool:
            dx, dy = gx - kx, gy - ky
            d = math.hypot(dx, dy)
            if d < near_d:
                near_d = d
                near_k = k
            if 0.6 <= d <= 8.0:
                ca = (dx * math.cos(kyaw) + dy * math.sin(kyaw)) / d
                if ca > 0.35:
                    s = ca / (abs(d - 2.5) + 1.0)
                    if s > best_s:
                        best_s = s
                        best_k = k
        return best_k if best_k is not None else near_k

    def _build_frontier_list(
        self, ng: Any, here: tuple[float, float], theta: float | None, *,
        limit: int = 8,
    ) -> tuple[list[dict[str, Any]], int, int, int]:
        """在已发布快照上构建全局去重、避开冷却黑名单的编号大前沿 ``F1..Fk`` 并更新选择缓存。"""
        with self._nav_lock:
            bl_snap = self._frontier_bl_snap
            kf_poses = self._kf_poses_snap
            thumb_kfs = self._thumb_kfs_snap
        mem = self._mem
        tid_fn = getattr(mem, "thumb_ids", None)
        thumb_auth = callable(tid_fn)
        if thumb_auth:
            thumb_kfs = tid_fn()
        picked, total_raw, blacklisted = major_frontiers(
            ng, here, theta=theta, blacklist=bl_snap, limit=max(1, min(16, int(limit))),
        )
        sm = self._semantic
        ents: list[dict[str, Any]] = []
        if sm is not None:
            try:
                ents = list(sm.list_landmarks(include_neighbors=False, include_overhead=False) or ())
            except Exception:  # noqa: BLE001
                ents = []
        items: list[dict[str, Any]] = []
        choices: dict[str, dict[str, Any]] = {}
        for idx, (fr, lu, _le, cl, _sc) in enumerate(picked, 1):
            fid = f"F{idx}"
            gx, gy = float(fr.goal_xy_m[0]), float(fr.goal_xy_m[1])
            near_lbl: str | None = None
            near_d = 5.0
            near_is_major = False
            for e in ents:
                cw = e.get("center_map_world")
                if not cw or len(cw) < 2:
                    continue
                d = math.hypot(float(cw[0]) - gx, float(cw[1]) - gy)
                if d >= 5.0:
                    continue
                is_maj = e.get("tier") != "prop"
                if (is_maj and not near_is_major) or (is_maj == near_is_major and d < near_d):
                    near_d = d
                    near_is_major = is_maj
                    near_lbl = f"{e.get('label', '?')} ({d:.1f}m)"
            d_lbl, b_deg = self._bearing_label(here, theta, (gx, gy))
            tkf = self._pick_frontier_thumb_kf(gx, gy, kf_poses, thumb_kfs, authoritative=thumb_auth)
            anc_kf, anc_local = self._make_kf_anchor(gx, gy, kf_poses)
            rec = {
                "id": fid,
                "goal_xy_m": [round(gx, 2), round(gy, 2)],
                "dist_m": round(float(fr.path_dist_m), 2),
                "dir": d_lbl,
                "bearing_deg": b_deg,
                "size_m": round(float(fr.size_m), 2),
                "unk_m2": round(float(lu), 1),
                "clearance_m": round(float(cl), 2),
                "near": near_lbl,
                "thumb_kf": tkf,
            }
            items.append(rec)
            choices[fid] = {**rec, "anchor_kf": anc_kf, "anchor_local": anc_local}
        with self._nav_lock:
            self._frontier_rev += 1
            rev = self._frontier_rev
            self._frontier_choices = choices
        return items, total_raw, blacklisted, rev

    def list_frontiers(self, limit: int = 8) -> dict[str, Any]:
        """返回全局去重、避开冷却黑名单的 ``F1..Fk`` 代表性大前沿（不依赖语义 VLM）。"""
        with self._nav_lock:
            ng = self.session.ng
        est = self._est()
        mem = self._mem
        mem_st = mem.status() if mem is not None else {}
        if ng is None or est.get("state") != "localized" or est.get("xy") is None:
            return {
                "available": False,
                "reason": "no_map_yet" if ng is None else str(est.get("reason") or "not_localized"),
                "revision": self._frontier_rev,
                "frontiers": [],
            }
        here = (float(est["xy"][0]), float(est["xy"][1]))
        th_raw = est.get("theta")
        theta = float(th_raw) if th_raw is not None and math.isfinite(float(th_raw)) else None
        items, total_raw, blacklisted, rev = self._build_frontier_list(ng, here, theta, limit=limit)
        return {
            "available": True,
            "revision": rev,
            "pose": {"xy_m": [round(here[0], 2), round(here[1], 2)],
                     "theta_rad": None if theta is None else round(theta, 3)},
            "world": mem_st.get("world_id") or mem_st.get("world_key"),
            "world_key": mem_st.get("world_key"),
            "session": mem_st.get("session_id"),
            "total_raw": total_raw,
            "blacklisted": blacklisted,
            "frontiers": items,
        }

    @staticmethod
    def _make_kf_anchor(
        gx: float, gy: float, kf_poses: dict[int, tuple[float, float, float]],
    ) -> tuple[int | None, tuple[float, float] | None]:
        """将世界坐标挂靠到最近关键帧水平局部系，使回环挪动后仍能跟踪目标。"""
        if not kf_poses:
            return None, None
        anc_kf = min(kf_poses, key=lambda k: math.hypot(kf_poses[k][0] - gx, kf_poses[k][1] - gy))
        kx, ky, kyaw = kf_poses[anc_kf]
        ddx, ddy = gx - kx, gy - ky
        ck, sk = math.cos(kyaw), math.sin(kyaw)
        return int(anc_kf), (ck * ddx + sk * ddy, -sk * ddx + ck * ddy)

    @staticmethod
    def _resolve_kf_anchor(
        entry: dict[str, Any], kf_poses: dict[int, tuple[float, float, float]],
    ) -> tuple[float, float]:
        gx, gy = float(entry["goal_xy_m"][0]), float(entry["goal_xy_m"][1])
        anc_kf = entry.get("anchor_kf")
        anc_local = entry.get("anchor_local")
        if anc_kf is not None and anc_local is not None and int(anc_kf) in kf_poses:
            kx, ky, kyaw = kf_poses[int(anc_kf)]
            lx, ly = float(anc_local[0]), float(anc_local[1])
            ck, sk = math.cos(kyaw), math.sin(kyaw)
            return kx + ck * lx - sk * ly, ky + sk * lx + ck * ly
        return gx, gy

    @staticmethod
    def _normalize_zone_id(zone_id: str) -> str:
        raw = str(zone_id or "").strip().upper()
        if raw in ("ORIGIN", "SPAWN", "START", "ORG", "S"):
            return "origin"
        if raw.isdigit():
            return f"Z{raw}"
        return raw

    def estimate_bbox_world(
        self,
        bbox_norm: Sequence[float],
        *,
        max_age_s: float = 2.0,
        fov_h_deg: float = 102.45,
    ) -> dict[str, Any] | None:
        """结合最新双目点云与当前位姿，为归一化 2D 框（``[x1, y1, x2, y2] ∈ 0..1``）估计 3D 距离、方位与地图系坐标。

        双目不可用或框内有效点不足时，优雅回退为仅水平方位角（``range_source="bbox_angle"``）。
        """
        if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) < 4:
            return None
        try:
            x1, y1, x2, y2 = (float(bbox_norm[i]) for i in range(4))
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
        y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
        bw, bh = x2 - x1, y2 - y1
        if bw <= 1e-4 or bh <= 1e-4:
            return None
        with self._state_lock:
            snap = self._stereo_pts_snap
        est = self._est()
        loc_ok = est.get("state") == "localized" and est.get("xy") is not None
        here = (float(est["xy"][0]), float(est["xy"][1])) if loc_ok else None
        th_raw = est.get("theta") if loc_ok else None
        theta = float(th_raw) if (th_raw is not None and math.isfinite(float(th_raw))) else None

        now = self._clock()
        if snap is not None and (now - snap[0]) <= float(max_age_s):
            _ts, pts_tr, (fx, cx, cy, w_i, h_i) = snap
            if len(pts_tr) >= 12 and w_i > 0 and h_i > 0 and fx > 1.0:
                pts_w = np.asarray(pts_tr, dtype=np.float32) * float(self.cfg.world_scale)
                x_f = pts_w[:, 0]
                ok_d = (x_f >= 0.35) & (x_f <= 12.0)
                if np.any(ok_d):
                    sub = pts_w[ok_d]
                    u = fx * (-sub[:, 1] / sub[:, 0]) + cx
                    v = fx * (-sub[:, 2] / sub[:, 0]) + cy
                    u_lo, u_hi = (x1 + 0.20 * bw) * w_i, (x2 - 0.20 * bw) * w_i
                    v_lo, v_hi = (y1 + 0.15 * bh) * h_i, (y2 - 0.15 * bh) * h_i
                    in_b = (u >= u_lo) & (u <= u_hi) & (v >= v_lo) & (v <= v_hi)
                    if int(np.count_nonzero(in_b)) >= 12:
                        sel = sub[in_b]
                        # 35 分位前向距离抗人物肩后背景穿透，中位横向偏移稳方位
                        dx_c = float(np.percentile(sel[:, 0], 35.0))
                        dy_c = float(np.median(sel[:, 1]))
                        dist_m = math.hypot(dx_c, dy_c)
                        b_deg = int(round(math.degrees(math.atan2(dy_c, dx_c))))
                        d_lbl = self._bearing_label((0.0, 0.0), 0.0, (dx_c, dy_c))[0]
                        xy_w: list[float] | None = None
                        if here is not None and theta is not None:
                            ct, st_v = math.cos(theta), math.sin(theta)
                            wx = here[0] + ct * dx_c - st_v * dy_c
                            wy = here[1] + st_v * dx_c + ct * dy_c
                            xy_w = [round(wx, 2), round(wy, 2)]
                        return {
                            "dist_m": round(dist_m, 2),
                            "dir": d_lbl,
                            "bearing_deg": b_deg,
                            "xy_m": xy_w,
                            "range_source": "stereo_3d",
                        }
        # 兜底：无有效双目点时按归一化水平中心角给方位
        cx_n = 0.5 * (x1 + x2)
        b_deg = int(round((0.5 - cx_n) * float(fov_h_deg)))
        b_rad = math.radians(b_deg)
        d_lbl = self._bearing_label((0.0, 0.0), 0.0, (math.cos(b_rad), math.sin(b_rad)))[0]
        return {
            "dist_m": None,
            "dir": d_lbl,
            "bearing_deg": b_deg,
            "xy_m": None,
            "range_source": "bbox_angle",
        }

    def _build_zone_list(
        self, ng: Any, here: tuple[float, float], theta: float | None, *,
        limit: int = 6, exclude_xy: Sequence[tuple[float, float]] = (),
    ) -> tuple[list[dict[str, Any]], int]:
        """构建出生点 ``origin`` + 已探空旷区中心 ``Z1..Zk`` 并更新选择缓存（不依赖语义 VLM）。"""
        with self._nav_lock:
            kf_poses = self._kf_poses_snap
            thumb_kfs = self._thumb_kfs_snap
        mem = self._mem
        tid_fn = getattr(mem, "thumb_ids", None)
        thumb_auth = callable(tid_fn)
        if thumb_auth:
            thumb_kfs = tid_fn()
        sm = self._semantic
        ents: list[dict[str, Any]] = []
        kf_sums: dict[int, str] = {}
        kf_rzs: dict[int, str] = {}
        if sm is not None:
            try:
                ents = list(sm.list_landmarks(include_neighbors=False, include_overhead=False) or ())
            except Exception:  # noqa: BLE001
                ents = []
            ks_fn = getattr(sm, "keyframe_summaries", None)
            if callable(ks_fn):
                try:
                    kf_sums = dict(ks_fn() or {})
                except Exception:  # noqa: BLE001
                    kf_sums = {}
            rz_fn = getattr(sm, "keyframe_room_zones", None)
            if callable(rz_fn):
                try:
                    kf_rzs = dict(rz_fn() or {})
                except Exception:  # noqa: BLE001
                    kf_rzs = {}

        def _pick_nearest_kf_val(tbl: dict[int, str], gx: float, gy: float, tkf: int | None, max_len: int) -> str | None:
            if not tbl:
                return None
            val: str | None = None
            if tkf is not None and int(tkf) in tbl:
                val = tbl[int(tkf)]
            else:
                best_d = 5.0
                for k_s, txt_s in tbl.items():
                    kp = kf_poses.get(int(k_s))
                    if kp is None or not txt_s:
                        continue
                    dk = math.hypot(float(kp[0]) - gx, float(kp[1]) - gy)
                    if dk < best_d:
                        best_d = dk
                        val = txt_s
            return " ".join(str(val).strip().split())[:max_len] if val else None

        def _zone_semantics(gx: float, gy: float, tkf: int | None) -> tuple[str | None, list[str], str | None, str | None]:
            maj: list[tuple[float, int, str, str]] = []
            prp: list[tuple[float, int, str, str]] = []
            for e in ents:
                cw = e.get("center_map_world")
                if not cw or len(cw) < 2:
                    continue
                d = math.hypot(float(cw[0]) - gx, float(cw[1]) - gy)
                if d >= 6.0:
                    continue
                item = (d, -len(e.get("kf_ids") or ()), str(e.get("entity_id") or ""), str(e.get("label") or "?"))
                if e.get("tier") != "prop":
                    maj.append(item)
                else:
                    prp.append(item)
            pool = maj if maj else prp
            pool.sort()
            near_lbl = f"{pool[0][3]} ({pool[0][0]:.1f}m)" if pool else None
            top_lbls: list[str] = []
            seen_low: set[str] = set()
            for d, _nk, _eid, lb in pool:
                if d > 5.0 and top_lbls:
                    break
                key = lb.strip().lower()
                if key and key not in seen_low:
                    seen_low.add(key)
                    top_lbls.append(lb.strip())
                    if len(top_lbls) >= 3:
                        break
            z_sum = _pick_nearest_kf_val(kf_sums, gx, gy, tkf, 100)
            z_rz = _pick_nearest_kf_val(kf_rzs, gx, gy, tkf, 32)
            return near_lbl, top_lbls, z_sum, z_rz

        items: list[dict[str, Any]] = []
        choices: dict[str, dict[str, Any]] = {}
        excl: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in exclude_xy]
        if kf_poses:
            k_orig = min(kf_poses)
            ox, oy, _ = kf_poses[k_orig]
            sn = ng.snap_to_center((ox, oy), 1.0)
            gx, gy = (float(ng.to_world(sn[0])[0]), float(ng.to_world(sn[0])[1])) if sn is not None else (float(ox), float(oy))
            cl_v = float(ng.clearance[sn[0]]) if sn is not None else 0.0
            d_lbl, b_deg = self._bearing_label(here, theta, (gx, gy))
            tkf = self._pick_frontier_thumb_kf(gx, gy, kf_poses, thumb_kfs, authoritative=thumb_auth)
            anc_kf, anc_local = self._make_kf_anchor(gx, gy, {k_orig: kf_poses[k_orig]})
            z_near, z_lms, z_sum, z_rz = _zone_semantics(gx, gy, tkf)
            rec = {
                "id": "origin",
                "kind": "origin",
                "goal_xy_m": [round(gx, 2), round(gy, 2)],
                "dist_m": round(math.hypot(gx - here[0], gy - here[1]), 2),
                "dir": d_lbl,
                "bearing_deg": b_deg,
                "clearance_m": round(cl_v, 2),
                "near": z_near,
                "room_zone": z_rz,
                "landmarks": z_lms,
                "summary": z_sum,
                "thumb_kf": tkf,
            }
            items.append(rec)
            choices["origin"] = {**rec, "anchor_kf": anc_kf, "anchor_local": anc_local}
            excl.append((gx, gy))
        for idx, ((gx, gy), cl_v) in enumerate(
            open_zones(ng, here, limit=max(1, min(16, int(limit))), exclude_xy=excl), 1,
        ):
            zid = f"Z{idx}"
            d_lbl, b_deg = self._bearing_label(here, theta, (gx, gy))
            tkf = self._pick_frontier_thumb_kf(gx, gy, kf_poses, thumb_kfs, authoritative=thumb_auth)
            anc_kf, anc_local = self._make_kf_anchor(gx, gy, kf_poses)
            z_near, z_lms, z_sum, z_rz = _zone_semantics(gx, gy, tkf)
            rec = {
                "id": zid,
                "kind": "open_space",
                "goal_xy_m": [round(gx, 2), round(gy, 2)],
                "dist_m": round(math.hypot(gx - here[0], gy - here[1]), 2),
                "dir": d_lbl,
                "bearing_deg": b_deg,
                "clearance_m": round(cl_v, 2),
                "near": z_near,
                "room_zone": z_rz,
                "landmarks": z_lms,
                "summary": z_sum,
                "thumb_kf": tkf,
            }
            items.append(rec)
            choices[zid] = {**rec, "anchor_kf": anc_kf, "anchor_local": anc_local}
        with self._nav_lock:
            self._zone_rev += 1
            rev = self._zone_rev
            self._zone_choices = choices
        return items, rev

    def list_zones(self, limit: int = 6) -> dict[str, Any]:
        """返回出生点 ``origin`` 与去重后的已探空旷区中心 ``Z1..Zk``（不依赖语义 VLM）。"""
        with self._nav_lock:
            ng = self.session.ng
            f_xy = [tuple(e["goal_xy_m"]) for e in self._frontier_choices.values()]
        est = self._est()
        mem = self._mem
        mem_st = mem.status() if mem is not None else {}
        if ng is None or est.get("state") != "localized" or est.get("xy") is None:
            return {
                "available": False,
                "reason": "no_map_yet" if ng is None else str(est.get("reason") or "not_localized"),
                "revision": self._zone_rev,
                "zones": [],
            }
        here = (float(est["xy"][0]), float(est["xy"][1]))
        th_raw = est.get("theta")
        theta = float(th_raw) if th_raw is not None and math.isfinite(float(th_raw)) else None
        items, rev = self._build_zone_list(ng, here, theta, limit=limit, exclude_xy=f_xy)
        return {
            "available": True,
            "revision": rev,
            "pose": {"xy_m": [round(here[0], 2), round(here[1], 2)],
                     "theta_rad": None if theta is None else round(theta, 3)},
            "world": mem_st.get("world_id") or mem_st.get("world_key"),
            "world_key": mem_st.get("world_key"),
            "session": mem_st.get("session_id"),
            "zones": items,
        }

    def goto_zone(self, zone_id: str) -> dict[str, Any]:
        """导航到出生点 ``origin`` 或编号空旷区 ``Z1..Zk``（支持 ``origin/spawn/S`` 或 ``Z1/1``）。"""
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        zid = self._normalize_zone_id(zone_id)
        with self._nav_lock:
            empty = not self._zone_choices
        if empty:
            self.list_zones()
        with self._nav_lock:
            entry = self._zone_choices.get(zid)
            kf_poses = self._kf_poses_snap
            avail = list(self._zone_choices.keys())
        if entry is None:
            return {"ok": False, "reason": "zone_not_found", "id": zid, "available_ids": avail}
        gx, gy = self._resolve_kf_anchor(entry, kf_poses)
        res = self.goto(gx, gy, _goal_kind="zone")
        summary = {k: v for k, v in entry.items() if k not in ("anchor_kf", "anchor_local")}
        return {**res, "mode": "goto_zone", "zone": summary}

    def goto_frontier(self, frontier_id: str) -> dict[str, Any]:
        """按 ``list_frontiers`` / 标注俯视图发布的编号（如 ``F1`` 或 ``1``）导航到对应大前沿。"""
        if not self.running:
            return {"ok": False, "reason": "navmesh_not_running"}
        fid = str(frontier_id or "").strip().upper()
        if fid.isdigit():
            fid = f"F{fid}"
        with self._nav_lock:
            entry = self._frontier_choices.get(fid)
            kf_poses = self._kf_poses_snap
            avail = sorted(self._frontier_choices.keys())
        if entry is None:
            return {"ok": False, "reason": "frontier_not_found", "id": fid, "available_ids": avail}
        gx, gy = self._resolve_kf_anchor(entry, kf_poses)
        res = self.goto(gx, gy, _goal_kind="frontier")
        summary = {k: v for k, v in entry.items() if k not in ("anchor_kf", "anchor_local")}
        return {**res, "mode": "goto_frontier", "frontier": summary}

    def recall_keyframes(
        self,
        *,
        entity_id: str | None = None,
        query: str | None = None,
        frontier_id: str | None = None,
        zone_id: str | None = None,
        x: float | None = None,
        y: float | None = None,
        kf_id: int | None = None,
        radius_m: float = 8.0,
        limit: int = 3,
        require_thumb: bool = True,
    ) -> dict[str, Any]:
        """按本场地标/文本/编号前沿/空旷区路点/世界坐标或帧号召回 Top-K 关键帧（仅读已发布快照，不碰活 mapper）。"""
        import urllib.parse as _up

        lim = max(1, min(12, int(limit)))
        rad = max(0.5, min(50.0, float(radius_m))) if math.isfinite(float(radius_m)) else 8.0
        with self._nav_lock:
            kf_poses = self._kf_poses_snap
            thumb_kfs = self._thumb_kfs_snap
            choices = self._frontier_choices
            z_choices = self._zone_choices
        mem = self._mem
        tid_fn = getattr(mem, "thumb_ids", None)
        thumb_auth = callable(tid_fn)
        if thumb_auth:
            thumb_kfs = tid_fn()
        mem_st = mem.status() if mem is not None else {}
        world_id = mem_st.get("world_id") or mem_st.get("world_key")
        session_id = mem_st.get("session_id")
        est = self._est()
        here = (
            (float(est["xy"][0]), float(est["xy"][1]))
            if est.get("state") == "localized" and est.get("xy") is not None
            else None
        )

        def _thumb_ok(k: int) -> bool:
            if thumb_auth:
                return int(k) in thumb_kfs
            return (int(k) in thumb_kfs) if thumb_kfs else (session_id is not None and world_id is not None)

        def _thumb_url(k: int) -> str | None:
            if not (world_id and session_id):
                return None
            return "/worldmodel/navmesh/memory/thumb?" + _up.urlencode(
                {"world": str(world_id), "session": str(session_id), "k": int(k)}
            )

        def _make_item(
            k: int, *, target_xy: tuple[float, float] | None = None, entity: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            ki = int(k)
            pose = kf_poses.get(ki)
            xy_m = [round(pose[0], 2), round(pose[1], 2)] if pose is not None else None
            yaw_r = round(pose[2], 3) if pose is not None else None
            dist_t = None
            fcos = None
            if pose is not None and target_xy is not None:
                dx, dy = float(target_xy[0]) - pose[0], float(target_xy[1]) - pose[1]
                d = math.hypot(dx, dy)
                dist_t = round(d, 2)
                if d > 1e-6:
                    fcos = round((dx * math.cos(pose[2]) + dy * math.sin(pose[2])) / d, 3)
            has_t = _thumb_ok(ki)
            rec: dict[str, Any] = {
                "k": ki,
                "world_id": world_id,
                "session_id": session_id,
                "source": "current",
                "xy_m": xy_m,
                "yaw_rad": yaw_r,
                "dist_to_target_m": dist_t,
                "facing_cos": fcos,
                "has_thumb": bool(has_t),
                "thumb_url": _thumb_url(ki),
            }
            if entity is not None:
                rec["entity_id"] = entity.get("entity_id")
                rec["label"] = entity.get("label")
                rec["category"] = entity.get("category")
            return rec

        def _diverse_pick(cands: list[tuple[float, int, dict[str, Any] | None]],
                          target_xy: tuple[float, float] | None, *, force_first: int | None = None) -> list[dict[str, Any]]:
            # 按分数降序，结合位移 >=0.5 m 或朝向差 >=25° 去重，避免返回 3 张几乎同视角帧。
            ranked = sorted(cands, key=lambda it: it[0], reverse=True)
            picked: list[dict[str, Any]] = []
            used_k: set[int] = set()
            used_poses: list[tuple[float, float, float]] = []

            def _accept(ki: int, ent: dict[str, Any] | None, ignore_div: bool = False) -> bool:
                if ki in used_k:
                    return False
                if require_thumb and not _thumb_ok(ki):
                    return False
                pose = kf_poses.get(ki)
                if (not ignore_div) and pose is not None and used_poses:
                    for ux, uy, uyaw in used_poses:
                        if math.hypot(pose[0] - ux, pose[1] - uy) < 0.5:
                            dyaw = abs((pose[2] - uyaw + math.pi) % (2.0 * math.pi) - math.pi)
                            if dyaw < math.radians(25.0):
                                return False
                used_k.add(ki)
                if pose is not None:
                    used_poses.append(pose)
                picked.append(_make_item(ki, target_xy=target_xy, entity=ent))
                return True

            if force_first is not None:
                for _sc, ki, ent in ranked:
                    if ki == int(force_first):
                        _accept(ki, ent, ignore_div=True)
                        break
            for _sc, ki, ent in ranked:
                if len(picked) >= lim:
                    break
                _accept(ki, ent, ignore_div=False)
            if len(picked) < lim:
                for _sc, ki, ent in ranked:
                    if len(picked) >= lim:
                        break
                    _accept(ki, ent, ignore_div=True)
            return picked

        def _pose_cands(tx: float, ty: float, entity: dict[str, Any] | None = None) -> list[tuple[float, int, dict[str, Any] | None]]:
            out_c: list[tuple[float, int, dict[str, Any] | None]] = []
            for ki, (kx, ky, kyaw) in kf_poses.items():
                dx, dy = tx - kx, ty - ky
                d = math.hypot(dx, dy)
                if d > rad:
                    continue
                ca = (dx * math.cos(kyaw) + dy * math.sin(kyaw)) / d if d > 1e-6 else 1.0
                sc = (ca + 0.35) / (abs(d - 2.5) + 1.0)
                if ca < -0.2:
                    sc *= 0.25
                out_c.append((sc, ki, entity))
            return out_c

        if kf_id is not None:
            ki = int(kf_id)
            return {
                "ok": True, "mode": "kf", "world_id": world_id, "session_id": session_id,
                "target": {"kf_id": ki}, "keyframes": [_make_item(ki)],
            }

        if entity_id or (query and str(query).strip()):
            sm = self._semantic
            if sm is None:
                return {
                    "ok": False, "mode": "landmark", "reason": f"semantic_inactive:{self._semantic_reason}",
                    "world_id": world_id, "session_id": session_id, "keyframes": [],
                }
            if entity_id:
                eid_s = str(entity_id).strip()
                all_e = list(sm.list_landmarks(include_neighbors=False, include_overhead=True) or ())
                matched = [e for e in all_e if str(e.get("entity_id") or "") == eid_s]
                target_info: dict[str, Any] = {"entity_id": eid_s}
            else:
                q_s = str(query).strip()
                matched = list(sm.query_landmark(
                    q_s, ref_xy_world=here, include_neighbors=False, include_overhead=True,
                ) or ())
                target_info = {"query": q_s}
            if not matched:
                return {
                    "ok": True, "mode": "landmark", "reason": "landmark_not_found",
                    "world_id": world_id, "session_id": session_id, "target": target_info, "keyframes": [],
                }
            cands_l: list[tuple[float, int, dict[str, Any] | None]] = []
            first_bk: int | None = None
            cw0 = matched[0].get("center_map_world")
            txy = (float(cw0[0]), float(cw0[1])) if cw0 and len(cw0) >= 2 else None
            for e_idx, e in enumerate(matched[:6]):
                bk = e.get("best_kf_id")
                klist: list[int] = []
                if bk is not None:
                    bki = int(bk)
                    klist.append(bki)
                    if first_bk is None:
                        first_bk = bki
                for raw_k in reversed(e.get("kf_ids") or ()):
                    ki = int(raw_k)
                    if ki not in klist:
                        klist.append(ki)
                for r_i, ki in enumerate(klist):
                    cands_l.append((10.0 - e_idx * 1.5 - r_i * 0.25, ki, e))
            return {
                "ok": True, "mode": "landmark", "world_id": world_id, "session_id": session_id,
                "target": target_info, "keyframes": _diverse_pick(cands_l, txy, force_first=first_bk),
            }

        if frontier_id and str(frontier_id).strip():
            fid = str(frontier_id).strip().upper()
            if fid.isdigit():
                fid = f"F{fid}"
            entry = choices.get(fid)
            if entry is None:
                return {
                    "ok": False, "mode": "frontier", "reason": "frontier_not_found",
                    "id": fid, "available_ids": sorted(choices.keys()),
                    "world_id": world_id, "session_id": session_id, "keyframes": [],
                }
            gx, gy = self._resolve_kf_anchor(entry, kf_poses)
            tkf = entry.get("thumb_kf")
            cands_f = _pose_cands(gx, gy)
            if tkf is not None and all(ki != int(tkf) for _, ki, _ in cands_f):
                cands_f.append((9.0, int(tkf), None))
            return {
                "ok": True, "mode": "frontier", "world_id": world_id, "session_id": session_id,
                "target": {"frontier_id": fid, "goal_xy_m": [round(gx, 2), round(gy, 2)]},
                "keyframes": _diverse_pick(cands_f, (gx, gy), force_first=None if tkf is None else int(tkf)),
            }

        if zone_id and str(zone_id).strip():
            zid = self._normalize_zone_id(zone_id)
            if not z_choices:
                self.list_zones()
                with self._nav_lock:
                    z_choices = self._zone_choices
            entry_z = z_choices.get(zid)
            if entry_z is None:
                return {
                    "ok": False, "mode": "zone", "reason": "zone_not_found",
                    "id": zid, "available_ids": list(z_choices.keys()),
                    "world_id": world_id, "session_id": session_id, "keyframes": [],
                }
            gx, gy = self._resolve_kf_anchor(entry_z, kf_poses)
            tkf = entry_z.get("thumb_kf")
            cands_z = _pose_cands(gx, gy)
            if tkf is not None and all(ki != int(tkf) for _, ki, _ in cands_z):
                cands_z.append((9.0, int(tkf), None))
            return {
                "ok": True, "mode": "zone", "world_id": world_id, "session_id": session_id,
                "target": {"zone_id": zid, "goal_xy_m": [round(gx, 2), round(gy, 2)]},
                "keyframes": _diverse_pick(cands_z, (gx, gy), force_first=None if tkf is None else int(tkf)),
            }

        if x is not None and y is not None:
            tx, ty = float(x), float(y)
            if not (math.isfinite(tx) and math.isfinite(ty)):
                return {"ok": False, "mode": "xy", "reason": "x_y_must_be_finite", "keyframes": []}
            return {
                "ok": True, "mode": "xy", "world_id": world_id, "session_id": session_id,
                "target": {"xy_m": [round(tx, 2), round(ty, 2)], "radius_m": round(rad, 2)},
                "keyframes": _diverse_pick(_pose_cands(tx, ty), (tx, ty)),
            }

        return {"ok": False, "reason": "target_required", "keyframes": []}

    def spatial_context(
        self,
        *,
        query: str | None = None,
        near_m: float = 8.0,
        near_limit: int = 8,
        zone_limit: int = 6,
        frontier_limit: int = 6,
        past_labels: Sequence[str] = (),
        refresh_lists: bool = False,
    ) -> dict[str, Any]:
        """生成面向任意 LLM 宿主的紧凑 L0 空间上下文（分 ``static_text`` / ``dynamic_text`` 保 KV cache）。

        仅读取已发布快照，不触碰活 ``mapper``；当已有 ``_zone_choices`` / ``_frontier_choices`` 且
        ``refresh_lists=False`` 时直接复用并按当前关键帧位姿重算锚点（避免每轮聊天重跑 Dijkstra）。
        """
        import zlib

        def _num_key(entry: dict[str, Any]) -> tuple[int, str]:
            eid = str(entry.get("id") or "")
            if len(eid) >= 2 and eid[1:].isdigit():
                return int(eid[1:]), eid
            return 999, eid

        with self._nav_lock:
            ng = self.session.ng
            mode = str(self.session.mode)
            last_plan = dict(self.session.last) if isinstance(self.session.last, dict) else {}
            kf_poses = self._kf_poses_snap
            f_choices = dict(self._frontier_choices)
            z_choices = dict(self._zone_choices)
            active_lm = dict(self._active_landmark) if isinstance(self._active_landmark, dict) else None
            follow_g = dict(self._follow_goal) if isinstance(self._follow_goal, dict) else None
        mem = self._mem
        mem_st = mem.status() if mem is not None else {}
        world_id = mem_st.get("world_id") or mem_st.get("world_key")
        world_key = mem_st.get("world_key") or world_id or "unknown"
        session_id = mem_st.get("session_id")
        est = self._est()
        loc_ok = est.get("state") == "localized" and est.get("xy") is not None
        here = (float(est["xy"][0]), float(est["xy"][1])) if loc_ok else None
        th_raw = est.get("theta") if loc_ok else None
        theta = float(th_raw) if (th_raw is not None and math.isfinite(float(th_raw))) else None

        if ng is not None and here is not None and (refresh_lists or not f_choices or not z_choices):
            if refresh_lists or not f_choices:
                try:
                    self._build_frontier_list(ng, here, theta, limit=max(8, int(frontier_limit)))
                except Exception:  # noqa: BLE001
                    pass
            if refresh_lists or not z_choices:
                try:
                    with self._nav_lock:
                        f_excl = [tuple(e["goal_xy_m"]) for e in self._frontier_choices.values()]
                    self._build_zone_list(ng, here, theta, limit=max(6, int(zone_limit)), exclude_xy=f_excl)
                except Exception:  # noqa: BLE001
                    pass
            with self._nav_lock:
                f_choices = dict(self._frontier_choices)
                z_choices = dict(self._zone_choices)

        lp_grid = last_plan.get("grid") if isinstance(last_plan.get("grid"), dict) else {}
        free_m2 = float(lp_grid.get("observed_free_m2") or 0.0)
        free_bucket = int(round(free_m2 / 10.0) * 10)

        _TAIL_STOPS = frozenset({"a", "an", "the", "and", "or", "with", "of", "in", "on", "to", "by", "at", "for", "from", "near", "along"})

        def _clean_lbl(s: Any, max_len: int = 24, *, drop_tail_stop: bool = False) -> str:
            raw = " ".join(str(s or "").strip().split())
            clean = "".join(ch for ch in raw if 32 <= ord(ch) < 127).strip()
            if len(clean) <= max_len:
                return clean
            cut = clean[:max_len]
            if clean[max_len].isalnum() and " " in cut:
                trimmed = cut.rsplit(" ", 1)[0].rstrip(",;:- ")
                if len(trimmed) >= max(4, max_len // 3):
                    cut = trimmed
            cut = cut.rstrip(",;:- ")
            if drop_tail_stop:
                words = cut.split()
                while len(words) > 2 and words[-1].rstrip(".,;:").lower() in _TAIL_STOPS:
                    words.pop()
                cut = " ".join(words).rstrip(",;:- ")
            return cut.strip()

        sm = self._semantic
        ents: list[dict[str, Any]] = []
        kf_sums_ctx: dict[int, str] = {}
        if sm is not None:
            try:
                ents = list(sm.list_landmarks(include_neighbors=False, include_overhead=False) or ())
            except Exception:  # noqa: BLE001
                ents = []
            ks_fn = getattr(sm, "keyframe_summaries", None)
            if callable(ks_fn):
                try:
                    kf_sums_ctx = dict(ks_fn() or {})
                except Exception:  # noqa: BLE001
                    kf_sums_ctx = {}

        # ---- 慢变 static_text（不含相对当前位姿的距离/朝向，便于宿主守住 Prompt Cache）----
        major_cnt = sum(1 for e in ents if e.get("tier") != "prop")
        prop_cnt = len(ents) - major_cnt
        ent_tag = f"entities={len(ents)}(major={major_cnt})" if prop_cnt > 0 else f"entities={len(ents)}"
        z_ordered = sorted(
            z_choices.values(),
            key=lambda e: (0 if e.get("kind") == "origin" else 1, *_num_key(e)),
        )[: max(1, int(zone_limit)) + 1]
        z_static_parts: list[str] = []
        scene_parts: list[str] = []
        seen_scene: set[str] = set()
        for z in z_ordered:
            zid = "ORG" if z.get("kind") == "origin" else str(z.get("id") or "?")
            z_rz_s = _clean_lbl(z.get("room_zone"), 22)
            z_head = f"{zid}[{z_rz_s}]" if z_rz_s else zid
            z_lms = [lb for lb in (_clean_lbl(x, 24) for x in (z.get("landmarks") or ())) if lb][:3]
            if z_lms:
                picked_lms: list[str] = []
                for lb in z_lms:
                    cand = ", ".join(picked_lms + [lb])
                    if not picked_lms or len(cand) <= 54:
                        picked_lms.append(lb)
                    else:
                        break
                z_desc = ", ".join(picked_lms)
            else:
                near_raw = z.get("near")
                near_base = re.sub(r"\s*\(\d+(?:\.\d+)?m\)\s*$", "", str(near_raw)).strip() if near_raw else ""
                z_desc = (_clean_lbl(near_base, 24) if near_base else "") or ("start" if zid == "ORG" else "open")
            z_static_parts.append(f"{z_head}({z_desc})")
            z_sum_s = _clean_lbl(z.get("summary"), 78, drop_tail_stop=True)
            if z_sum_s and z_sum_s.lower() not in seen_scene and len(scene_parts) < 2:
                seen_scene.add(z_sum_s.lower())
                scene_parts.append(f"{zid}: {z_sum_s}")
        if not scene_parts and kf_sums_ctx:
            latest_k = max(kf_sums_ctx)
            latest_s = _clean_lbl(kf_sums_ctx.get(latest_k), 96, drop_tail_stop=True)
            if latest_s:
                scene_parts.append(latest_s)
        _aff_pri = {"portal": 0, "mirror": 1, "door": 2, "screen": 3, "sit": 4, "interact": 5}
        inter_cands = [
            e for e in ents
            if e.get("tier") != "prop" and isinstance(e.get("affordances"), (list, tuple)) and len(e["affordances"]) > 0
        ]
        inter_cands.sort(key=lambda e: (
            min((_aff_pri.get(str(a), 9) for a in (e.get("affordances") or ())), default=9),
            -len(e.get("kf_ids") or ()),
            str(e.get("entity_id") or ""),
        ))
        interact_parts: list[str] = []
        interact_items: list[dict[str, Any]] = []
        for e in inter_cands[:8]:
            lbl_i = _clean_lbl(e.get("label"), 20) or "?"
            eid_i = str(e.get("entity_id") or "")
            affs_i = [str(a) for a in (e.get("affordances") or ()) if str(a)][:2]
            if affs_i:
                interact_parts.append(f"{lbl_i}[{','.join(affs_i)}]({eid_i})")
                interact_items.append({"id": eid_i, "label": lbl_i, "affordances": affs_i})
        past_clean = sorted({lb for lb in (_clean_lbl(x, 24).lower() for x in past_labels) if lb})[:16]
        static_lines = [
            f"[MAP world={_clean_lbl(world_key, 32)} free~={free_bucket}m2 {ent_tag}]",
        ]
        if z_static_parts:
            static_lines.append("ZONES: " + " | ".join(z_static_parts))
        if interact_parts:
            static_lines.append("INTERACT: " + " | ".join(interact_parts))
        if scene_parts:
            static_lines.append("SCENE: " + " | ".join(scene_parts))
        if past_clean:
            static_lines.append("PAST: " + ", ".join(past_clean))
        static_text = "\n".join(static_lines)
        static_rev = f"{zlib.crc32(static_text.encode('utf-8')) & 0xFFFFFFFF:08x}"

        # ---- 快变 dynamic_text（每轮 user 消息附带）----
        def _compass_of(rad: float | None) -> str:
            if rad is None:
                return "?"
            deg = math.degrees(rad) % 360.0
            names = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
            return f"{names[int(math.floor((deg + 22.5) / 45.0)) % 8]}({int(round(math.degrees(rad)))}deg)"

        mode_s = mode
        if follow_g is not None and follow_g.get("state") not in ("arrived", "lost", "cancelled"):
            mode_s = f"follow->{_clean_lbl(follow_g.get('tag'), 18)}({follow_g.get('state')})"
        elif mode == "goto" and active_lm and active_lm.get("label"):
            mode_s = f"goto->{_clean_lbl(active_lm.get('label'), 20)}"
        pose_s = f"({here[0]:.1f},{here[1]:.1f}) facing={_compass_of(theta)}" if here is not None else "unlocalized"

        zones_rel: list[dict[str, Any]] = []
        closest_zone_s = ""
        for z in z_ordered:
            gx, gy = self._resolve_kf_anchor(z, kf_poses)
            d_m = round(math.hypot(gx - here[0], gy - here[1]), 1) if here is not None else None
            d_lbl, b_deg = self._bearing_label(here, theta, (gx, gy)) if here is not None else (None, None)
            zones_rel.append({
                "id": z.get("id"), "kind": z.get("kind"),
                "goal_xy_m": [round(gx, 2), round(gy, 2)],
                "dist_m": d_m, "dir": d_lbl, "bearing_deg": b_deg,
                "near": z.get("near"),
                "room_zone": z.get("room_zone"),
                "landmarks": list(z.get("landmarks") or ()),
                "summary": z.get("summary"),
            })
        if zones_rel and here is not None:
            cz = min((z for z in zones_rel if z["dist_m"] is not None), key=lambda z: z["dist_m"], default=None)
            if cz is not None:
                closest_zone_s = f" | near={cz['id']}({cz['dist_m']:.1f}m)"

        dyn_lines = [f"[NOW] {mode_s} | pose={pose_s}{closest_zone_s} | free={free_m2:.1f}m2"]

        near_items: list[dict[str, Any]] = []
        near_props_omitted = 0
        if here is not None and ents:
            rad_n = max(1.0, min(30.0, float(near_m)))
            scored_maj: list[tuple[float, dict[str, Any]]] = []
            scored_prp: list[tuple[float, dict[str, Any]]] = []
            for e in ents:
                cw = e.get("center_map_world")
                if not cw or len(cw) < 2:
                    continue
                d = math.hypot(float(cw[0]) - here[0], float(cw[1]) - here[1])
                if d <= rad_n:
                    if e.get("tier") != "prop":
                        scored_maj.append((d, e))
                    else:
                        scored_prp.append((d, e))
            scored_maj.sort(key=lambda it: (it[0], str(it[1].get("entity_id") or "")))
            scored_prp.sort(key=lambda it: (it[0], str(it[1].get("entity_id") or "")))
            lim_n = max(1, min(20, int(near_limit)))
            chosen = scored_maj[:lim_n] if scored_maj else scored_prp[:lim_n]
            near_props_omitted = len(scored_prp) if scored_maj else max(0, len(scored_prp) - len(chosen))
            by_dir: dict[str, list[str]] = {}
            for d, e in chosen:
                cw = e["center_map_world"]
                d_lbl, b_deg = self._bearing_label(here, theta, (float(cw[0]), float(cw[1])))
                lbl = _clean_lbl(e.get("label"), 20) or "?"
                eid = str(e.get("entity_id") or "")
                near_items.append({
                    "id": eid, "label": lbl, "tier": str(e.get("tier") or "major"),
                    "dist_m": round(d, 1), "dir": d_lbl, "bearing_deg": b_deg,
                })
                by_dir.setdefault(d_lbl or "near", []).append(f"{lbl} {d:.1f}m({eid})")
            if by_dir:
                tail_p = f" (+{near_props_omitted} props)" if near_props_omitted > 0 else ""
                dyn_lines.append(f"NEAR(<={rad_n:.0f}m): " + " | ".join(
                    f"{sec} {', '.join(vs)}" for sec, vs in by_dir.items()
                ) + tail_p)

        if zones_rel and here is not None:
            zr_parts = [
                f"{'ORG' if z['kind'] == 'origin' else z['id']} {z['dist_m']:.1f}m {z['dir'] or ''}".strip()
                for z in zones_rel if z["dist_m"] is not None
            ]
            if zr_parts:
                dyn_lines.append("ZONES_REL: " + " | ".join(zr_parts))

        frontiers_rel: list[dict[str, Any]] = []
        f_ordered = sorted(f_choices.values(), key=_num_key)[: max(1, int(frontier_limit))]
        for fr in f_ordered:
            gx, gy = self._resolve_kf_anchor(fr, kf_poses)
            d_m = round(math.hypot(gx - here[0], gy - here[1]), 1) if here is not None else fr.get("dist_m")
            d_lbl, b_deg = self._bearing_label(here, theta, (gx, gy)) if here is not None else (fr.get("dir"), fr.get("bearing_deg"))
            frontiers_rel.append({
                "id": fr.get("id"), "goal_xy_m": [round(gx, 2), round(gy, 2)],
                "dist_m": d_m, "dir": d_lbl, "bearing_deg": b_deg, "unk_m2": fr.get("unk_m2"),
            })
        if frontiers_rel and here is not None:
            fr_parts = [
                f"{f['id']} {f['dist_m']:.1f}m {f['dir'] or ''}(unk {f.get('unk_m2', 0)}m2)".strip()
                for f in frontiers_rel if f["dist_m"] is not None
            ]
            if fr_parts:
                dyn_lines.append("FRONTIERS: " + " | ".join(fr_parts))
        elif mode == "done":
            dyn_lines.append("FRONTIERS: none (explored)")

        matched_lm: list[dict[str, Any]] = []
        matched_kf: list[dict[str, Any]] = []
        q_s = str(query or "").strip()
        if q_s and sm is not None:
            try:
                hits = list(sm.query_landmark(q_s, ref_xy_world=here, include_neighbors=False, include_overhead=True) or ())
                for e in hits[:3]:
                    cw = e.get("center_map_world") or []
                    d_m = None
                    d_lbl = None
                    if here is not None and len(cw) >= 2:
                        d_m = round(math.hypot(float(cw[0]) - here[0], float(cw[1]) - here[1]), 1)
                        d_lbl, _ = self._bearing_label(here, theta, (float(cw[0]), float(cw[1])))
                    matched_lm.append({
                        "id": e.get("entity_id"), "label": _clean_lbl(e.get("label"), 24),
                        "tier": str(e.get("tier") or "major"),
                        "affordances": list(e.get("affordances") or ()),
                        "note": _clean_lbl(e.get("note"), 48) or None,
                        "dist_m": d_m, "dir": d_lbl, "best_kf": e.get("best_kf_id"),
                    })
                rc = self.recall_keyframes(query=q_s, limit=3)
                matched_kf = list(rc.get("keyframes") or ())
            except Exception:  # noqa: BLE001
                pass
        if matched_lm:
            dyn_lines.append(f"MATCH({_clean_lbl(q_s, 18)}): " + " | ".join(
                f"{m['label']}({m['id']}) {m['dist_m']}m {m['dir'] or ''}".strip() for m in matched_lm
            ))

        dynamic_text = "\n".join(dyn_lines)
        return {
            "available": bool(ng is not None and loc_ok),
            "running": bool(self.running),
            "mode": mode,
            "world": world_id,
            "world_key": world_key,
            "session": session_id,
            "static_rev": static_rev,
            "static_text": static_text,
            "dynamic_text": dynamic_text,
            "text": f"{static_text}\n{dynamic_text}",
            "pose": None if here is None else {"xy_m": [round(here[0], 2), round(here[1], 2)],
                                               "theta_rad": None if theta is None else round(theta, 3)},
            "observed_free_m2": round(free_m2, 1),
            "near_landmarks": near_items,
            "near_props_omitted": near_props_omitted,
            "interactive_landmarks": interact_items,
            "zones": zones_rel,
            "frontiers": frontiers_rel,
            "matched_landmarks": matched_lm,
            "matched_keyframes": matched_kf,
        }

    # ---- 外部控制头（VLA 头 A）的输入口 ----
    def policy_frame(self) -> tuple[np.ndarray, float] | None:
        """最近一帧左目 RGB 及采集时刻（perf_counter 域）；需要 ``policy_frames``。"""
        with self._state_lock:
            last = self._policy_hist[-1] if self._policy_hist else None
        if last is None:
            return None
        return last[1], float(last[0])

    def policy_frame_before(self, seconds: float = HISTORY_FRAME_S) -> tuple[np.ndarray, float] | None:
        """距今 ``seconds`` 秒最近的一帧左目 RGB。

        默认取训练侧两帧间距（policy_histframe.HISTORY_FRAME_S，当前 0.2 s）。
        缺帧时返回最近的旧帧或 None —— 调用方负责回退到当前帧，本函数不改该行为。
        """
        with self._state_lock:
            hist = list(self._policy_hist)
        if not hist:
            return None
        target = self._clock() - float(seconds)
        at, rgb = min(hist, key=lambda item: abs(item[0] - target))
        return rgb, float(at)

    def policy_mode(self) -> int:
        """记忆卡 [mode]：NavSession.mode → 0=follow 1=replan 2=explore 3=stop。

        唯一映射在 policy_modes.from_session_mode，不依赖跟随器的轴值。

        刻意**不拿** ``_nav_lock``：2 Hz 策略循环每拍都会读它，而 ``_nav_lock``
        在建图重建时可能被占住几百毫秒。``session`` 是对象引用、``mode`` 是字符串，
        无锁读到的要么是旧值要么是新值，都合法。
        """
        try:
            session_mode = self.session.mode
        except AttributeError:
            session_mode = None
        return int(from_session_mode(session_mode))

    def policy_guidance(self, steps: int = 3, step_m: float = 0.8) -> dict[str, Any]:
        """给 VLA 的 A* 软引导快照。

        A* 只提供低频的方向先验，不能在这里拥有动作出口。``valid`` 只表示
        当前位姿和跟随路径能否组成一个可用先验；调用方必须把它当作可丢弃的
        输入，而不是停车条件。位姿过期、未定位或没有路径时，返回无引导状态。
        """
        now = self._clock()
        with self._state_lock:
            pose_at = self._pose_at
        est = self._est()
        age_s = None if pose_at is None else max(0.0, now - float(pose_at))
        with self._nav_lock:
            session_mode = self.session.mode
        # A* 只服务固定记忆点重访（goto）。自由探索以及主 LLM 下达的局部
        # 提示词任务由 VLA 自己决定动作，不能把 frontier/旧路径伪装成软引导。
        astar_requested = session_mode == "goto"
        control_mode = (
            "memory_revisit" if session_mode == "goto"
            else "explore" if session_mode == "explore"
            else "idle"
        )
        # 记忆卡 [mode] 与停止归因都从**同一个** NavSession.mode 单向映射，
        # 不再依赖控制线程写 _policy_mode：VLA 接管时控制线程会主动跳过 A* step。
        mode_hint = from_session_mode(session_mode)
        # 定位安全门（2026-11-06）：与 wp / nav mode **完全独立**的判定。
        # 输入只有定位状态、位姿年龄、定位侧 reason；sigma_m 是 NavConfig 常量，
        # 不是逐帧质量，所以 quality_max 保持 None（占位，见 policy_modes）。
        loc = decide_localization(est.get("state"), age_s,
                                  state_reason=est.get("reason"),
                                  pose_stale_s=float(self.cfg.pose_stale_s))
        base: dict[str, Any] = {
            "valid": False,
            "requested": astar_requested,
            "control_mode": control_mode,
            # 显式导航状态原样带出（字符串）。VLA 只拿它做停止判定，
            # 不把它当成 privileged 动作输入喂给模型。
            "nav_state": session_mode,
            # 定位安全门：ok=False 时 VLA 必须停（stop_source=safety_gate_unlocalized），
            # 与「有没有路径先验」无关。本地化不可用（无 navmesh）时为 None，不适用。
            "localization_ok": bool(loc["ok"]),
            "localization_reason": loc["reason"],
            "localization_state": loc["detail"]["state"],
            "localization_state_reason": loc["detail"]["state_reason"],
            "localization_quality": loc["detail"]["quality"],
            "localization_quality_max": loc["detail"]["quality_max"],
            "waypoint": (0.0, 0.0),
            "path": None,
            "mode": mode_hint,
            "pose_age_s": age_s,
            "sigma_m": None,
            "confidence": 0.0,
            "source": "astar_navmesh",
        }
        if not astar_requested:
            base["reason"] = "astar_not_requested" if session_mode == "explore" else "no_memory_revisit"
            return base
        if est.get("state") != "localized":
            base["reason"] = est.get("reason", "not_localized")
            return base
        sigma_m = float(est.get("sigma_m") or 0.0)
        base["sigma_m"] = sigma_m
        if age_s is None or age_s > float(self.cfg.pose_stale_s):
            base["reason"] = "pose_stale"
            return base
        with self._nav_lock:
            follower, mode = self.session.follower, self.session.mode
        if follower is None or mode in ("idle", "done"):
            base["reason"] = "no_active_path"
            return base
        try:
            waypoint = follower.local_goal(est["xy"], float(est["theta"]), None)
            path = follower.path_ahead(est["xy"], float(est["theta"]), steps, step_m)
        except Exception as exc:  # noqa: BLE001 - 引导不可用不能拖垮 VLA
            base["reason"] = f"path_error:{type(exc).__name__}"
            return base
        if waypoint is None:
            base["reason"] = "no_local_goal"
            return base
        # 置信度只用于训练记录和未来的软融合，不作为动作安全判据。
        confidence = 1.0 / (1.0 + max(0.0, sigma_m))
        base.update({
            "valid": True,
            "waypoint": (float(waypoint[0]), float(waypoint[1])),
            "path": None if path is None else [(float(a), float(b)) for a, b in path],
            "mode": mode_hint,
            "confidence": max(0.0, min(1.0, confidence)),
            "reason": "ok",
        })
        return base

    def policy_waypoint(self, lookahead_m: float | None = None) -> tuple[float, float] | None:
        """机体系 ``(dx 右, dz 前)`` 米；没有可走的路径（idle/done/未定位）返回 None。"""
        est = self._est()
        if est.get("state") != "localized":
            return None
        with self._nav_lock:
            follower, mode = self.session.follower, self.session.mode
        if follower is None or mode in ("idle", "done"):
            return None
        return follower.local_goal(est["xy"], float(est["theta"]), lookahead_m)

    def policy_path_ahead(self, steps: int = 3, step_m: float = 0.8) -> list[tuple[float, float]] | None:
        """沿路径前进的 k 个机体系点，给 VLA 看路径形状（不只一个前视点）。

        与 policy_waypoint 同源同坐标；拿不到路径时返回 None（调用方退回单点）。
        """
        est = self._est()
        if est.get("state") != "localized":
            return None
        with self._nav_lock:
            follower, mode = self.session.follower, self.session.mode
        if follower is None or mode in ("idle", "done"):
            return None
        return follower.path_ahead(est["xy"], float(est["theta"]), steps, step_m)

    def ardy_path_target(
        self,
        *,
        cruise_speed_mps: float = 1.35,
        horizon_m: float = 3.6,
    ) -> dict[str, Any] | None:
        """返回当前活跃 A* 导航路径的局部目标快照，供 ARDY 直接沿路径追目标。

        任一安全门触发（未运行、未定位、位姿过期、原地转向、近距急停、窄道强避障纠偏或已抵近 <0.25 m）
        时返回 ``None``，调用方自动退回常规速度路点或安全停步。
        """
        if not self.running:
            return None
        now = self._clock()
        with self._state_lock:
            pose_at = self._pose_at
        if pose_at is None or (now - float(pose_at)) > float(self.cfg.pose_stale_s):
            return None
        est = self._est()
        if est.get("state") != "localized":
            return None
        with self._nav_lock:
            follower, mode = self.session.follower, self.session.mode
            last_step = dict(self._last_step) if isinstance(self._last_step, dict) else {}
        if follower is None or mode in ("idle", "done"):
            return None
        if self._avoid_stopped:
            return None
        if abs(float(getattr(self, "_avoid_bias_ema", 0.0) or 0.0)) >= 0.45:
            return None
        step_state = str(last_step.get("state") or "")
        if step_state and step_state != "following":
            return None
        if last_step.get("avoid_pivot") or last_step.get("bump_barrier_added") or last_step.get("avoid_clear"):
            return None
        snap = follower.ardy_chase_snapshot(
            est["xy"],
            float(est["theta"]),
            horizon_m=horizon_m,
        )
        if snap.get("turning_in_place") or float(snap.get("remaining_m") or 0.0) < 0.25:
            return None
        with self._state_lock:
            clr_snap = tuple(float(v) for v in self._clearance)
        snap["cruise_speed_mps"] = float(cruise_speed_mps)
        snap["goal_id"] = int(self._nav_goal_id)
        snap["clearance_m"] = clr_snap
        snap["avoid_bias_ema"] = float(getattr(self, "_avoid_bias_ema", 0.0) or 0.0)
        return snap

    def _capture_self_hand_capsules(self, sensors: Any) -> tuple[_SelfCapsule, ...]:
        """在采集双目同拍读取 OpenVR 手柄胶囊体；传感器未实现或异常时静默退回空集合。"""
        c = self.cfg
        if not c.self_hand_cull:
            return ()
        fn = getattr(sensors, "self_hand_capsules", None)
        if not callable(fn):
            return ()
        try:
            return tuple(
                fn(
                    hand_radius_m=float(c.self_hand_radius_m),
                    forearm_radius_m=float(c.self_forearm_radius_m),
                    torso_radius_m=float(c.self_torso_radius_m),
                )
            )
        except TypeError:
            try:
                return tuple(
                    fn(
                        hand_radius_m=float(c.self_hand_radius_m),
                        forearm_radius_m=float(c.self_forearm_radius_m),
                    )
                )
            except Exception:  # noqa: BLE001 - 手柄位姿采样失败绝不能阻断避障与建图
                return ()
        except Exception:  # noqa: BLE001 - 手柄位姿采样失败绝不能阻断避障与建图
            return ()

    def _publish_stereo_safety_locked(
        self, near: bool, points: int, clearance: tuple[float, float, float],
        floor: tuple[bool, int, int, bool], tick: float,
    ) -> None:
        """同步和异步路径在同一把状态锁内发布完整的一帧，避免误用上一帧的转向许可。"""
        self._near, self._near_pts = near, points
        self._clearance = clearance
        self._floor_safe = floor
        self._stereo_at = tick
        if not near:
            self._near_eye_since = None
            self._near_defer_pivot = False
        elif not self._near_clear_streak:
            # 消抖期间保留上一次命中的决定，不能把等待连续清空的时间当作持续遮挡。
            self._near_defer_pivot = self._near_eye_since is not None and tick - self._near_eye_since < 0.25

    def _filter_live_stereo_safety(
        self,
        *,
        raw_near: bool,
        raw_pts: int,
        raw_clr: tuple[float, float, float],
        tick: float,
        pts_eff: np.ndarray,
        r_ob: np.ndarray,
        left_img: Any,
        right_img: Any,
        stop_hw: float,
        scale: float,
        self_culled: int = 0,
    ) -> tuple[bool, int, tuple[float, float, float]]:
        """非对称防抖 + 近障触发诊断采样：
        - 触发近障/极窄前方保持 0 ms 单帧即停（绝不延迟急停）；
        - 解除近障/窄前需连续 3 帧或 >= 0.25 s 持续清空，防止 0.16 m <-> 2.80 m 瞬时跳变导致停走反复；
        - 每次触发（节流 <= 5 Hz）记录左右目一致性与命中点深度/高度分布，供排查真障、遮挡或深度噪点。
        """
        c = self.cfg
        dc_raw = float(raw_clr[0]) if len(raw_clr) > 0 else 9.9
        dl_raw = float(raw_clr[1]) if len(raw_clr) > 1 else 9.9
        dr_raw = float(raw_clr[2]) if len(raw_clr) > 2 else 9.9
        with self._state_lock:
            prev_near_pre = bool(self._near)
            prev_dc_pre = float(self._clearance[0]) if len(self._clearance) > 0 else 9.9
            prev_dl_pre = float(self._clearance[1]) if len(self._clearance) > 1 else 9.9
            prev_dr_pre = float(self._clearance[2]) if len(self._clearance) > 2 else 9.9
        # 自身贴镜穿模过滤（发丝/贝雷帽檐/底边衣领/转身甩发糊镜/极小高分噪点）：
        # 仅在 >=0.28 m 真实障碍区无足够实体点时触发，并按剔除贴镜自遮挡点后的剩余点云重新计算
        # near_obstacle 与 local_clearance——若发丝背后确有真墙/家具（如 0.55 m），仍 0 ms 照常急停。
        self_occ_reason: str | None = None
        side_occ_reasons: list[str] = []
        img_h = int(left_img.shape[0]) if hasattr(left_img, "shape") and len(left_img.shape) >= 2 else 0
        img_size = int(getattr(left_img, "size", 0) or 0)
        info_i = self._sensor_info or {}
        fx_i, cy_i = info_i.get("fx"), info_i.get("cy")
        head_pitch_deg_f = math.degrees(math.asin(max(-1.0, min(1.0, float(r_ob[2, 0])))))
        need_coords = bool(raw_near or dc_raw < 0.65 or min(dl_raw, dr_raw) < 0.50)
        coords_full = _corridor_coords(pts_eff, r_ob, self._cam_h, scale) if need_coords else None
        hit_mask: np.ndarray | None = None
        if coords_full is not None and (raw_near or dc_raw < 0.65):
            along_f, across_f, h_f = coords_full
            hit_mask = (
                (along_f > 0.0)
                & (along_f < float(c.stop_ahead_m))
                & (np.abs(across_f) < float(stop_hw))
                & (h_f > float(c.mapper.ground_tol_m))
                & (h_f < float(c.mapper.obst_top_m))
            )
            n_hit_f = int(np.count_nonzero(hit_mask))
            if n_hit_f > 0:
                za_f = along_f[hit_mask]
                ha_f = h_f[hit_mask]
                ca_f = across_f[hit_mask]
                z_p05, z_p50, z_p95 = (float(v) for v in np.percentile(za_f, (5, 50, 95)))
                h_p05, h_p50, h_p95 = (float(v) for v in np.percentile(ha_f, (5, 50, 95)))
                c_p05, c_p50, c_p95 = (float(v) for v in np.percentile(ca_f, (5, 50, 95)))
                bottom_frac = 0.0
                # 自身遮挡的几何只统计贴镜近簇（<0.40 m）；远于 0.40 m 的点必须保留给真墙/家具复检。
                # 旧逻辑要求 >=0.28 m 的远点少于 40 才允许分类，衣服/头发一宽就绕过所有自遮挡规则。
                hit_idx = np.flatnonzero(hit_mask)
                near_idx = hit_idx[along_f[hit_idx] < 0.40]
                n_near = int(len(near_idx))
                if n_near > 0:
                    za_n = along_f[near_idx]
                    ha_n = h_f[near_idx]
                    ca_n = across_f[near_idx]
                    z_n50 = float(np.percentile(za_n, 50))
                    z_n95 = float(np.percentile(za_n, 95))
                    h_n05, h_n50, h_n95 = (float(v) for v in np.percentile(ha_n, (5, 50, 95)))
                    c_n05, c_n50, c_n95 = (float(v) for v in np.percentile(ca_n, (5, 50, 95)))
                    h_n_span = h_n95 - h_n05
                    c_n_span = c_n95 - c_n05
                    above_eye = ha_n >= (float(self._cam_h) + 0.02)
                    n_above = int(np.count_nonzero(above_eye))
                    wall_span_above = 0.0
                    if n_above >= int(c.stop_min_pts):
                        wall_span_above = float(np.percentile(ca_n[above_eye], 95) - np.percentile(ca_n[above_eye], 5))
                    wall_above_broad = bool(n_above >= int(c.stop_min_pts) and wall_span_above >= 0.18)
                    if (
                        img_h >= 200
                        and isinstance(fx_i, (int, float)) and isinstance(cy_i, (int, float))
                        and math.isfinite(float(fx_i)) and math.isfinite(float(cy_i))
                    ):
                        xyz_h = pts_eff[near_idx]
                        valid_x = xyz_h[:, 0] > 1e-4
                        if np.any(valid_x):
                            v_px = float(cy_i) - xyz_h[valid_x, 2] * (float(fx_i) / xyz_h[valid_x, 0])
                            bottom_frac = float(np.mean(v_px >= (0.78 * float(img_h))))
                    # 1) 自身头部附件：贴镜、围绕眼平、垂直/横向跨度有限的宽条也归为自遮挡。
                    #    旧规则要求 |across_p50|>=0.13 且 c_span<0.18，居中的刘海/帽檐/长鬓发全部漏掉。
                    if (
                        n_near >= int(c.stop_min_pts)
                        and z_n50 < 0.30
                        and h_n_span < 0.32
                        and c_n_span < 0.42
                        and h_n05 > float(self._cam_h) - 0.35
                        # 正中间 |across|<0.13m 只有在整簇高于眼平时才按帽檐/发丝剔除；
                        # 眼平正中的真实遮挡仍保留 0ms 急停。
                        and (abs(c_n50) >= 0.13 or h_n05 > float(self._cam_h) + 0.04)
                    ):
                        self_occ_reason = "self_hair_cluster"
                    # 2) 自己躯干/衣服/手臂残点：贴镜、低于眼平、竖向是人体局部高度而非通高墙，
                    #    且本帧确实被自身手/臂/躯干胶囊剔过大量点；若近场眼平以上已有横向连续的
                    #    真墙（wall_above_broad），绝不套用本规则。
                    elif (
                        n_near >= max(120, int(c.stop_min_pts))
                        and z_n50 < 0.34
                        and h_n95 < float(self._cam_h) - 0.04
                        and h_n_span < 0.78
                        and bottom_frac >= 0.35
                        # 自身被剔点数必须至少与残余近点同量级：手/臂/躯干胶囊已经证明画面主体是自身；
                        # 只有少量手部剔除、其余全是真实矮桌/墙面时不能启用该分支。
                        and int(self_culled) >= max(int(c.stop_min_pts), n_near)
                        and not wall_above_broad
                    ):
                        self_occ_reason = "self_body_occlusion"
                    # 3) 平视时画面最底衣领/领结/胸口条带（保留原更保守分支）。
                    elif (
                        z_n50 < 0.34
                        and head_pitch_deg_f > -18.0
                        and bottom_frac >= 0.85
                        and h_n95 < float(self._cam_h) - 0.08
                        and c_n_span < 0.22
                        and not wall_above_broad
                    ):
                        self_occ_reason = "self_bottom_collar"
                    # 4) 转身中 PhysBones 甩发糊镜（< 0.22 m 贴眼，|yaw_rate|>=40°/s，上一帧开阔，封顶 <=4 帧/0.45 s）
                    elif (
                        z_n50 < 0.22
                        and abs(float(self._last_yaw_rate_dps)) >= 40.0
                        and (
                            (self._self_whip_frames == 0 and not prev_near_pre and prev_dc_pre >= 0.85)
                            or (
                                self._self_whip_frames > 0
                                and self._self_whip_frames < 4
                                and self._self_whip_since is not None
                                and (tick - self._self_whip_since) < 0.45
                            )
                        )
                    ):
                        self_occ_reason = "self_turn_hair_whip"
                    # 5) 高分双目极稀疏噪点（>=10 万像素画面内 <140 点且全在 <0.32 m 或前方净空 >=0.70 m）
                    elif img_size >= 100_000 and raw_pts < 140 and (dc_raw >= 0.70 or z_p95 < 0.32):
                        self_occ_reason = "sparse_near_speck"
        if self_occ_reason == "self_turn_hair_whip":
            if self._self_whip_frames == 0:
                self._self_whip_since = tick
            self._self_whip_frames += 1
        elif not raw_near and dc_raw >= 0.65:
            self._self_whip_frames = 0
            self._self_whip_since = None

        pts_cur = pts_eff
        coords_cur = coords_full
        filtered_this_frame = False
        if self_occ_reason is not None and hit_mask is not None and coords_full is not None:
            along_f, across_f, h_f = coords_full
            # 命中中前自遮挡时，同步剥离同一高度带、肩宽内（|across|<0.55 m）的贴镜侧向延伸残点，
            # 防止只删了 ±0.26 m 却把发丝/肩袖残端留在 dl/dr（0.14–0.34 m）引发 local_avoid 猛向另一侧闪躲。
            if self_occ_reason == "sparse_near_speck":
                strip_mask = hit_mask
            elif self_occ_reason == "self_hair_cluster":
                strip_mask = (hit_mask & (along_f < 0.40)) | (
                    (along_f > 0.0) & (along_f < 0.36) & (np.abs(across_f) < 0.55)
                    & (h_f > float(self._cam_h) - 0.38) & (h_f < float(c.mapper.obst_top_m))
                )
            elif self_occ_reason in ("self_body_occlusion", "self_bottom_collar"):
                strip_mask = (hit_mask & (along_f < 0.40)) | (
                    (along_f > 0.0) & (along_f < 0.40) & (np.abs(across_f) < 0.55)
                    & (h_f > float(c.mapper.ground_tol_m)) & (h_f < float(self._cam_h) - 0.04)
                )
            elif self_occ_reason == "self_turn_hair_whip":
                strip_mask = (hit_mask & (along_f < 0.40)) | (
                    (along_f > 0.0) & (along_f < 0.34) & (np.abs(across_f) < 0.55)
                    & (h_f > float(c.mapper.ground_tol_m)) & (h_f < float(c.mapper.obst_top_m))
                )
            else:
                strip_mask = hit_mask & (along_f < 0.40)
            keep_m = ~strip_mask
            pts_cur = pts_eff[keep_m]
            coords_cur = (along_f[keep_m], across_f[keep_m], h_f[keep_m])
            raw_near, raw_pts = near_obstacle(
                pts_cur, r_ob, cam_h=self._cam_h, scale=scale, ahead_m=float(c.stop_ahead_m),
                half_width_m=stop_hw, ground_tol_m=float(c.mapper.ground_tol_m),
                top_m=float(c.mapper.obst_top_m), min_pts=int(c.stop_min_pts),
                _coords=coords_cur,
            )
            raw_clr = local_clearance(
                pts_cur, r_ob, cam_h=self._cam_h, scale=scale,
                ground_tol_m=float(c.mapper.ground_tol_m), top_m=float(c.mapper.obst_top_m),
                center_half_w_m=stop_hw,
            )
            dc_raw = float(raw_clr[0]) if len(raw_clr) > 0 else 9.9
            dl_raw = float(raw_clr[1]) if len(raw_clr) > 1 else 9.9
            dr_raw = float(raw_clr[2]) if len(raw_clr) > 2 else 9.9
            filtered_this_frame = True

        # 左右走廊独立贴镜自遮挡/飞噪过滤（仅修正 local_clearance 的 dl/dr，绝不改动中前 near_obstacle 急停）：
        # 覆盖“正前 dc=2.8 m 开阔，但一缕侧发/衣领/摆臂/高分极稀疏飞噪扫入 |across|∈(0.22,0.55] 把 dl 或 dr 砸成 0.14 m”的场景。
        side_whip_used = False
        if coords_cur is not None and len(pts_cur) > 0 and min(dl_raw, dr_raw) < 0.50:
            along_s, across_s, h_s = coords_cur
            side_in = max(0.18, float(stop_hw) - 0.04)
            side_strip_mask = np.zeros(len(pts_cur), dtype=bool)
            for side_name, side_clr, prev_side_clr in (("left", dl_raw, prev_dl_pre), ("right", dr_raw, prev_dr_pre)):
                if side_clr >= 0.50:
                    continue
                if side_name == "left":
                    lat_m = (across_s > side_in) & (across_s <= 1.05)
                else:
                    lat_m = (across_s < -side_in) & (across_s >= -1.05)
                side_near_m = (
                    (along_s > 0.02)
                    & (along_s < 0.42)
                    & lat_m
                    & (h_s > float(c.mapper.ground_tol_m))
                    & (h_s < float(c.mapper.obst_top_m))
                )
                s_idx = np.flatnonzero(side_near_m)
                n_s = int(len(s_idx))
                if n_s == 0:
                    continue
                za_s = along_s[s_idx]
                ha_s = h_s[s_idx]
                ca_s = across_s[s_idx]
                z_s50 = float(np.percentile(za_s, 50))
                h_s05, h_s95 = (float(v) for v in np.percentile(ha_s, (5, 95)))
                c_s05, c_s50, c_s95 = (float(v) for v in np.percentile(ca_s, (5, 50, 95)))
                h_s_span = h_s95 - h_s05
                c_s_span = c_s95 - c_s05
                n_s_above = int(np.count_nonzero(ha_s >= (float(self._cam_h) + 0.02)))
                n_s_below_chest = int(np.count_nonzero(ha_s <= (float(self._cam_h) - 0.50)))
                side_full_wall = bool(n_s_above >= int(c.stop_min_pts) and n_s_below_chest >= 60)
                side_bottom_frac = 0.0
                if (
                    img_h >= 200
                    and isinstance(fx_i, (int, float)) and isinstance(cy_i, (int, float))
                    and math.isfinite(float(fx_i)) and math.isfinite(float(cy_i))
                ):
                    xyz_s = pts_cur[s_idx]
                    valid_sx = xyz_s[:, 0] > 1e-4
                    if np.any(valid_sx):
                        v_spx = float(cy_i) - xyz_s[valid_sx, 2] * (float(fx_i) / xyz_s[valid_sx, 0])
                        side_bottom_frac = float(np.mean(v_spx >= (0.78 * float(img_h))))
                s_reason: str | None = None
                if img_size >= 100_000 and n_s < 180:
                    s_reason = "side_sparse_speck"
                elif not side_full_wall and abs(c_s50) < 0.55:
                    if (
                        z_s50 < 0.32
                        and h_s_span < 0.36
                        and c_s_span < 0.32
                        and h_s05 > float(self._cam_h) - 0.35
                        and n_s_below_chest < 60
                    ):
                        s_reason = "side_self_hair"
                    elif (
                        z_s50 < 0.36
                        and h_s95 < float(self._cam_h) - 0.04
                        and n_s_above < int(c.stop_min_pts)
                        and (
                            (head_pitch_deg_f > -18.0 and side_bottom_frac >= 0.72 and h_s_span < 0.45 and c_s_span < 0.32)
                            or (int(self_culled) >= max(int(c.stop_min_pts), n_s // 2) and h_s_span < 0.78)
                        )
                    ):
                        s_reason = "side_self_body"
                    elif (
                        z_s50 < 0.26
                        and abs(float(self._last_yaw_rate_dps)) >= 40.0
                        and (
                            (self._self_side_whip_frames == 0 and prev_side_clr >= 0.85)
                            or (
                                self._self_side_whip_frames > 0
                                and self._self_side_whip_frames < 4
                                and self._self_side_whip_since is not None
                                and (tick - self._self_side_whip_since) < 0.45
                            )
                        )
                    ):
                        s_reason = "side_turn_hair_whip"
                        side_whip_used = True
                if s_reason is not None:
                    side_occ_reasons.append(f"{side_name}:{s_reason}")
                    if s_reason == "side_sparse_speck":
                        side_strip_mask |= side_near_m
                    else:
                        side_strip_mask |= (side_near_m & (np.abs(across_s) < 0.55))
            if np.any(side_strip_mask):
                pts_side_rem = pts_cur[~side_strip_mask]
                side_clr_new = local_clearance(
                    pts_side_rem, r_ob, cam_h=self._cam_h, scale=scale,
                    ground_tol_m=float(c.mapper.ground_tol_m), top_m=float(c.mapper.obst_top_m),
                    center_half_w_m=stop_hw,
                )
                # 仅更新左右侧净空，保留中前 dc_raw / raw_near 严格不变
                raw_clr = (float(raw_clr[0]), float(side_clr_new[1]), float(side_clr_new[2]))
                dl_raw, dr_raw = raw_clr[1], raw_clr[2]
                filtered_this_frame = True

        if side_whip_used:
            if self._self_side_whip_frames == 0:
                self._self_side_whip_since = tick
            self._self_side_whip_frames += 1
        elif min(dl_raw, dr_raw) >= 0.65:
            self._self_side_whip_frames = 0
            self._self_side_whip_since = None

        if filtered_this_frame:
            with self._state_lock:
                self._self_occlusion_filtered_frames += 1

        # 仅把集中在相机附近的近距点标成待确认，绝不据此丢点、放行平移或屏蔽陡降。
        # 新的一次遮挡立即采样，避免沿用前一次障碍的分类。
        start_near = raw_near and self._near_eye_since is None and not self._near
        if (raw_near or dc_raw < 0.35 or self_occ_reason is not None or bool(side_occ_reasons)) and (start_near or tick - self._near_diag_last_t >= 0.18):
            self._near_diag_last_t = tick
            try:
                lg, rg = _gray_pair(left_img, right_img)
                lr_ok, lr_ncc = stereo_lr_consistent(lg, rg)
            except Exception:
                lr_ok, lr_ncc = True, -1.0
            diag: dict[str, Any] = {
                "t_s": round(tick - (self._started_at or tick), 3),
                "raw_near": bool(raw_near),
                "raw_pts": int(raw_pts),
                "raw_clr": [round(float(v), 3) for v in raw_clr[:3]],
                "lr_ok": bool(lr_ok),
                "lr_ncc": round(float(lr_ncc), 3),
                "head_pitch_deg": round(head_pitch_deg_f, 1),
                "yaw_rate_dps": round(float(self._last_yaw_rate_dps), 1),
                "self_hand_culled_pts": int(self_culled),
            }
            if self_occ_reason is not None:
                diag["self_occlusion_filtered"] = self_occ_reason
            if side_occ_reasons:
                diag["side_self_occlusion_filtered"] = side_occ_reasons
            coords = coords_full if coords_full is not None else _corridor_coords(pts_eff, r_ob, self._cam_h, scale)
            eye_level = False
            if coords is not None:
                along, across, h = coords
                hit = (
                    (along > 0.0)
                    & (along < float(c.stop_ahead_m))
                    & (np.abs(across) < float(stop_hw))
                    & (h > float(c.mapper.ground_tol_m))
                    & (h < float(c.mapper.obst_top_m))
                )
                n_hit = int(np.count_nonzero(hit))
                if n_hit > 0:
                    za = along[hit]
                    ha = h[hit]
                    ca = across[hit]
                    diag["z_p05_p50_p95"] = [round(float(v), 3) for v in np.percentile(za, (5, 50, 95))]
                    diag["h_p05_p50_p95"] = [round(float(v), 3) for v in np.percentile(ha, (5, 50, 95))]
                    diag["across_p50_m"] = round(float(np.median(ca)), 3)
                    diag["sub_25cm_frac"] = round(float(np.mean(za < 0.25)), 3)
                    eye_level = bool(
                        raw_near and n_hit >= c.stop_min_pts
                        and np.mean((za < .35) & (np.abs(ha - self._cam_h) < .42)) >= .85
                    )
                    diag["eye_level_cluster"] = eye_level
                    # 记录两眼命中范围，便于把近障与画面里的遮挡对齐，不新增截屏或推理。
                    info = self._sensor_info or {}
                    fx, cx, cy, baseline = (info.get(k) for k in ("fx", "cx", "cy", "baseline_m"))
                    if all(isinstance(a, (int, float)) and math.isfinite(a) for a in (fx, cx, cy, baseline)):
                        xyz = pts_eff[hit]
                        xyz = xyz[xyz[:, 0] > 1e-4]
                        if len(xyz):
                            k = fx / xyz[:, 0]
                            v = cy - xyz[:, 2] * k
                            for eye, off in (("left", 0.), ("right", baseline)):
                                u = cx - (xyz[:, 1] + off) * k
                                diag[eye + "_hit_xyxy_px"] = [
                                    round(float(a)) for a in (u.min(), v.min(), u.max(), v.max())
                                ]
            with self._state_lock:
                if eye_level:
                    if self._near_eye_since is None:
                        self._near_eye_since = tick
                else:
                    self._near_eye_since = None
                self._near_obstacle_diag.append(diag)

        raw_blocked = bool(raw_near or (math.isfinite(dc_raw) and dc_raw < 0.65))
        if raw_blocked:
            self._near_clear_streak = 0
            self._near_clear_since = None
            self._near_held_clr = (float(raw_clr[0]), float(raw_clr[1]), float(raw_clr[2]))
            return bool(raw_near), int(raw_pts), self._near_held_clr

        with self._state_lock:
            prev_near = bool(self._near)
            prev_pts = int(self._near_pts)
            prev_dc = float(self._clearance[0]) if len(self._clearance) > 0 else 9.9
        prev_blocked = bool(prev_near or (math.isfinite(prev_dc) and prev_dc < 0.65))
        if prev_blocked:
            self._near_clear_streak += 1
            if self._near_clear_since is None:
                self._near_clear_since = tick
            if self._near_clear_streak < 3 and (tick - self._near_clear_since) < 0.25:
                held_dc = min(dc_raw, float(self._near_held_clr[0]))
                return prev_near, prev_pts, (held_dc, float(raw_clr[1]), float(raw_clr[2]))
        self._near_clear_streak = 0
        self._near_clear_since = None
        self._near_eye_since = None
        return False, 0, (float(raw_clr[0]), float(raw_clr[1]), float(raw_clr[2]))

    def motion_safety_snapshot(self) -> dict[str, Any]:
        """轻量安全快照（供 50 Hz 速度环高频读取，避免持锁调用完整 ``status()``）。"""
        now = float(self._clock())
        running = bool(self.running)
        c = self.cfg
        with self._state_lock:
            pose_at = self._pose_at
            stereo_at = self._stereo_at
            near = bool(self._near)
            near_pts = int(self._near_pts)
            clr = tuple(float(v) for v in self._clearance)
            fsafe = self._floor_safe
            falling = bool(self._fall_active)
            reloc_pending = bool(self._respawn_reloc_pending)
            reloc_failed = bool(self._respawn_reloc_failed)
            map_yaw_rev = int(self._map_yaw_rev)
            map_shift_rev = int(self._map_shift_rev)
            grounded = self._vert_grounded
            grounded_at = self._vert_grounded_at
            ungrounded_since = self._ungrounded_since
        with self._nav_lock:
            mode = str(self.session.mode)
            goal_id = int(self._nav_goal_id)
            goal_kind = str(self._nav_goal_kind)
            avoid_stopped = bool(self._avoid_stopped)
            drive_block = self._drive_block
            drive_enabled = bool(self.drive_enabled)
            dashboard_visible = bool(self._dashboard_visible)
        pose_age = None if pose_at is None else max(0.0, now - float(pose_at))
        stereo_age = None if stereo_at is None else max(0.0, now - float(stereo_at))
        pose_stale = bool(pose_at is None or pose_age is None or pose_age > float(c.pose_stale_s))
        stereo_stale = bool(stereo_at is None or stereo_age is None or stereo_age > float(c.stereo_stale_s))
        floor_ok = bool(fsafe[0]) if len(fsafe) >= 1 else False
        steep_drop = bool(fsafe[3]) if len(fsafe) >= 4 else False
        dc = float(clr[0]) if len(clr) >= 1 else 9.9
        narrow_front = bool(math.isfinite(dc) and dc < 0.65)
        grounded_age = (
            None
            if (grounded is None or not math.isfinite(grounded_at))
            else max(0.0, now - float(grounded_at))
        )
        airborne = bool(self._is_airborne(now) or (ungrounded_since is not None and grounded is False))

        stop_reason: str | None = None
        if not running:
            stop_reason = "not_running"
        elif not drive_enabled:
            stop_reason = "drive_disabled"
        elif drive_block:
            stop_reason = f"drive_block:{drive_block}"
        elif dashboard_visible:
            stop_reason = "dashboard_visible"
        elif falling:
            stop_reason = "falling"
        elif reloc_pending:
            stop_reason = "respawn_relocalizing"
        elif reloc_failed:
            stop_reason = "respawn_reloc_failed"
        elif pose_stale:
            stop_reason = "pose_stale"
        elif stereo_stale:
            stop_reason = "stereo_stale"
        elif near:
            stop_reason = "near_obstacle"
        elif steep_drop:
            stop_reason = "steep_drop"
        elif narrow_front:
            stop_reason = "narrow_front"
        elif avoid_stopped:
            stop_reason = "avoid_stopped"

        valid_ttl = min(float(c.pose_stale_s), float(c.stereo_stale_s), 0.35)
        return {
            "running": running,
            "clock_s": now,
            "valid_until_s": now + max(0.08, valid_ttl),
            "pose_at_s": None if pose_at is None else float(pose_at),
            "pose_age_s": pose_age,
            "pose_stale": pose_stale,
            "stereo_at_s": None if stereo_at is None else float(stereo_at),
            "stereo_age_s": stereo_age,
            "stereo_stale": stereo_stale,
            "near_obstacle": near,
            "near_points": near_pts,
            "stop_ahead_m": float(c.stop_ahead_m),
            "steep_drop": steep_drop,
            "floor_ok": floor_ok,
            "falling": falling,
            "clearance_m": (
                float(clr[0]) if len(clr) > 0 else 9.9,
                float(clr[1]) if len(clr) > 1 else 9.9,
                float(clr[2]) if len(clr) > 2 else 9.9,
            ),
            "narrow_front": narrow_front,
            "drive_enabled": drive_enabled,
            "drive_block": drive_block,
            "dashboard_visible": dashboard_visible,
            "avoid_stopped": avoid_stopped,
            "grounded": grounded,
            "grounded_age_s": grounded_age,
            "airborne": airborne,
            "translation_allowed": stop_reason is None,
            "stop_reason": stop_reason,
            "mode": mode,
            "goal_id": goal_id,
            "goal_kind": goal_kind,
            "map_yaw_rev": map_yaw_rev,
            "map_shift_rev": map_shift_rev,
            "odometry_m": float(self.dr.dist_m),
        }

    def _build_locomotion_snapshot(
        self,
        *,
        tick: float,
        mode: str,
        goal_id: int,
        goal_kind: str,
        goal_xy_m: tuple[float, float] | None,
        follower: Any,
        out: Mapping[str, Any],
        step_info: Mapping[str, Any],
        forward_axis: float,
        turn_rate_rps: float,
        est: Mapping[str, Any],
        near_eff: bool,
        steep_drop: bool,
        clr: tuple[float, float, float],
        goal_err_rad: float | None,
        map_speed_cap_mps: float | None = None,
    ) -> NavLocomotionSnapshot:
        """构建单一时刻一致的 10 Hz 导航运动快照，分离“可用路点”和“停距约束”。"""
        c = self.cfg
        with self._state_lock:
            pose_at = self._pose_at
            stereo_at = self._stereo_at
            near_raw = bool(self._near)
            falling = bool(self._fall_active)
            map_yaw_rev = int(self._map_yaw_rev)
            map_shift_rev = int(self._map_shift_rev)
            grounded = self._vert_grounded
        pose_stale = bool(pose_at is None or max(0.0, tick - float(pose_at)) > float(c.pose_stale_s))
        stereo_stale = bool(stereo_at is None or max(0.0, tick - float(stereo_at)) > float(c.stereo_stale_s))
        airborne = bool(self._is_airborne(tick))
        xy = est.get("xy")
        pose_xy = (float(xy[0]), float(xy[1])) if (est.get("state") == "localized" and xy is not None) else None
        th_raw = est.get("theta")
        pose_th = float(th_raw) if (th_raw is not None and math.isfinite(float(th_raw))) else None

        goal_tol_m = float(getattr(getattr(follower, "cfg", None), "goal_tol_m", 0.30))
        direct_dist: float | None = None
        if pose_xy is not None and goal_xy_m is not None:
            direct_dist = float(math.hypot(goal_xy_m[0] - pose_xy[0], goal_xy_m[1] - pose_xy[1]))
        elif out.get("dist_to_goal_m") is not None:
            direct_dist = float(out["dist_to_goal_m"])

        pts_local: tuple[tuple[float, float], ...] = ()
        goal_local: tuple[float, float] | None = None
        rem_path_m: float | None = (
            float(out["remaining_m"]) if out.get("remaining_m") is not None else direct_dist
        )
        lookahead_err: float | None = (
            float(out["lookahead_err_rad"]) if out.get("lookahead_err_rad") is not None else goal_err_rad
        )
        turning_in_place = bool(out.get("state") == "turning" or getattr(follower, "_turning_in_place", False))
        path_id = int(getattr(follower, "path_id", 0) or 0)

        if follower is not None and pose_xy is not None and pose_th is not None:
            chase_fn = getattr(follower, "ardy_chase_snapshot", None)
            if callable(chase_fn):
                try:
                    csnap = chase_fn(pose_xy, pose_th, horizon_m=3.6)
                    pts_local = tuple(csnap.get("points_local") or ())
                    gl = csnap.get("goal_local")
                    if isinstance(gl, (list, tuple)) and len(gl) >= 2:
                        goal_local = (float(gl[0]), float(gl[1]))
                    if csnap.get("remaining_m") is not None:
                        rem_path_m = float(csnap["remaining_m"])
                    if lookahead_err is None and csnap.get("lookahead_err_rad") is not None:
                        lookahead_err = float(csnap["lookahead_err_rad"])
                    turning_in_place = turning_in_place or bool(csnap.get("turning_in_place"))
                except Exception:
                    pass

        in_goal_tol = bool(
            out.get("state") in ("arriving", "arrived")
            or (direct_dist is not None and direct_dist <= goal_tol_m)
        )
        avoid_bias = float(getattr(self, "_avoid_bias_ema", 0.0) or 0.0)

        # 分离“可用的追目标路点”与“仍有效的停距约束”
        wp_block: str | None = None
        if follower is None or len(pts_local) < 2:
            wp_block = "no_path_points"
        elif self._avoid_stopped or near_eff:
            wp_block = "avoid_stopped"
        elif abs(avoid_bias) >= 0.45:
            wp_block = "avoid_bias_high"
        elif str(out.get("state") or "") != "following":
            wp_block = f"state:{out.get('state')}"
        elif step_info.get("avoid_pivot") or step_info.get("bump_barrier_added") or step_info.get("avoid_clear"):
            wp_block = "local_avoid_override"
        elif turning_in_place:
            wp_block = "turning_in_place"
        elif rem_path_m is not None and rem_path_m < 0.25:
            wp_block = "within_min_chase_dist"
        path_waypoints_usable = (wp_block is None)

        # 剩余 0.325 m 等近终点且路点被门控（如避障偏置 >= 0.45）时，显式验证短路径安全性
        short_step_allowed = False
        short_step_block: str | None = None
        dist_for_short = direct_dist if direct_dist is not None else rem_path_m
        if (
            not path_waypoints_usable
            and not in_goal_tol
            and not near_eff
            and not steep_drop
            and not turning_in_place
            and pose_xy is not None
            and goal_xy_m is not None
            and dist_for_short is not None
            and goal_tol_m < dist_for_short <= 0.65
        ):
            if lookahead_err is not None and abs(lookahead_err) > math.radians(35.0):
                short_step_block = "short_step_heading_unaligned"
            elif float(clr[0]) < max(float(c.stop_ahead_m), dist_for_short + 0.15):
                short_step_block = "short_step_clearance_insufficient"
            else:
                with self._nav_lock:
                    verify_fn = getattr(self.session, "verify_short_path", None)
                    if callable(verify_fn):
                        short_step_allowed, short_step_block = verify_fn(pose_xy, goal_xy_m)
                    else:
                        short_step_block = "short_path_verifier_unavailable"
        elif not path_waypoints_usable:
            short_step_block = wp_block

        vrc_fwd_max = VRC_DEFAULT_FWD_MAX_MPS
        if callable(self._vrc_fwd_max_mps_fn):
            try:
                vrc_fwd_max = float(self._vrc_fwd_max_mps_fn())
            except Exception:
                vrc_fwd_max = VRC_DEFAULT_FWD_MAX_MPS
        if map_speed_cap_mps is not None:
            forward_axis = min(forward_axis, vrc_speed_mps_to_axis(map_speed_cap_mps, vrc_fwd_max))
        desired_speed = vrc_axis_to_speed_mps(forward_axis, vrc_fwd_max)
        dc = float(clr[0]) if len(clr) > 0 else 9.9
        stop_reason: str | None = None
        if not self.running:
            stop_reason = "not_running"
        elif not self.drive_enabled:
            stop_reason = "drive_disabled"
        elif self._drive_block:
            stop_reason = f"drive_block:{self._drive_block}"
        elif falling:
            stop_reason = "falling"
        elif steep_drop:
            stop_reason = "steep_drop"
        elif pose_stale:
            stop_reason = "pose_stale"
        elif stereo_stale:
            stop_reason = "stereo_stale"
        elif near_eff or near_raw:
            stop_reason = "near_obstacle"
        elif math.isfinite(dc) and dc < 0.65:
            stop_reason = "narrow_front"

        return NavLocomotionSnapshot(
            snapshot_at_s=float(tick),
            valid_until_s=float(tick) + NAV_INTENT_TTL_S,
            running=bool(self.running),
            goal_id=int(goal_id),
            goal_kind=str(goal_kind),
            path_id=path_id,
            mode=str(mode),
            state=str(out.get("state") or "idle"),
            reason="avoid_pivot" if step_info.get("avoid_pivot") else str(out.get("reason") or ""),
            goal_xy_m=None if goal_xy_m is None else (float(goal_xy_m[0]), float(goal_xy_m[1])),
            points_local=pts_local,
            goal_local=goal_local,
            remaining_path_m=rem_path_m,
            direct_goal_dist_m=direct_dist,
            desired_forward_axis=float(forward_axis),
            desired_speed_mps=float(desired_speed),
            map_speed_cap_mps=map_speed_cap_mps,
            lookahead_err_rad=lookahead_err,
            requested_turn_rate_rps=float(out.get("turn_rate") or 0.0),
            avoid_turn_rate_rps=float(turn_rate_rps),
            avoid_bias_ema=avoid_bias,
            clearance_m=(
                float(clr[0]) if len(clr) > 0 else 9.9,
                float(clr[1]) if len(clr) > 1 else 9.9,
                float(clr[2]) if len(clr) > 2 else 9.9,
            ),
            near_obstacle=bool(near_eff or near_raw),
            steep_drop=bool(steep_drop),
            falling=falling,
            drive_enabled=bool(self.drive_enabled),
            drive_block=self._drive_block,
            # 最终前进轴可能已被碰壁检测清零。不能凭旧的 following 状态或在播步态恢复平移。
            translation_allowed=(
                stop_reason is None and not turning_in_place and not in_goal_tol
                and out.get("state") == "following" and forward_axis > 0.0
            ),
            stop_reason=stop_reason,
            pose_xy_m=pose_xy,
            pose_theta_rad=pose_th,
            pose_at_s=None if pose_at is None else float(pose_at),
            pose_stale=pose_stale,
            stereo_stale=stereo_stale,
            map_yaw_rev=map_yaw_rev,
            map_shift_rev=map_shift_rev,
            odometry_m=float(self.dr.dist_m),
            grounded=grounded,
            airborne=airborne,
            in_goal_tol=in_goal_tol,
            goal_tol_m=goal_tol_m,
            turning_in_place=turning_in_place,
            path_waypoints_usable=path_waypoints_usable,
            path_waypoints_block_reason=wp_block,
            short_step_allowed=short_step_allowed,
            short_step_block_reason=short_step_block,
        )

    def locomotion_snapshot(self) -> NavLocomotionSnapshot | None:
        """读取最新 10 Hz 导航运动快照，并用 50 Hz 轻量安全态叠加即时覆盖近障/陡降/过期标记。"""
        with self._state_lock:
            snap = self._locomotion_snapshot
        if snap is None:
            return None
        safety = self.motion_safety_snapshot()
        if (
            not safety["running"] or safety["goal_id"] != snap.goal_id
            or safety["goal_kind"] != snap.goal_kind
        ):
            # 新目标还没有自己的路径快照，不能把旧路点和旧转向重新标成新目标。
            return None
        near_now = bool(snap.near_obstacle or safety["near_obstacle"])
        drop_now = bool(snap.steep_drop or safety["steep_drop"])
        fall_now = bool(snap.falling or safety["falling"])
        # 绝不把新版 map_yaw_rev 与旧版 pose_theta_rad 错配叠加：若期间发生地图基准跳变，
        # 保留 snap.map_yaw_rev 与其配对位姿，同时把 pose_stale 置位暂停平移与转向推进，
        # 等待下一拍 10 Hz 快照以原子配对的新 (pose_theta_rad, map_yaw_rev) 刷新。
        yaw_rev_changed = int(safety["map_yaw_rev"]) != snap.map_yaw_rev
        # 高频安全态可以撤销旧快照，恢复推进须等导航重算出有效的路径和转向。
        pose_stale_now = bool(snap.pose_stale or safety["pose_stale"] or yaw_rev_changed)
        stereo_stale_now = bool(snap.stereo_stale or safety["stereo_stale"])
        eff_drive_block = safety["drive_block"]
        if not eff_drive_block and safety.get("dashboard_visible"):
            eff_drive_block = "dashboard_visible"
        trans_ok = bool(
            snap.translation_allowed and safety["translation_allowed"]
            and not pose_stale_now and not stereo_stale_now
        )
        if yaw_rev_changed:
            stop_r: str | None = "map_yaw_reoriented"
        else:
            stop_r = safety["stop_reason"] if not safety["translation_allowed"] else snap.stop_reason
        return replace(
            snap,
            running=bool(safety["running"]),
            near_obstacle=near_now,
            steep_drop=drop_now,
            falling=fall_now,
            pose_stale=pose_stale_now,
            stereo_stale=stereo_stale_now,
            clearance_m=safety["clearance_m"],
            drive_enabled=bool(safety["drive_enabled"]),
            drive_block=eff_drive_block,
            grounded=safety["grounded"],
            airborne=bool(safety["airborne"]),
            map_yaw_rev=snap.map_yaw_rev,
            map_shift_rev=int(safety.get("map_shift_rev", snap.map_shift_rev)),
            odometry_m=float(safety["odometry_m"]) if safety.get("odometry_m") is not None else snap.odometry_m,
            translation_allowed=trans_ok,
            stop_reason=stop_r,
        )

    def confirm_goal_arrived(
        self,
        goal_id: int,
        *,
        first_tol_to_settled_m: float | None = None,
        first_tol_odometry_m: float | None = None,
        first_tol_map_correction_m: float | None = None,
    ) -> bool:
        """两阶段到达确认停稳后清空目标并发一次 arrived 事件。"""
        with self._nav_lock:
            if goal_id <= 0 or goal_id != self._nav_goal_id:
                return False
            if self._goal_event_emitted_id == goal_id:
                return False
            self._goal_event_emitted_id = goal_id
            est = self._est()
            cur_xy = est.get("xy") if est.get("state") == "localized" else None
            confirm_fn = getattr(self.session, "confirm_arrival", None)
            if callable(confirm_fn):
                confirm_fn()
            else:
                self.session.cancel()
            self._nav_goal_id = 0
            self._nav_goal_kind = "idle"
            self._last_emitted_blocked = None
            self._last_step = {
                "state": "arrived",
                "reason": "goal_settled",
                "forward": 0.0,
                "turn_rate": 0.0,
                "first_tol_to_settled_m": first_tol_to_settled_m,
                "first_tol_odometry_m": first_tol_odometry_m,
                "first_tol_map_correction_m": first_tol_map_correction_m,
            }
        with self._state_lock:
            self._locomotion_snapshot = None
        self._emit_nav_event("arrived", {
            "reason": "goal_settled",
            "xy_m": None if cur_xy is None else [round(float(cur_xy[0]), 2), round(float(cur_xy[1]), 2)],
            "first_tol_to_settled_m": first_tol_to_settled_m,
            "first_tol_odometry_m": first_tol_odometry_m,
            "first_tol_map_correction_m": first_tol_map_correction_m,
        })
        return True

    def abort_goal_unconfirmed(self, goal_id: int, reason: str) -> bool:
        """到达确认超时或反馈缺失：保持停止、清目标并报告 arrival_unconfirmed（不发 arrived）。"""
        with self._nav_lock:
            if goal_id <= 0 or goal_id != self._nav_goal_id:
                return False
            if self._goal_event_emitted_id == goal_id:
                return False
            self._goal_event_emitted_id = goal_id
            abort_fn = getattr(self.session, "abort_unconfirmed_arrival", None)
            if callable(abort_fn):
                abort_fn()
            else:
                self.session.cancel()
            self._nav_goal_id = 0
            self._nav_goal_kind = "idle"
            self._last_step = {
                "state": "arrival_unconfirmed",
                "reason": str(reason or "settle_timeout"),
                "forward": 0.0,
                "turn_rate": 0.0,
            }
        with self._state_lock:
            self._locomotion_snapshot = None
        self._halt(soft=False)
        self._emit_nav_event("arrival_unconfirmed", {"reason": str(reason or "settle_timeout")})
        return True

    def report_turn_no_progress(
        self,
        goal_id: int,
        diagnostic: Mapping[str, Any] | None = None,
    ) -> bool:
        """原地转向超过 1.45 s 无实质进展：撤销平移与转向、停止本次尝试并报一次 turn_no_progress。"""
        with self._nav_lock:
            if goal_id <= 0 or goal_id != self._nav_goal_id:
                return False
            if self._goal_event_emitted_id == goal_id:
                return False
            self._goal_event_emitted_id = goal_id
            self.session.cancel()
            self._nav_goal_id = 0
            self._nav_goal_kind = "idle"
            self._last_step = {
                "state": "stopped",
                "reason": "turn_no_progress",
                "forward": 0.0,
                "turn_rate": 0.0,
            }
        with self._state_lock:
            self._locomotion_snapshot = None
        self._halt(soft=False)
        payload = {"reason": "turn_no_progress"}
        if isinstance(diagnostic, Mapping):
            payload.update(dict(diagnostic))
        self._emit_nav_event("turn_no_progress", payload)
        return True

    def request_short_path_revalidation(self, goal_id: int) -> bool:
        """离开容差时请求先重新验证短路径，避免反复盲目补步。"""
        with self._nav_lock:
            if goal_id <= 0 or goal_id != self._nav_goal_id or self.session.mode != "goto":
                return False
            self.session._arriving = False
            self.session.follower = None
            self.session._awaiting = True
        self._request_map_update()
        return True

    def _rate_summary(self) -> dict[str, Any]:
        """实测频率 —— 与配置值**并排**报，缺口自己会说话。

        `stereo_hz` 低于 `stereo_hz_target` 时**先看 `stereo_ticks`**：

        * ≈ 整数 ⇒ 门撞在**量化台阶**上（门按位姿 tick 推进，0.1 s 只能等到第 2 个 tick）
          —— 这时调 `stereo_period_s` 没用，要先把位姿循环喂饱；
        * 明显非整数 ⇒ 才真的是 SGBM 算不过来。

        2026-10-18 实测 223033：pose 15.87 Hz（目标 20）、stereo 7.94 Hz（目标 10）、
        `stereo_ticks = 2.00`，关键帧全程平均 1.86 Hz。**该症状已于 2026-10-24 根治**：
        根因是 Windows 定时器 —— `Event.wait` 被量化到 15.625 ms tick、`time.monotonic`
        本身就是 `GetTickCount64()`（读数台阶 16 ms），叠加后 50 ms 的周期实测 62 ms。
        改用 `backend/pacing.py` 的 Pacer（perf_counter + sleep + 自旋）与 Gate（绝对累加）后，
        真机 SteamVR 实测 pose 20.00 Hz / stereo 10.00 Hz。⇒ **`stereo_ticks` 若再出现
        非整数且远低于 target，先看 `pacer` 里的 `late_p99_ms` / `skipped_total`。**
        """
        pose_gap = self._rate_pose.gap_p50_s()
        stereo_gap = self._rate_stereo.gap_p50_s()
        return {
            "pose_hz": _rnd(self._rate_pose.hz(), 2),
            "pose_hz_target": self.cfg.pose_hz,
            "pose_gap_p50_s": _rnd(pose_gap, 4),
            "stereo_hz": _rnd(self._rate_stereo.hz(), 2),
            "stereo_hz_target": _rnd(1.0 / self.cfg.stereo_period_s, 2),
            "stereo_gap_p50_s": _rnd(stereo_gap, 4),
            "stereo_ticks": (_rnd(stereo_gap / pose_gap, 2)
                             if pose_gap and stereo_gap else None),
            # 节拍器自报的实测（perf_counter 域，不受 15.6 ms 量化污染）：
            # late_p99_ms = 抖动、skipped_total = 掉拍、spin_frac = 真正自旋的比例。
            # 这三个是「声明 vs 实测」里实测的那一半，别只信上面 RateMeter 的 hz。
            "pacer": dict(self._pacer_telemetry),
            # 关键帧不是周期量（位移/转角/时长三选一触发），所以它没有 target。
            # 它会随走路速度在「卡在 stereo 台阶上」和「原地 3 s 补一帧」之间摆。
            "keyframe_hz": _rnd(self._rate_kf.hz(), 2),
            "stereo_drops": dict(self._stereo_drops),
            "keyframe_gap_p50_s": _rnd(self._rate_kf.gap_p50_s(), 4),
            "samples": {"pose": self._rate_pose.samples(),
                        "stereo": self._rate_stereo.samples(),
                        "keyframe": self._rate_kf.samples()},
        }

    def status(self) -> dict[str, Any]:
        est = self._est()
        with self._state_lock:
            near, near_pts, stereo_at = self._near, self._near_pts, self._stereo_at
            near_diag = list(self._near_obstacle_diag)
            near_pivot_pending = bool(near and self._near_defer_pivot)
            errors, info, stereo_ms = list(self._errors), self._sensor_info, self._stereo_ms
            baseline_check = self._baseline_check
            loop_status, last_loop = self._loop_status, self._last_loop
            yaw_jumps = list(self._yaw_jumps)
            stereo_none_streak = self._stereo_none_streak
            stereo_rebuilds = self._stereo_rebuilds
            align_out, align_thread = self._align_out, self._align_thread
        with self._nav_lock:
            goal = self.session.goal_xy()
            last = dict(self.session.last)
            mode = self.session.mode
            last_step = dict(self._last_step)
            obs, latency = self._map_observation, self._map_publish_latency_s
        cam_h = self._cam_h
        loop = None if loop_status is None else {**loop_status, "last": last_loop}
        now = self._clock()
        return {
            "running": self.running,
            "mode": mode,
            # 高度分带（旁路产物，不进导航）：obst_top_m 之上的几何量。044153 实测 28.7% 的
            # 双目点落在那儿，此前被整段丢弃——多层建筑/天桥/天花板对地面层是不可见的。
            "height_bands": self._band_summary(),
            # 回环只修平移（朝向来自 HMD），修正发生在关键帧上；关掉时地图与位姿共用一条漂移链。
            "pose_source": "dead_reckoning" if self.loops is None else "dead_reckoning+loop_closure",
            "loop_closure": loop,
            "frame": "nav_map_xy_world_m",
            "pose": None if est.get("state") != "localized" else {
                "xy_m": [round(v, 3) for v in est["xy"]], "theta_rad": round(est["theta"], 4),
                "sigma_m": est["sigma_m"]},
            "pose_state": est.get("state"),
            "hmd_yaw_jumps": yaw_jumps,
            "odometry_distance_m": round(self.dr.dist_m, 2),
            "osc_samples": self.dr.samples,
            # 朝向取样的现场读数：segments 应随路程持续增长；fallbacks 只在启动头几帧、
            # 位姿长空档里出现。segments 恒为 0 = 取样器没接上（dr_heading_midpoint 被关或历史没喂）。
            "dr_heading": {"midpoint": bool(self.cfg.dr_heading_midpoint),
                            "segments": self.dr.heading_segments,
                            "fallbacks": self.dr.heading_fallbacks,
                            "track_span_s": round(self.heading_track.span_s(), 2)},
            # 静默封顶的现场证据：丢包丢掉"停下"那个 0 包时，位姿不再被最后一个速度带着跑。
            # dropped_m 是**没算进** odometry_distance_m 的那部分，不是误差条。
            "odometry_holdout": {
                "zoh_max_s": self.cfg.osc_zoh_max_s,
                "zoh_fade_s": self.cfg.osc_zoh_fade_s,
                "last_sample_age_s": (None if self.dr.last_sample_at is None
                                      else round(max(0.0, now - self.dr.last_sample_at), 2)),
                # 本会话最长"两端都非零"的静默段：与 zoh_max_s 对照看，逼近它就说明该调大。
                "max_legit_gap_s": round(self.dr.max_legit_gap_s, 2),
                "dropped_s": round(self.dr.holdout_s, 1),
                "dropped_m": round(self.dr.holdout_m, 2),
                # 当前这一拍位姿**不可信**吗（静默超上限 **且** 最后速度非零）。
                # ⚠️ 只看静默时长是错的：本场实测 35 个「超上限」全是玩家真静止（速度 0.000），
                # ZOH 保持位姿恰恰正确；按「在动却被冻住」重判是 0 个。见 _pose_trust。
                "pose_frozen": (self._pose_trust(now)[1] if self.dr.last_sample_at is not None
                                else False),
                # 本次会话里被标 frozen 的关键帧数。它们挂在一个「本该继续走」的静止位姿上，
                # 建图该丢；但它仍是真实画面，所以只计数、不删。
                "frozen_keyframes": self._kf_frozen,
            },
            "goal_xy_m": None if goal is None else [round(goal[0], 3), round(goal[1], 3)],
            "keyframes": self._keyframes,
            # 原地补帧（点云替换上一帧）与快转推迟的次数；地图里有点云的关键帧 = keyframes − refreshed。
            "keyframes_refreshed": self._kf_refreshed,
            # 位置去重后的关键帧数，以及由此得到的重复率。**长停顿的会话会很高**（实测
            # 045615 有 41.5%），而它同时是离线拟合的权重要紧事与位姿图 σ 的要紧事
            # ⇒ 不做成事后翻盘才能发现的量。reason 让"为什么高"当场可读。
            "keyframes_unique": self._kf_unique,
            "keyframes_duplicate_frac": (round(1.0 - self._kf_unique / self._keyframes, 4)
                                          if self._keyframes else None),
            "keyframe_dedup_reason": (
                None if self._keyframes < 2 else
                "ok" if self._kf_unique >= 0.98 * self._keyframes else
                "standing_still_refresh" if self._kf_refreshed >= 0.1 * (self._keyframes - self._kf_unique)
                else "refresh_and_repeat"),
            "keyframes_deferred": 0 if self._kf_policy is None else self._kf_policy.deferred,
            "kf_airborne_skipped": int(self._kf_airborne_skipped),
            "kf_extreme_pose_skipped": int(self._kf_extreme_pose_skipped),
            "extreme_pose_reason": self._extreme_pose_reason,
            "kf_lr_mismatch_skipped": int(self._kf_lr_mismatch_skipped),
            "kf_frozen_frame_skipped": int(self._kf_frozen_frame_skipped),
            "kf_dashboard_skipped": int(self._kf_dashboard_skipped),
            "dashboard_visible": bool(self._dashboard_visible),
            "dashboard_auto_close": self.dashboard_auto_close.status(),
            "kf_fast_turn": int(self._kf_fast_turn),
            "map_updates": self._map_updates,
            # 节流自适应（2026-10-29）：跳过节流的次数，与上一轮看到的积压帧数。
            # skips 含导航主动提速，积压需结合 backlog 与实际发布延迟判读。
            "map_throttle_skips": self._map_throttle_skips,
            "map_backlog_seen": self._map_backlog_seen,
            "map_freshness": {
                "adaptive": bool(self.cfg.map_adaptive_refresh),
                "accelerated_updates": self._map_accelerated,
                "keyframe": None if obs is None else obs.kf,
                "age_s": None if obs is None else _rnd(max(0.0, now - obs.at_s)),
                "travel_m": None if obs is None else _rnd(max(0.0, self.dr.dist_m - obs.dist_m)),
                "publish_latency_ms": None if latency is None else _rnd(latency * 1000.0, 1),
            },
            "map_update_ms": None if self._map_ms is None else round(self._map_ms, 1),
            # 分段：哪一段吃掉了 map_update_ms。空字典 = 还没建过图。
            "map_segments_ms": {k: round(v, 1) for k, v in self._map_segments.items()},
            "stereo_ms": None if stereo_ms is None else round(stereo_ms, 1),
            "stereo_stages": self._stage_summary(),
            "stereo_backend": self.stereo_backend_status(),
            "stereo_age_s": None if stereo_at is None else round(now - stereo_at, 2),
            "stereo_none_streak": int(stereo_none_streak),
            "stereo_rebuilds": int(stereo_rebuilds),
            "ft_used": int(self._ft_used),
            "ft_fallback": int(self._ft_fallback),
            "rates": self._rate_summary(),
            # cam_h 是**追踪米**（双目单位），而 status 的对外契约是导航系世界米（见模块
            # docstring）。两个口径都给出、键名自带单位，避免"读到 1.7 就当成世界米"——
            # 那正是 C9 六个 cam_h 值的来源（1.73 追踪米 ≡ 1.306 世界米）。
            "camera_height_m": round(cam_h * self.cfg.world_scale, 3),
            "camera_height_track_m": round(cam_h, 3),
            "near_obstacle": {"stop": near, "points": near_pts, "ahead_m": self.cfg.stop_ahead_m},
            "near_obstacle_diag": near_diag,
            "near_pivot_pending": near_pivot_pending,
            "self_hand_cull": {
                "enabled": bool(self.cfg.self_hand_cull),
                "last_culled_pts": int(self._self_hand_culled_pts),
                "culled_frames": int(self._self_hand_culled_frames),
                "capsules": int(self._self_hand_capsules_n),
                "self_occlusion_filtered_frames": int(self._self_occlusion_filtered_frames),
            },
            "drive_block": self._drive_block,
            "falling": bool(self._fall_active),
            "airborne_events": list(self._airborne_events),
            "recovering": bool(self._recovering),
            "pose_reason": None if est.get("state") == "localized" else est.get("reason"),
            "map_yaw_offset_deg": round(math.degrees(float(self._map_yaw_offset_rad)), 2),
            "map_yaw_rev": int(self._map_yaw_rev),
            "map_shift_rev": int(self._map_shift_rev),
            "goal_id": int(self._nav_goal_id),
            "goal_kind": str(self._nav_goal_kind),
            "respawn_count": int(self._respawn_count),
            "respawn": dict(self._last_respawn) if self._last_respawn is not None else None,
            "fall_hazards": int(self._fall_hazards_count),
            "last_step": last_step,
            "last_plan": last,
            "sensors": info,
            "baseline_check": baseline_check,
            "world_scale": self.cfg.world_scale,
            "avatar_scale": self._avatar_scale_status(),
            "errors": errors,
            "uptime_s": None if self._started_at is None else round(now - self._started_at, 1),
            "recording": None if self.recorder is None else self.recorder.status(),
            "memory": self._mem.status() if self._mem is not None else {"active": False, "reason": self._mem_reason},
            "xsession": (xs_ref.status() if (xs_ref := self._xs) is not None else {"active": False, "reason": self._xs_reason}),
            # 世界先验消费（P0.3b）：state = ok / gauge_*（质量闸）/ no_prior / ...；applied = 最近一次
            # 叠进栅格的格数（in_crop / applied_free / applied_occ / blocked_walked）。
            "prior": (self._prior.status() if self._prior is not None else
                      {"enabled": bool(self.cfg.prior.enabled),
                       "state": "no_xsession" if self._xs is None else "not_started"}),
            "semantic": self.semantic_status(),
            "mirror_guard": {
                "active_mirrors": len(self._mirror_planes_snap),
                "points_clipped": int(self._mirror_pts_clipped),
                "kf_feats_suppressed": int(self._mirror_kf_feats_suppressed),
                "grid_wall_cells": int(self._mirror_wall_cells),
                "grid_erased_cells": int(self._mirror_erased_cells),
            },
            "event_seq": self.event_seq(),
            "find_goal": (
                {k: v for k, v in self._find_goal.items() if k != "started_at"}
                if isinstance(self._find_goal, dict) else None
            ),
            "follow_goal": (
                {k: v for k, v in self._follow_goal.items() if k not in ("started_at", "last_seen_at", "last_goal_at")}
                if isinstance(self._follow_goal, dict) else None
            ),
            # P0.3b 会话末自动采纳：None=还没跑到，running=后台线程在算，其余为结果/跳过原因
            "xsession_align": ({"state": "running"} if align_out is None and align_thread is not None
                               and align_thread.is_alive() else
                               (align_out if align_out is not None
                                else {"state": "pending"})),
        }

    def grid_png(self) -> str | None:
        view = self.grid_view()
        return None if view is None else view["png_base64"]

    # ---- 覆盖可视化（纯显示）----
    def _update_coverage(self, res: dict[str, Any]) -> None:
        """建图线程内（apply 之后、_nav_lock 之外）算覆盖伴生快照：粗格分类 + 走过 hull + 诚实指标。

        分类规则（粗格，0.30 m 追踪格）：occ=黑（障碍叠加）；hull 内 total==0 = 信息洞·未观测（亮紫红）；
        total>0 且 near==0 = 信息洞·只远看（橙）；0<near<cov_sparse_pts = 融合洞提示（黄）；
        near≥cov_sparse_pts = 高质量（绿）；hull 外未观测 = 深灰（不算洞，不把没走过的世界报成欠账）。
        纯显示：这里出任何异常只记进快照，不许拖垮建图线程。"""
        t0 = time.perf_counter()
        try:
            cc = self.mapper.coverage_counts()
            ng = res["ng"]
            if cc is None:
                return
            c = self.cfg
            g = ng.grid                       # 行 0 = +y 最大（显示布局）
            h, w = g.shape
            m = ng.meta
            res_m, s = m.resolution_m, m.world_scale
            f = max(1, int(round(c.cov_coarse_m / res_m)))
            Hc, Wc = -(-h // f), -(-w // f)
            # 累加器布局 → 主格布局窗口裁剪（与 rasterize 同一套对齐；主格行 0 = min y）。
            near = np.zeros((h, w))
            far = np.zeros((h, w))
            (x0, y0), (Ha, Wa) = cc["lo"], cc["near"].shape
            lx, ly = int(round(m.origin_xy_m[0] / res_m)), int(round(m.origin_xy_m[1] / res_m))
            ox0, oy0 = max(lx, x0), max(ly, y0)
            ox1, oy1 = min(lx + w, x0 + Wa), min(ly + h, y0 + Ha)
            if ox1 > ox0 and oy1 > oy0:
                near[oy0 - ly:oy1 - ly, ox0 - lx:ox1 - lx] = cc["near"][oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]
                far[oy0 - ly:oy1 - ly, ox0 - lx:ox1 - lx] = cc["far"][oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0]

            def pool(a: np.ndarray) -> np.ndarray:
                # 细格 → 粗格求和池化（观测是加性量）；补零到 f 的倍数。
                pad_h, pad_w = Hc * f - h, Wc * f - w
                if pad_h or pad_w:
                    a = np.pad(a, ((0, pad_h), (0, pad_w)))
                return a.reshape(Hc, f, Wc, f).sum(axis=(1, 3))

            # 转到显示布局（行 0 = +y 最大），与 g 一致。
            near_c, far_c = pool(near)[::-1], pool(far)[::-1]
            occ_c = pool((g[::-1] == OCC).astype(np.float64))[::-1] > 0.5
            # hull = 走过折线（OSC 门控，walked() 按 _ver 缓存）按 cov_hull_m 半径膨胀的粗格掩码。
            cw = c.cov_coarse_m * s           # 粗格世界米
            ox, oy = m.origin_xy_m[0], m.origin_xy_m[1]
            cov_polys: list[np.ndarray] = []
            for poly in self.mapper.walked():
                p = np.asarray(poly, float)
                if p.ndim != 2 or len(p) < 2 or p.shape[1] < 2:
                    continue
                cols = np.floor((p[:, 0] / s - ox) / c.cov_coarse_m).astype(np.int32)
                rows = (Hc - 1 - np.floor((p[:, 1] / s - oy) / c.cov_coarse_m).astype(np.int32))
                cov_polys.append(np.column_stack((cols, rows)).reshape(-1, 1, 2))
            hull = np.zeros((Hc, Wc), np.uint8)
            thick = max(1, int(round(2 * c.cov_hull_m / cw)))
            if cov_polys:
                cv2.polylines(hull, cov_polys, False, 1, thick)
            hullb = hull > 0
            total_c = near_c + far_c
            cls = np.zeros((Hc, Wc), np.uint8)
            cls[total_c > 0] = 1                                  # 只远看
            cls[(near_c > 0) & (near_c < c.cov_sparse_pts)] = 2   # 近看但稀
            cls[near_c >= c.cov_sparse_pts] = 3                   # 高质量
            cls[(total_c == 0) & hullb] = 4                       # 信息洞·未观测
            hull_cells = int(hullb.sum())
            observed_cells = int((hullb & (total_c > 0)).sum())
            coverage_ratio = observed_cells / hull_cells if hull_cells else 0.0
            near_ratio = float((hullb & (near_c > 0)).sum()) / hull_cells if hull_cells else 0.0
            # frontier 边界（细格、模式无关）：观测 free 紧挨 unknown。
            touch = cv2.dilate((g == UNK).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            frontier_cells = int(((g == FREE) & touch).sum())
            self._cov_hist.append({
                "t_s": round(self._clock() - (self._started_at if self._started_at is not None else self._clock()), 1),
                "coverage_ratio": round(coverage_ratio, 3), "near_ratio": round(near_ratio, 3),
                "frontier_cells": frontier_cells})
            img = np.full((Hc, Wc, 3), 60, np.uint8)              # hull 外未观测 = 深灰
            for v, col in ((1, (0, 140, 255)), (2, (0, 215, 255)), (3, (60, 180, 75)), (4, (255, 0, 255))):
                img[cls == v] = col
            img[occ_c] = (0, 0, 0)
            # 走过中心线（浅蓝）+ 当前位姿（红）+ 目标（绿），与 grid_view 同色约定。
            if cov_polys:
                cv2.polylines(img, cov_polys, False, (255, 190, 120), 1)
            est = self._est()
            if est.get("state") == "localized":
                cc_r, cc_c = self._world_to_cov_cell(est["xy"], m, c.cov_coarse_m, Hc)
                cv2.circle(img, (cc_c, cc_r), 2, (0, 0, 255), -1)
            goal = self.session.goal_xy()
            if goal is not None:
                gg_r, gg_c = self._world_to_cov_cell(goal, m, c.cov_coarse_m, Hc)
                cv2.circle(img, (gg_c, gg_r), 2, (0, 200, 0), -1)
            self._cov = {
                "available": True, "seq": self._map_updates,
                "metrics": {
                    "hull_cells": hull_cells, "observed_cells": observed_cells,
                    "coverage_ratio": round(coverage_ratio, 3), "near_ratio": round(near_ratio, 3),
                    "hull_m2": round(hull_cells * cw * cw, 1), "observed_m2": round(observed_cells * cw * cw, 1),
                    "hole_cells": int((hullb & (total_c == 0)).sum()),
                    "far_only_cells": int((hullb & (total_c > 0) & (near_c == 0)).sum()),
                    "frontier_cells": frontier_cells,
                    "frontier_goals": res["info"].get("frontiers"),
                    "keyframes": self._keyframes, "map_updates": self._map_updates,
                    "near_m": float(cc["cov_near_m"]), "coarse_m": float(c.cov_coarse_m),
                    "cov_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
                "grid": {"rows": int(Hc), "cols": int(Wc),
                         "origin_xy_track_m": [float(m.origin_xy_m[0]), float(m.origin_xy_m[1])],
                         "resolution_track_m": float(c.cov_coarse_m), "world_scale": float(s),
                         "frame": "nav_map_xy_world_m"},
                "trend": list(self._cov_hist),
                "img": img}
        except Exception as exc:  # noqa: BLE001 - 显示功能不出现在建图线程的错误里
            self._cov = {"available": False, "seq": self._map_updates,
                         "error": f"{type(exc).__name__}: {exc}"}

    @staticmethod
    def _world_to_cov_cell(xy_world: Sequence[float], meta: Any, coarse_m: float,
                           rows: int) -> tuple[int, int]:
        x = xy_world[0] / meta.world_scale - meta.origin_xy_m[0]
        y = xy_world[1] / meta.world_scale - meta.origin_xy_m[1]
        return rows - 1 - int(math.floor(y / coarse_m)), int(math.floor(x / coarse_m))

    def _snapshot_height_layers(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """建图线程内（compute 之后、_nav_lock 之外）构建不可变高度分带/表面层快照。

        HTTP 侧（``status`` / ``grid_view``）仅读发布后的快照引用，绝不碰活 ``mapper``。
        """
        mcfg = getattr(self.mapper, "cfg", None)
        if not getattr(mcfg, "hi_bands", False):
            return None, None
        obst_top_m = float(mcfg.obst_top_m)
        hi_band_top_m = float(mcfg.hi_band_top_m)
        bc = self.mapper.band_counts()
        edges: tuple[float, ...] = ()
        band_snap: dict[str, Any] | None = None
        if bc is not None:
            edges = tuple(float(v) for v in bc["edges_m"])
            bands: dict[str, dict[str, int]] = {}
            for name in ("below", "lo", "mid", "hi"):
                a = bc[name]
                bands[name] = {"cells": int((a > 0.5).sum()), "points": int(a.sum())}
            band_snap = {
                "edges_m": list(edges),
                "res_m": float(bc["res_m"]),
                "bands": bands,
                "obst_top_m": obst_top_m,
            }
        surface_entry: dict[str, np.ndarray] | None = None
        sc_fn = getattr(self.mapper, "surface_counts", None)
        cut_fn = getattr(self.mapper, "_cut_acc", None)
        if callable(sc_fn) and callable(cut_fn):
            sc = sc_fn()
            if sc is not None:
                # 仅裁 n / sum_h 并算 mean_h，跳过 surface_grid 多余的 sum_h2 与 sd_h sqrt 及额外拷贝。
                n = cut_fn(sc["n"])
                sum_h = cut_fn(sc["sum_h"])
                nz = n > 0.5
                mean_h = np.where(nz, sum_h / np.where(nz, n, 1.0), np.nan)
                mean_h.setflags(write=False)
                n.setflags(write=False)
                surface_entry = {"mean_h": mean_h, "n": n}
        else:
            sg = self.mapper.surface_grid()
            if sg is not None:
                mean_h = np.array(sg["mean_h"], copy=True)
                n = np.array(sg["n"], copy=True)
                mean_h.setflags(write=False)
                n.setflags(write=False)
                surface_entry = {"mean_h": mean_h, "n": n}
        bg = self.mapper.band_grid()
        bands_arr: np.ndarray | None = None
        if bg is not None:
            if isinstance(bg, np.ndarray):
                bands_arr = bg if (bg.base is None and bg.flags.writeable) else bg.copy()
            else:
                bands_arr = np.stack(bg)
            bands_arr.setflags(write=False)
        layer_snap = {
            "surface": surface_entry,
            "bands": bands_arr,
            "edges_m": edges,
            "hi_band_top_m": hi_band_top_m,
            "obst_top_m": obst_top_m,
        }
        return band_snap, layer_snap

    def _band_summary(self) -> dict[str, Any] | None:
        """高度分带的**摘要**（仅读建图线程发布的快照，不碰活 ``mapper``）。

        只报"每条带有多少个格见过东西、总共多少点"——不替上层下"这是障碍还是楼板"的结论，
        那个要带内高度聚类，目前还没做。cells 是格子数、points 是原始点计数。
        """
        snap = self._band_snap
        if snap is None:
            return None
        return {
            "edges_m": list(snap["edges_m"]),
            "res_m": snap["res_m"],
            "bands": {k: dict(v) for k, v in snap["bands"].items()},
            "obst_top_m": snap["obst_top_m"],
        }

    def coverage_view(self) -> dict[str, Any] | None:
        """覆盖快照（HTTP 线程只读 mapping 线程产出的整 dict 引用）；PNG 按快照代数惰性编码缓存。"""
        cov = self._cov
        if cov is None:
            return None
        out = {k: v for k, v in cov.items() if k != "img"}
        img = cov.get("img")
        if isinstance(img, np.ndarray):
            seq = cov["seq"]
            if self._cov_png is None or self._cov_png[0] != seq:
                ok, buf = cv2.imencode(".png", img)
                png = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
                self._cov_png = (seq, png)
            out["grid"]["png_base64"] = self._cov_png[1]
        return out

    @staticmethod
    def _grid_ahead_clear_of_occ(
        ng: Any,
        cur_xy: tuple[float, float],
        theta: float,
        dists: tuple[float, ...] = (0.25, 0.45, 0.65, 0.85),
        lats: tuple[float, ...] = (-0.22, 0.0, 0.22),
    ) -> bool:
        """检查 ``cur_xy`` 沿 ``theta`` 前方矩形走廊内已建栅格是否无 ``OCC``（无栅格时保守返回 ``False``）。"""
        if ng is None or not hasattr(ng, "grid") or not hasattr(ng, "to_cell") or not hasattr(ng, "inside"):
            return False
        g = ng.grid
        fx, fy = math.cos(theta), math.sin(theta)
        rx, ry = -fy, fx
        for d in dists:
            for lat in lats:
                rc = ng.to_cell((float(cur_xy[0]) + fx * d + rx * lat,
                                 float(cur_xy[1]) + fy * d + ry * lat))
                if ng.inside(rc) and int(g[rc[0], rc[1]]) == OCC:
                    return False
        return True

    @staticmethod
    def _grid_escape_heading(
        ng: Any,
        cur_xy: tuple[float, float],
        max_search_m: float = 2.5,
    ) -> tuple[float, float] | None:
        """返回从 ``cur_xy`` 指向最近可走 ``center`` 格的 ``(yaw_rad, dist_m)``；超出半径返回 ``None``。"""
        if ng is None or not hasattr(ng, "snap_to_center") or not hasattr(ng, "to_world"):
            return None
        sn = ng.snap_to_center(cur_xy, max_search_m)
        if sn is None:
            return None
        wx, wy = ng.to_world(sn[0])
        dx, dy = float(wx) - float(cur_xy[0]), float(wy) - float(cur_xy[1])
        dist = math.hypot(dx, dy)
        if dist <= 0.05:
            return None
        return math.atan2(dy, dx), dist

    @staticmethod
    def _grid_ahead_safe_for_escape(ng: Any, cur_xy: tuple[float, float], theta: float) -> bool:
        """``start_obstacle / start_too_narrow`` 脱困门控：允许从已身处 ``OCC`` 边缘向外走出，但必须朝向 ``FREE`` 且更靠近 ``center``。"""
        if ng is None or not hasattr(ng, "grid") or not hasattr(ng, "to_cell") or not hasattr(ng, "inside"):
            return False
        g = ng.grid
        fx, fy = math.cos(theta), math.sin(theta)
        rx, ry = -fy, fx
        seen_free = False
        free_cnt = 0
        for d in (0.35, 0.65, 0.95, 1.25):
            row_occ = False
            for lat in (-0.18, 0.0, 0.18):
                rc = ng.to_cell((float(cur_xy[0]) + fx * d + rx * lat,
                                 float(cur_xy[1]) + fy * d + ry * lat))
                if not ng.inside(rc):
                    continue
                v = int(g[rc[0], rc[1]])
                if v == OCC:
                    row_occ = True
                elif v == FREE and lat == 0.0:
                    free_cnt += 1
            if seen_free and row_occ:
                return False
            if not row_occ and free_cnt > 0:
                seen_free = True
        if not seen_free:
            return False
        if hasattr(ng, "snap_to_center"):
            sn_now = ng.snap_to_center(cur_xy, 2.5)
            if sn_now is not None:
                step_xy = (float(cur_xy[0]) + fx * 0.45, float(cur_xy[1]) + fy * 0.45)
                sn_next = ng.snap_to_center(step_xy, 2.5)
                if sn_next is None or float(sn_next[1]) >= float(sn_now[1]) - 0.10:
                    return False
        return True

    @staticmethod
    def _cold_start_grid_floor_ahead(ng: Any, cur_xy: tuple[float, float], theta: float) -> bool:
        """纯色/发光无纹理出生点（如平滑蓝色光板）的保守脱盲回退：

        当双目因缺纹理凑不够 ``forward_floor_safe`` 的 80 个近距平地点、但 ``drop_n == 0`` 且无障碍时，
        仅当已建三态栅格在正前方 ``1.0–3.0 m × ±0.2 m`` 内无任何 ``OCC``，且在盲区外
        ``1.8–3.0 m`` 已观测到足够多 ``FREE`` 地面（``>= 4/12`` 且 ``>= 2`` 落在 ``>= 2.2 m``）才放行。
        真悬崖/虚空/浅池外侧为 ``UNK`` 或有下陷点，仍严格返回 ``False``。
        """
        if ng is None or not hasattr(ng, "grid") or not hasattr(ng, "to_cell"):
            return False
        g = ng.grid
        fx, fy = math.cos(theta), math.sin(theta)
        rx, ry = -fy, fx
        free_n = 0
        far_free_n = 0
        for d in (1.0, 1.4, 1.8, 2.2, 2.6, 3.0):
            for lat in (-0.2, 0.0, 0.2):
                wx = float(cur_xy[0]) + fx * d + rx * lat
                wy = float(cur_xy[1]) + fy * d + ry * lat
                rc = ng.to_cell((wx, wy))
                if not ng.inside(rc):
                    continue
                v = int(g[rc[0], rc[1]])
                if v == OCC:
                    return False
                if d >= 1.8 and v == FREE:
                    free_n += 1
                    if d >= 2.2:
                        far_free_n += 1
        return free_n >= 4 and far_free_n >= 2

    def _render_annotated_grid(
        self,
        base_bgr: np.ndarray,
        ng: Any,
        est: dict[str, Any],
        contract: Any,
        goal: tuple[float, float] | None,
        walked_snap: tuple[np.ndarray, ...],
        frontiers_list: list[dict[str, Any]],
        rev: int,
        zones_list: Sequence[dict[str, Any]] = (),
    ) -> tuple[np.ndarray, int]:
        """在 2D 栅格底图上放大并叠加多模态 LLM 可读标注（2 m 格网、朝向箭头、轨迹、地标、F1..Fk 前沿）。"""
        H, W = base_bgr.shape[:2]
        scale = max(2, min(4, int(math.ceil(720.0 / max(H, W, 1)))))
        up = cv2.resize(base_bgr, (W * scale, H * scale), interpolation=cv2.INTER_NEAREST)
        pad_t, pad_b, pad_l, pad_r = 24, 26, 44, 16
        canvas = np.full((H * scale + pad_t + pad_b, W * scale + pad_l + pad_r, 3), (36, 36, 40), np.uint8)
        canvas[pad_t:pad_t + H * scale, pad_l:pad_l + W * scale] = up
        cH, cW = canvas.shape[:2]

        m = ng.meta
        cw = max(float(m.cell_world_m), 1e-6)
        ox_w = float(m.origin_xy_m[0]) * float(m.world_scale)
        oy_w = float(m.origin_xy_m[1]) * float(m.world_scale)

        def w2px(wx: float, wy: float) -> tuple[int, int]:
            cf = (wx - ox_w) / cw
            rf = H - (wy - oy_w) / cw
            return pad_l + int(round(cf * scale)), pad_t + int(round(rf * scale))

        # 2 m 世界米格网线（半透明）+ 边缘刻度
        overlay = canvas.copy()
        x_lo, x_hi = ox_w, ox_w + W * cw
        y_lo, y_hi = oy_w, oy_w + H * cw
        step_m = 2.0
        font = cv2.FONT_HERSHEY_SIMPLEX
        gx0 = math.ceil(x_lo / step_m) * step_m
        gx = gx0
        while gx <= x_hi + 1e-6:
            px, _ = w2px(gx, y_lo)
            if pad_l <= px <= pad_l + W * scale:
                cv2.line(overlay, (px, pad_t), (px, pad_t + H * scale), (125, 130, 140), 1)
                if int(round(gx)) % 4 == 0 or (x_hi - x_lo) <= 16.0:
                    cv2.putText(canvas, f"{int(round(gx))}", (max(2, px - 10), pad_t - 6),
                                font, 0.36, (210, 210, 215), 1, cv2.LINE_AA)
            gx += step_m
        gy = math.ceil(y_lo / step_m) * step_m
        while gy <= y_hi + 1e-6:
            _, py = w2px(x_lo, gy)
            if pad_t <= py <= pad_t + H * scale:
                cv2.line(overlay, (pad_l, py), (pad_l + W * scale, py), (125, 130, 140), 1)
                if int(round(gy)) % 4 == 0 or (y_hi - y_lo) <= 16.0:
                    cv2.putText(canvas, f"{int(round(gy))}", (4, min(cH - pad_b, py + 4)),
                                font, 0.36, (210, 210, 215), 1, cv2.LINE_AA)
            gy += step_m
        cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0.0, canvas)
        cv2.rectangle(canvas, (pad_l, pad_t), (pad_l + W * scale - 1, pad_t + H * scale - 1), (110, 110, 120), 1)

        # 走过轨迹（青色）与当前 A* 路径（亮蓝橙）
        for poly in walked_snap:
            if poly.ndim == 2 and len(poly) >= 2:
                pts = np.array([w2px(float(p[0]), float(p[1])) for p in poly], np.int32)
                cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, (220, 175, 60), 2, cv2.LINE_AA)
        if contract is not None and contract.accepted and len(contract.waypoints_xy_m) >= 2:
            pts = np.array([w2px(float(p[0]), float(p[1])) for p in contract.waypoints_xy_m], np.int32)
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, (255, 130, 0), 2, cv2.LINE_AA)

        placed: list[tuple[int, int, int, int]] = []

        def _overlaps(box: tuple[int, int, int, int]) -> bool:
            x0, y0, x1, y1 = box
            return any(not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1) for bx0, by0, bx1, by1 in placed)

        def _draw_pill(cx: int, cy: int, text: str, bg: tuple[int, int, int],
                       fg: tuple[int, int, int] = (255, 255, 255), fscale: float = 0.42,
                       thick: int = 1, force: bool = False) -> bool:
            (tw, th), _ = cv2.getTextSize(text, font, fscale, thick)
            bx0 = max(pad_l + 1, min(cW - pad_r - tw - 7, cx - tw // 2 - 3))
            by0 = max(pad_t + 1, min(cH - pad_b - th - 7, cy - th // 2 - 3))
            box = (bx0, by0, bx0 + tw + 6, by0 + th + 6)
            if not force and _overlaps(box):
                return False
            cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), bg, -1)
            cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), (245, 245, 245), 1)
            cv2.putText(canvas, text, (bx0 + 3, by0 + th + 2), font, fscale, fg, thick, cv2.LINE_AA)
            placed.append(box)
            return True

        # 编号大前沿 F1..Fk（最高优先级，强制绘制避免被地标遮挡）
        for fr in frontiers_list:
            px, py = w2px(float(fr["goal_xy_m"][0]), float(fr["goal_xy_m"][1]))
            cv2.circle(canvas, (px, py), 7, (0, 120, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 7, (255, 255, 255), 1, cv2.LINE_AA)
            _draw_pill(px, py - 16, str(fr["id"]), (0, 95, 220), (255, 255, 255), fscale=0.50, thick=1, force=True)

        # 出生点 ORG 与已探空旷区中心 Z1..Zk（菱形标记；优先四向避重，绝不遮挡 F1..Fk）
        for zn in zones_list:
            px, py = w2px(float(zn["goal_xy_m"][0]), float(zn["goal_xy_m"][1]))
            is_org = zn.get("kind") == "origin"
            diam = np.array([[px, py - 7], [px + 7, py], [px, py + 7], [px - 7, py]], np.int32)
            fill = (180, 60, 180) if is_org else (150, 145, 20)
            cv2.fillPoly(canvas, [diam], fill, cv2.LINE_AA)
            cv2.polylines(canvas, [diam], True, (255, 255, 255), 1, cv2.LINE_AA)
            tag = "ORG" if is_org else str(zn["id"])
            for ox_p, oy_p in ((0, 16), (0, -16), (26, 0), (-26, 0)):
                if _draw_pill(px + ox_p, py + oy_p, tag, fill, (255, 255, 255), fscale=0.44, thick=1, force=False):
                    break
            else:
                if is_org:
                    _draw_pill(px, py - 16, tag, fill, (255, 255, 255), fscale=0.44, thick=1, force=True)

        # Top 16 地面语义地标（带标签避重）
        sm = self._semantic
        if sm is not None:
            try:
                ents = list(sm.list_landmarks(include_neighbors=False, include_overhead=False) or ())
                ents.sort(key=lambda e: (0 if e.get("tier") != "prop" else 1, -len(e.get("kf_ids") or ()), str(e.get("entity_id") or "")))
                for e in ents[:16]:
                    fp = e.get("footprint_map_world")
                    if isinstance(fp, (list, tuple)) and len(fp) >= 3:
                        fpts = np.array([w2px(float(p[0]), float(p[1])) for p in fp], np.int32)
                        cv2.polylines(canvas, [fpts.reshape(-1, 1, 2)], True, (70, 165, 230), 1, cv2.LINE_AA)
                    cw_pt = e.get("center_map_world")
                    if not cw_pt or len(cw_pt) < 2:
                        continue
                    lx, ly = w2px(float(cw_pt[0]), float(cw_pt[1]))
                    raw_lbl = str(e.get("label") or "")
                    lbl = "".join(ch for ch in raw_lbl if 32 <= ord(ch) < 127).strip()[:22]
                    if lbl:
                        _draw_pill(lx, ly, lbl, (55, 70, 85), (235, 240, 245), fscale=0.40, thick=1, force=False)
            except Exception:  # noqa: BLE001
                pass

        # 当前目标（绿点）与机器人位姿 + 朝向箭头（红点 + 黄箭头）
        if goal is not None:
            px, py = w2px(float(goal[0]), float(goal[1]))
            cv2.circle(canvas, (px, py), 6, (0, 210, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
        if est.get("state") == "localized" and est.get("xy") is not None:
            rx, ry = w2px(float(est["xy"][0]), float(est["xy"][1]))
            th_raw = est.get("theta")
            if th_raw is not None and math.isfinite(float(th_raw)):
                th = float(th_raw)
                ax = rx + int(round(math.cos(th) * 26.0))
                ay = ry - int(round(math.sin(th) * 26.0))
                cv2.arrowedLine(canvas, (rx, ry), (ax, ay), (20, 20, 20), 4, cv2.LINE_AA, tipLength=0.35)
                cv2.arrowedLine(canvas, (rx, ry), (ax, ay), (0, 210, 255), 2, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(canvas, (rx, ry), 7, (0, 0, 235), -1, cv2.LINE_AA)
            cv2.circle(canvas, (rx, ry), 7, (255, 255, 255), 2, cv2.LINE_AA)

        # 底部图例（含方向与单位说明，避免与顶部 x 刻度重叠；窄竖图按画布宽缩字号并按实测字宽微调防裁切）
        legend = f"Red+Arrow=You  Green=Goal  F1..Fk=Frontiers(rev {rev})  ORG/Z1..Zk=Zones  Cyan=Walked  Grid=2m  |  N(+y) E(+x) unit:m"
        avail_w = max(40, cW - 16)

        def _fit_legend(txt: str) -> tuple[float, int]:
            (w0, _), _ = cv2.getTextSize(txt, font, 0.39, 1)
            sc = 0.39 if w0 <= avail_w else max(0.24, 0.39 * avail_w / max(w0, 1))
            wt = cv2.getTextSize(txt, font, sc, 1)[0][0]
            while sc > 0.24 and wt > avail_w:
                sc = max(0.24, round(sc - 0.01, 3))
                wt = cv2.getTextSize(txt, font, sc, 1)[0][0]
            return sc, wt

        lscale, ltw = _fit_legend(legend)
        if ltw > avail_w:
            legend = f"Red=You Green=Goal F#=Frontier(r{rev}) ORG/Z#=Zone Grid=2m N(+y) E(+x) m"
            lscale, _ = _fit_legend(legend)
        cv2.putText(canvas, legend, (8, cH - 8), font, lscale, (225, 230, 235), 1, cv2.LINE_AA)
        return canvas, scale

    def grid_view(self, layer: str = "tristate", annotate: bool = False) -> dict[str, Any] | None:
        """当前栅格的 base64 PNG（一格一像素，第 0 行 = 北/+y 最大）+ 像素↔导航系世界米的换算。

        ``layer`` 选画什么底图（``_GRID_LAYERS``）：

        * ``tristate`` 白 = 可走中心区，浅灰 = 观测 free，深灰 = unknown，黑 = 障碍
        * ``prior``    世界先验在本场会话帧的投影：**绿/红 = 先验真补进去的格**，
                        暗绿/暗红 = 先验有意见但 live 已有证据（没被采纳），其余为 live 灰阶
        * ``surface``  头顶 ``obst_top_m`` 之上那张**面**的离地高（热力图，0–``hi_band_top_m`` m）
        * ``bands``    四条高度带里**点数最多**的那一条（离散色，见 ``_BAND_COLORS``）
        * ``clearance`` 到最近非可走格的距离（热力图，0–1 m）

        路径 / 位姿 / 目标在**所有**图层上都画 —— 否则没法把地形和"实际走哪儿"对起来。
        配色范围是**固定**的（不从数据取分位），这样两帧之间颜色可直接比较；
        每层都随 ``ramp`` 返回自己的取值范围，UI 照着画色条。
        """
        with self._nav_lock:
            ng = self.session.ng
            if ng is None:
                return None
            g = ng.grid
            if layer == "tristate":
                img = np.full(g.shape + (3,), 90, np.uint8)
                img[g == FREE] = (170, 170, 170)
                img[g == OCC] = (0, 0, 0)
                img[ng.center] = (255, 255, 255)
                ramp: dict[str, Any] = {}
            elif layer == "prior":
                img, ramp = self._prior_layer(ng, g)
            elif layer == "surface":
                img, ramp = self._surface_layer(ng, g)
            elif layer == "bands":
                img, ramp = self._band_layer(ng, g)
            elif layer == "clearance":
                img, ramp = _ramp_layer(ng.clearance, float(np.nanmax(ng.clearance) or 0.0),
                                        lambda v: np.isfinite(v), 0.0, 1.0, "m")
                img[~ng.center] = (90, 90, 90)
            else:
                raise ValueError(f"layer 只能是 {_GRID_LAYERS}，收到 {layer!r}")
            contract = self.session.contract
            goal = self.session.goal_xy()
            walked_snap = self._walked_snap if annotate else ()
        est = self._est()
        frontiers_list: list[dict[str, Any]] | None = None
        f_rev: int | None = None
        ann_scale: int | None = None
        if annotate:
            if est.get("state") == "localized" and est.get("xy") is not None:
                here_xy = (float(est["xy"][0]), float(est["xy"][1]))
                th_r = est.get("theta")
                th_v = float(th_r) if th_r is not None and math.isfinite(float(th_r)) else None
                try:
                    frontiers_list, _, _, f_rev = self._build_frontier_list(ng, here_xy, th_v, limit=8)
                except Exception:  # noqa: BLE001
                    frontiers_list, f_rev = [], self._frontier_rev
                try:
                    f_excl = [(float(fr["goal_xy_m"][0]), float(fr["goal_xy_m"][1])) for fr in frontiers_list]
                    zones_list, z_rev = self._build_zone_list(ng, here_xy, th_v, limit=6, exclude_xy=f_excl)
                except Exception:  # noqa: BLE001
                    zones_list, z_rev = [], self._zone_rev
            else:
                frontiers_list, f_rev = [], self._frontier_rev
                zones_list, z_rev = [], self._zone_rev
            img, ann_scale = self._render_annotated_grid(
                img, ng, est, contract, goal, walked_snap, frontiers_list, f_rev, zones_list=zones_list,
            )
        else:
            if contract is not None and contract.accepted and len(contract.waypoints_xy_m) >= 2:
                pts = np.array([ng.to_cell(p)[::-1] for p in contract.waypoints_xy_m], np.int32)
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (255, 120, 0), 1)
            if goal is not None:
                r, cc = ng.to_cell(goal)
                cv2.circle(img, (cc, r), 2, (0, 200, 0), -1)
            if est.get("state") == "localized":
                r, cc = ng.to_cell(est["xy"])
                cv2.circle(img, (cc, r), 2, (0, 0, 255), -1)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return None
        m = ng.meta
        out_view: dict[str, Any] = {
            "png_base64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "rows": int(g.shape[0]), "cols": int(g.shape[1]),
            "layer": layer, "ramp": ramp,
            # 列 c、行 r 的格中心：x = (ox + (c+0.5)·res)·s，y = (oy + (rows−1−r+0.5)·res)·s
            "origin_xy_track_m": [float(m.origin_xy_m[0]), float(m.origin_xy_m[1])],
            "resolution_track_m": float(m.resolution_m), "world_scale": float(m.world_scale),
            "frame": "nav_map_xy_world_m",
        }
        if annotate:
            out_view["annotated"] = True
            out_view["scale"] = ann_scale
            out_view["image_size"] = [int(img.shape[1]), int(img.shape[0])]
            out_view["frontiers"] = frontiers_list
            out_view["frontier_revision"] = f_rev
            out_view["zones"] = zones_list
            out_view["zone_revision"] = z_rev
        return out_view

    # ---- 深度/高度相关图层（只读旁路，不参与任何判定）----
    def _prior_layer(self, ng, g) -> tuple[np.ndarray, dict[str, Any]]:
        """世界先验（P0.3b）在本场会话帧的投影。**只显示，不参与任何判定**。

        配色只说一件事："这些格是先验补的，还是 live 自己看的"——
        亮绿/亮红 = 先验**真写进去了**（当时那格是 unknown，见 ``PriorOverlay.applied_mask``）；
        暗绿/暗红 = 先验有意见但 live 已有证据（或走廊规则挡下）⇒ 没被采纳。
        底图与三态同色，切回 tristate 就能看纯 live，两层对一眼就知道先验补得对不对。
        """
        img = np.full(g.shape + (3,), 90, np.uint8)
        img[g == FREE] = (170, 170, 170)
        img[g == OCC] = (0, 0, 0)
        info: dict[str, Any] = {"available": False, "reason": "no_prior"}
        if self._prior is None:
            info["reason"] = "disabled"
            return img, info
        ovl, pst = self._prior.view()
        if ovl is None:
            info["reason"] = str(pst.get("state") or "no_prior")
            return img, info
        row, col, inb = ovl.cells_of(ng)
        applied = ovl.applied_mask
        if applied is None or len(applied) != len(ovl.labels):
            # 还没跑过 apply_into（正常路径不会发生：compute 先叠加再 build）⇒ 只画位置不置色。
            applied = np.zeros(len(ovl.labels), bool)
        sel = np.flatnonzero(inb)
        rs, cs = row[inb], col[inb]
        lab, app = ovl.labels[inb], applied[inb]
        for is_occ in (False, True):
            want = (lab == (L_OCC if is_occ else L_FREE))
            img[rs[want & app], cs[want & app]] = _PRIOR_COLORS[("occ" if is_occ else "free")]
            img[rs[want & ~app], cs[want & ~app]] = _PRIOR_COLORS[("occ_ignored" if is_occ
                                                                   else "free_ignored")]
        info = {"available": True, "cells_in_crop": int(len(sel)),
                "applied_free": int((lab[app] == L_FREE).sum()),
                "applied_occ": int((lab[app] == L_OCC).sum()),
                "not_applied": int((~app).sum()),
                "state": str(pst.get("state") or ""),
                "base_sid": (pst.get("prior") or {}).get("base_sid")}
        return img, info

    def _surface_layer(self, ng, g) -> tuple[np.ndarray, dict[str, Any]]:
        """头顶那张**面**的离地高（仅读建图线程发布的快照）。用 ``surface_grid`` 的均值 —— 注意它系统性偏高约 0.1 m
        （见 ``Docs/建图实测能力边界（2026-10-05）.md` §二），**只用于肉眼找结构，不当米制**。"""
        self._layer_view_at = self._clock()
        snap = self._layer_snap
        sg = None if snap is None else snap.get("surface")
        if sg is None:
            return np.full(g.shape + (3,), 90, np.uint8), {"available": False,
                                                          "reason": "hi_bands_disabled"}
        mean_h = sg["mean_h"]
        n = sg["n"]
        if mean_h.shape != g.shape or n.shape != g.shape:
            return np.full(g.shape + (3,), 90, np.uint8), {"available": False,
                                                          "reason": "snapshot_stale"}
        hi = float(snap["hi_band_top_m"])
        img, ramp = _ramp_layer(mean_h, hi, lambda v: np.isfinite(v) & (v > -1.0),
                                0.0, hi, "m")
        img[n <= 0.5] = (60, 60, 60)          # 没观测到面
        ramp.update({"available": True, "field": "surface_mean_h", "above_m": float(snap["obst_top_m"])})
        return img, ramp

    def _band_layer(self, ng, g) -> tuple[np.ndarray, dict[str, Any]]:
        """四条高度带里点数最多的那条（仅读建图线程发布的快照）。**不替上层下"这是障碍还是楼板"的结论** ——
        那个要带内高度聚类（``surface_counts`` docstring 原话），尚未做。"""
        self._layer_view_at = self._clock()
        snap = self._layer_snap
        bg = None if snap is None else snap.get("bands")
        if bg is None:
            return np.full(g.shape + (3,), 90, np.uint8), {"available": False,
                                                          "reason": "hi_bands_disabled"}
        if bg.ndim != 3 or bg.shape[1:] != g.shape:
            return np.full(g.shape + (3,), 90, np.uint8), {"available": False,
                                                          "reason": "snapshot_stale"}
        dom = np.argmax(bg, axis=0)
        any_pts = bg.max(axis=0) > 0.5
        img = np.full(g.shape + (3,), 55, np.uint8)
        for i, col in enumerate(_BAND_COLORS):
            img[(dom == i) & any_pts] = col
        edges = snap.get("edges_m") or ()
        return img, {"available": True, "field": "dominant_height_band",
                     # ⚠️ 图例要用 **RGB**（前端写 background:rgb(...)），图里要用 BGR ——
                     # 同一份意图导出两套，见 _BAND_COLORS_RGB 的注释。
                     "bands": [{"name": n, "rgb": list(c)}
                               for n, c in zip(("below", "lo", "mid", "hi"), _BAND_COLORS_RGB)],
                     "edges_m": [float(v) for v in edges]}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---- 栅格底图图层 ----
# 为什么不加"地面高度"层：在线 mapper 每格只留 7 个数（4 个分带计数 + 3 个矩），
# **没有逐格的地面高度**。要它就得给热路径加累加器（`_kf_base` 每帧多两次 bincount），
# 而本轮改动先走"零热路径"路线。⇒ 现有四层里，深度信息最直接的是 `surface`
# （头顶 obst_top_m 之上那张面的绝对高度）—— 那是天花板/楼板的高度，不是脚下。
_GRID_LAYERS = ("tristate", "prior", "surface", "bands", "clearance")

# 四条高度带（below=地面以下 / lo=2~hi_band / mid / hi）的配色，顺序与
# ``MapperConfig`` 里 hb 的赋值顺序一致（nav_mapping.py:568-574）。
# below 用**冷色**：它代表"地面以下有东西"，是坑的候选，必须一眼能挑出来。
#
# ⚠️ 颜色有**两个口径**，写成一份必错（2026-10-06 修）：
#   * 图里的像素走 ``np 数组 → cv2.imencode`` ⇒ OpenCV 认 **BGR**；
#   * 图例（``_band_layer`` 回给前端的 ``rgb``）走 CSS ``background:rgb(...)`` ⇒ 认 **RGB**。
# 原来只有一份 RGB 意图，被当成 BGR 画进图里 ⇒ "below 冷色"实际显示成红，而且**图例与图不一致**。
# 现在意图只写一份（RGB），画图时取反：改动只此一处。
_BAND_COLORS_RGB = ((60, 60, 255), (40, 190, 255), (60, 210, 90), (40, 70, 240))
_BAND_COLORS = tuple(c[::-1] for c in _BAND_COLORS_RGB)      # BGR，只给 cv2 用

#: ``prior`` 图层的四色。⚠️ **BGR**：整条链是 ``np 数组 → cv2.imencode``，OpenCV 认的是 BGR，
#: 写成 RGB 会把红画成蓝（灰阶色调掩盖了这个坑，彩色的那几层才碰得到）。
#: UI 图例写 ``#rrggbb``（石绿/红/暗绿/暗红），两边必须成对改。
_PRIOR_COLORS = {
    "free": (150, 225, 150),          # #96e196 先验补 free（真写进去了）
    "occ": (60, 60, 225),             # #e13c3c 先验补 障碍
    "free_ignored": (110, 160, 110),  # #6ea06e 先验说 free，但 live 已有证据 ⇒ 没采纳
    "occ_ignored": (50, 50, 130),     # #823232 先验说障碍，但 live 已有证据 ⇒ 没采纳
}


def _ramp_layer(field: np.ndarray, vmax: float, valid, vmin: float, top: float,
                unit: str) -> tuple[np.ndarray, dict[str, Any]]:
    """标量场 → 热力图。范围**固定**（不从数据取分位），这样帧与帧之间颜色可比。

    ⚠️ NaN/Inf 必须在**转 uint8 之前**清掉：``(NaN*255).astype(uint8)`` 在 numpy 里是
    未定义行为（实测会打 ``invalid value encountered in cast`` 警告并写出垃圾像素）。
    做法是先按掩码把无效格压到 ``vmin``，再 clip、再转 —— 这样后面那句
    ``img[~ok] = 灰`` 只是"把无效格显式涂灰"，不再承担修正垃圾的责任。
    """
    f = np.asarray(field, np.float32)
    ok = np.asarray(valid(f), bool)
    safe = np.where(ok, f, np.float32(vmin))
    t = np.clip((safe - vmin) / max(top - vmin, 1e-9), 0, 1)
    img = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~ok] = (70, 70, 70)
    return img, {"available": True, "vmin": vmin, "vmax": top, "unit": unit,
                 "data_max": (round(float(np.max(np.where(ok, f, -np.inf))), 3)
                              if ok.any() else None),
                 "valid_cells": int(ok.sum())}
