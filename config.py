"""VRC Body 运行配置与 N.E.K.O 桥接配置。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import ipaddress
import math
from typing import Any, Mapping


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name, {})
    return value if isinstance(value, Mapping) else {}


# 相机水平视场的单一真值源。同一台相机的消费者（目标方位估计、可通行扇区）
# 必须共用同一个值，否则同一个像素在不同模块里被解释成不同方向。
# 来源：正交性自标定，f@960x540 = 385.61 px（良态帧对中位数，20 对，标准差
# 1.76 px）=> fx@640 = 257.07 px => 102.45 度。旧值 90 度把焦距高估 24.5%。
# 注意 .tmp/_manual_run/fov_calibration2.json 顶层的 266.14/121.99 度不可用：它把
# 20 个焦距撞下界 152 的解算失败样本一并聚合，失败样本全是 |dyaw| >= 16.7 度。
CAMERA_HORIZONTAL_FOV_DEG = 102.45


def _finite_float(value: Any, default: float, *, minimum: float, maximum: float, name: str) -> float:
    if value is None:
        # 某些边界由其他配置段派生，因此内置默认值可能落在有效范围之外。
        return min(maximum, max(minimum, default))
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        parsed = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return parsed


def _axis_box_ratio(value: Any, *, legacy: float | None, default: float, name: str) -> float:
    """解析单轴最小框比例。

    优先级：显式的每轴键 > 已设置的共用 ``min_box_ratio`` > 内置默认值。
    只写了 ``min_box_ratio`` 的旧配置因此保持原来的两轴同值行为，不会因为
    默认值变成非对称而被静默改掉判定。
    """
    if value is not None:
        return _finite_float(value, default, minimum=0.0, maximum=0.5, name=name)
    if legacy is not None:
        return legacy
    return default


def _bounded_int(value: Any, default: int, *, minimum: int, maximum: int, name: str) -> int:
    if value is None:
        return min(maximum, max(minimum, default))
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{name} must be an integer")
    parsed = int(numeric)
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return parsed


def _boolean(value: Any, default: bool, *, name: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True)
class BodyProfile:
    height_m: float = 1.50
    shoulder_width_m: float = 0.36
    shoulder_drop_m: float = 0.18
    arm_length_m: float = 0.58


@dataclass(frozen=True)
class SafetyConfig:
    max_position_abs_m: float = 3.0
    max_y_m: float = 2.0
    max_linear_speed_mps: float = 2.0
    max_angular_speed_dps: float = 360.0
    max_action_duration_ms: int = 5000


@dataclass(frozen=True)
class BehaviorConfig:
    default_crossfade_ms: int = 400
    protect_full_body_motion: bool = True
    prefer_vmd_expressions: bool = True
    transition_history_size: int = 16


@dataclass(frozen=True)
class VmcIdleConfig:
    enabled: bool = True
    listen_host: str = "127.0.0.1"
    listen_port: int = 39539
    allowed_sender: str = "127.0.0.1"
    stale_after_ms: int = 500
    manage_host_output: bool = True
    host_api_url: str = "http://127.0.0.1:48911"
    host_api_timeout_seconds: float = 3.0
    host_output_host: str = "127.0.0.1"
    host_send_rate_hz: int = 60


@dataclass(frozen=True)
class ArdyMotionConfig:
    """ARDY Core40 生成式全身动作服务配置（默认关闭，显式启用后接管待机/行走/表达姿态）。"""

    enabled: bool = False
    service_url: str = "http://127.0.0.1:2346"
    timeout_s: float = 3.0
    hmd_stabilize: bool = True
    crossfade_ms: int = 300
    prefetch_lead_s: float = 0.90
    stale_after_s: float = 1.50
    default_prompt: str = "A person stands calmly."
    living_idle: bool = True
    living_idle_interval_s: float = 5.5


@dataclass(frozen=True)
class VrchatOscConfig:
    enabled: bool = True
    send_host: str = "127.0.0.1"
    send_port: int = 9000
    listen_host: str = "127.0.0.1"
    listen_port: int = 9001
    allowed_sender: str = "127.0.0.1"
    input_pulse_ms: int = 100
    parameter_cache_size: int = 256
    awareness_parameters: tuple[str, ...] = (
        "NEKO_Action",
        "NEKO_ActionActive",
        "NEKO_ActionPhase",
        "NEKO_Holding",
        # VRChat 内置 Avatar 参数。它们一直在被缓存，只是过去被这张白名单挡在
        # awareness 之外——于是「我是不是卡墙了」在整个仓库里没有任何数据源。
        # 名称已实机验证（2026-08-23）；换一个没配这些参数的 avatar 时
        # motion_feedback 返回 available=false，不会退化成「速度为零」。
        "VelocityX",
        "VelocityY",
        "VelocityZ",
        "AngularY",
        "Upright",
        "Grounded",
    )


@dataclass(frozen=True)
class DriverLogConfig:
    enabled: bool = True
    multicast_group: str = "239.255.39.71"
    listen_port: int = 39571
    interface_host: str = "127.0.0.1"
    stale_after_ms: int = 3000
    history_size: int = 64
    # 动作时间轴（路线历史通道的唯一数据来源）。默认关闭：它要落盘，必须显式开启。
    # 关闭时行为与本字段出现之前完全一致。
    action_timeline_enabled: bool = False
    action_timeline_path: str = "logs/action_timeline.jsonl"
    # 动作时间轴的帧率：只用于把 monotonic 时刻换算成帧号。必须与录像帧率一致，
    # 否则每一行的 frame_index 都会整体偏移。钳 1–240（见 from_mapping）。
    action_timeline_fps: float = 20.0


@dataclass(frozen=True)
class ControllerInputConfig:
    """虚拟 AnyaDance 控制器输入的路由与安全限制。"""

    primary: str = "anyadance"
    rate_hz: int = 120
    osc_fallback: bool = True
    max_hold_ms: int = 10000
    emergency_release_ms: int = 50


@dataclass(frozen=True)
class AutonomyConfig:
    """会话授权默认值；绝不隐式启用。"""

    manual_arm: bool = True
    # 0 = 永久授权（无到期时间），解除只能靠显式 disarm。加载器把该键钳到
    # [0, 0]，所以 body.toml 写什么都只会是 0；默认值必须跟着写 0，否则
    # 读代码的人会以为还存在一个 30 分钟的会话上限。
    session_ttl_minutes: int = 0


@dataclass(frozen=True)
class WorldMemoryConfig:
    """世界存储只允许持久化可复用的世界事实。"""

    persist_world: bool = True
    persist_players: bool = False


@dataclass(frozen=True)
class WorldModelConfig:
    """W1 世界身份：仅手动设置世界标识，不自动探测、不持久化身份。

    VRChat OSC/OSCQuery 拿不到世界标识，日志解析也刻意不做，所以 world_key
    只能靠用户手动输入。默认关闭：本期只是「当前在哪个世界」+ 启停骨架。

    ``enabled`` 默认 false —— 默认不启动这个子系统。
    ``persist`` 默认 true —— 门控后续阶段才落盘的记忆分区（W1 阶段尚无记忆可写）。
    """

    enabled: bool = False
    persist: bool = True


# [navmesh] 各子表允许覆盖的键：名字 -> (类型, 下限, 上限)。键名必须与 backend 的
# OnlineNavConfig / MapperConfig / LoopConfig 字段一致（tests/test_nav_online.py 钉住），
# 默认值只在 backend 一处；这里不写的键就用 backend 默认。未知键直接报错，防止拼错后静默不生效。
NAVMESH_ONLINE_KEYS: dict[str, tuple[type, float, float]] = {
    "osc_lag_s": (float, 0.0, 1.0),
    "osc_speed_scale": (float, 0.5, 1.5),
    # world_scale 标定时的眼高（米）；开会话时 world_scale × 本场眼高 ÷ 它。0 = 关闭。
    "avatar_ref_eye_height_m": (float, 0.0, 5.0),
    "osc_zoh_max_s": (float, 0.0, 30.0),
    "osc_zoh_fade_s": (float, 0.0, 30.0),
    "stereo_period_s": (float, 0.02, 2.0),
    # 双目采集宽度下限（像素），默认 1080。实际分辨率看镜像纹理（= AnyaDance 驱动 render × 1.5）：
    # 驱动 1440×810 ⇒ 1080 = mip1 1080×606 / fx 303.75；驱动 1920×1080 ⇒ 1080 拿到 mip1 1440×810。
    # 深度尺度不随它变；SGBM 视差范围按 fx 自动缩放（nav_mapping.disparity_range_px）。
    "capture_width": (int, 360, 2880),
    # 双目视差后端（默认 las2），取值见 NAVMESH_CHOICES。las2 需 `.venv_las`（torch CUDA/XPU 版 + timm）；
    # 发行包（Py3.11）/ 纯 `.venv` 启动没有 torch，会在会话里报 stereo_backend 错误并退回 sgbm。
    "stereo_backend": (str, 0, 0),
    # 后端启动时后台预热 LAS2（默认开）：会话首帧不用再等 ~80 s（热缓存）/ ~5 min（新尺寸冷编译）。
    "stereo_prewarm": (bool, 0, 1),
    # LAS2 跑子进程（默认开）还是进程内：子进程用 .venv_las 的 3.14 解释器，主后端留在 .venv
    # 也能吃到 LAS2；关掉 = 回到进程内后端（仅 .venv_las 启动时可用）。A/B 用。
    "stereo_subprocess": (bool, 0, 1),
    "map_min_interval_s": (float, 0.05, 10.0),
    "map_adaptive_refresh": (bool, 0, 1),
    "kf_dist_m": (float, 0.05, 5.0),
    "kf_turn_deg": (float, 1.0, 180.0),
    "kf_max_age_s": (float, 0.1, 60.0),
    "kf_still_m": (float, 0.0, 2.0),
    "kf_still_deg": (float, 0.0, 90.0),
    "kf_defer_dps": (float, 1.0, 10000.0),
    "stop_ahead_m": (float, 0.1, 5.0),
    # 单帧双目近距渐变减速 + 轻柔侧向避障（防长距离 SLAM 漂移时 4 m/s 满速撞墙）。
    "local_avoid": (bool, 0, 1),
    "stop_min_pts": (int, 1, 100000),
    # 自身手部/前臂/躯干点云剔除（复用同帧 OpenVR 手柄与髋/头显位姿，防止挥手/摆臂/低头胸口误触发近障与建图）。
    "self_hand_cull": (bool, 0, 1),
    "self_hand_radius_m": (float, 0.04, 0.35),
    "self_forearm_radius_m": (float, 0.03, 0.25),
    "self_torso_radius_m": (float, 0.0, 0.35),
    "radius_m": (float, 0.05, 2.0),
    "move_hold_ms": (int, 100, 5000),
    "record_max_mb": (float, 1.0, 100000.0),
    # 会话末自动**并树**（世界树 pass，逐对采纳之后跑一次）：收掉"别的会话之间的桥"，
    # 否则孤立会话的匹配会因"坐标系不同根"被丢（2026-10-06 实测漏过 18 条）。
    # 代价是会话末后台线程里逐桥跑一次弹性优化；关掉 = 手动跑 research/tools/xsession_align.py --world-tree。
    "xsession_world_tree": (bool, 0, 1),
}
NAVMESH_MAPPER_KEYS: dict[str, tuple[type, float, float]] = {
    "res_m": (float, 0.02, 1.0),
    "range_m": (float, 0.5, 20.0),
    "ground_tol_m": (float, 0.02, 2.0),
    "obst_top_m": (float, 0.2, 5.0),
    "min_pts": (int, 1, 1000),
    "occ_ground_ratio": (float, 0.0, 10.0),
    # 观测质量分层（近/中/远）。q_tiers=false 回到改动前的扁平计数规则，便于现场 A/B。
    "q_tiers": (bool, 0, 1),
    "q_near_m": (float, 0.1, 10.0),
    "q_mid_m": (float, 0.2, 20.0),
    "q_mid_kf": (int, 1, 1000),
    # 近带独立票数门槛，0 = 关闭（默认，历史行为逐格不变）。调低才让"近距票够但被地面压制
    # 挡掉"的格独立定案——那批格是桌腿/栏杆/矮墙这类细结构。见 _by_quality。
    "q_near_pts": (int, 0, 1000000),
    "q_solo_pts": (int, 1, 1000000),
    "q_far_tol": (float, 0.0, 1.0),
    "q_free_m": (float, 0.1, 10.0),
    # 重访替换：更晚的经过近距看到地面 ⇒ 作废旧经过在该格的障碍票。
    "repl_clear": (bool, 0, 1),
    "repl_dt_s": (float, 0.0, 600.0),
    "repl_r_m": (float, 0.1, 10.0),
    "repl_margin_cells": (int, 0, 20),
    "repl_max_w": (float, 0.0, 1e6),
    # 高度分带占用（多层/飞行；旁路产物，不进地面层导航判定）。实测 044153 有 28.7% 的双目点
    # 落在 obst_top_m 之上被整段丢弃——在 VRChat 里那正是二楼、阳台、天桥和下层天花板。
    "hi_bands": (bool, 0, 1),
    "hi_band_m": (float, 0.5, 20.0),
    "hi_band_top_m": (float, 0.6, 40.0),
    "ray_clear": (bool, 0, 1),
    # 近距票豁免看穿清零（默认关，**实测净亏**，2026-10-04 两段录制）。打开前必须用
    # research/tools/ray_exempt_conn.py 量连通性——research/tools/ray_exempt_ab.py 的"交换比"数的是格数，
    # 与真实代价反向（赔率最好看的那段断裂最多），不能拿它定案。
    "ray_near_exempt": (bool, 0, 1),
    "ray_plane_pts": (int, 1, 1000000),
    "ray_plane_near": (float, 0.0, 1.0),
    "ray_plane_tol": (float, 0.01, 5.0),
    "ray_beta": (float, 0.1, 20.0),
    "ray_step_m": (float, 0.02, 1.0),
}
NAVMESH_LOOP_KEYS: dict[str, tuple[type, float, float]] = {
    "orb_features": (int, 100, 10000),
    "max_depth_m": (float, 1.0, 50.0),
    "min_path_m": (float, 0.0, 100.0),
    "ratio": (float, 0.1, 1.0),
    "min_inliers": (int, 6, 10000),
    "reproj_px": (float, 0.5, 20.0),
    "max_candidates": (int, 1, 64),
    "yaw_tol_deg": (float, 0.0, 180.0),
    # 外观（词袋）候选。默认 4，0 = 关闭。开着但词汇树缺失时回环照常跑，
    # 只是没有外观候选 —— 见 nav_loop.LoopCloser.status()["bow_reason"]。
    "bow_candidates": (int, 0, 64),
    "bow_shortlist": (int, 1, 256),
}
# [navmesh.prior]：世界先验（<world>/prior/，由 research/tools/offline_fusion.py --write-prior 产出）
# 的**在线消费**闸门。默认值 = 保守档：gauge 过不了闸就一格都不注入（见 backend/nav_prior.py）。
# 这些是"要不要信这张先验"，不是"平台参数"——放宽前先看 status()["prior"] 的实测残差。
NAVMESH_PRIOR_KEYS: dict[str, tuple[type, float, float]] = {
    "enabled": (bool, 0, 1),
    "min_constraints": (int, 3, 100000),      # 参与 gauge 的原始约束数下限（3 = estimate_gauge 硬下限）
    "min_inlier": (int, 3, 100000),           # IRLS 内点数下限
    "min_inlier_frac": (float, 0.0, 1.0),     # 核心占比下限（2026-10-06 由 0.5 调到 0.2，见 nav_prior）
    "max_pos_med_m": (float, 0.0, 10.0),      # 内点位置残差（中位）上限
    "max_rot_med_deg": (float, 0.0, 180.0),   # 内点旋转残差（中位）上限
    # 核心跨度（见 backend/nav_prior._core_span_frac）：核心若只挤在命中区间的一小段，
    # 说明 gauge 只在那一小片成立（会话帧局部形变），别拿去铺整张先验图。
    "min_core_span_frac": (float, 0.0, 1.0),
    # 前后半交叉验证（见 backend/nav_prior._cross_check）：池化残差好看但前后半各估的 gauge
    # 对不上 = 会话帧在漂移（2026-10-06 live 就因为这条缺失注入了错 6° 的先验）。
    "max_split_m": (float, 0.0, 20.0),
    "max_split_yaw_deg": (float, 0.0, 180.0),
    # 分片降级档（2026-10-06 新增）：全局刚体对不上整张图时，改按米级分片各自估 gauge、各自过闸，
    # 只对得上那几片才注入。见 backend/nav_prior.py 的 tiles_* 字段与 _tiles_fallback。
    "tiles_enabled": (bool, 0, 1),
    "tile_size_m": (float, 1.0, 100.0),
    "tile_neighbor_m": (float, 1.0, 200.0),
    "tile_min_constraints": (int, 3, 100000),
    "tile_min_inlier": (int, 3, 100000),
    "tile_split_min": (int, 4, 100000),
    # 先验只注障碍、不注 free（2026-10-06 默认 False）：free 是上千关键帧在漂移位姿下
    # 累积扫出来的，约束 gauge 合格不代表 free 不糊（渲染实证呈放射状星芒）。见 nav_prior。
    "inject_free": (bool, 0, 1),
}
# [navmesh.semantic]：在线增量 3D 语义 OBB 建图（默认关；可在 /navmesh 页面勾选单次开启，或在 body.toml 设 enabled=true）。
# 云端 VLM 密钥从环境变量或根目录 .env 读取（G6_VLM_* / OPENAI_* / VRC_SEMANTIC_VLM_*），绝不写入配置。
NAVMESH_SEMANTIC_KEYS: dict[str, tuple[type, float, float]] = {
    "enabled": (bool, 0, 1),
    "max_in_flight": (int, 1, 10),
    "max_landmarks": (int, 1, 30),
    "dim_far": (bool, 0, 1),
    "min_luma": (float, 0.0, 255.0),
    "max_range_world_m": (float, 1.5, 10.0),
    "min_dist_world_m": (float, 0.2, 10.0),
    "min_yaw_deg": (float, 5.0, 180.0),
    "min_novel_ratio": (float, 0.0, 1.0),
    "revisit_ttl_s": (float, 0.0, 86400.0),   # 0 = 禁用复检，标完永不重复调用
    "max_revisits_per_min": (float, 0.0, 10.0),
    "stamp_hazards": (bool, 0, 1),
    "hazard_min_kfs": (int, 1, 10),
    "hazard_hard_block": (bool, 0, 1),
    "hazard_hard_drop_m": (float, 0.0, 5.0),
    "enable_carve": (bool, 0, 1),
    "auto_save": (bool, 0, 1),
    "save_interval_s": (float, 5.0, 600.0),
}

# 字符串型覆盖项的合法取值（spec 里写 ``(str, 0, 0)``，范围位不用）。
NAVMESH_CHOICES: dict[str, tuple[str, ...]] = {
    "stereo_backend": ("sgbm", "las2"),
}

NavmeshOverrides = tuple[tuple[str, "float | int | bool | str"], ...]


def _navmesh_overrides(data: Mapping[str, Any], spec: Mapping[str, tuple[type, float, float]], *,
                       prefix: str, nested: frozenset[str] = frozenset()) -> NavmeshOverrides:
    unknown = sorted(set(data) - set(spec) - nested)
    if unknown:
        raise ValueError(f"{prefix} has unknown keys: {', '.join(unknown)}")
    out: list[tuple[str, float | int | bool | str]] = []
    for key, (kind, lo, hi) in spec.items():
        raw = data.get(key)
        if raw is None:
            continue
        name = f"{prefix}.{key}"
        if kind is str:
            choices = NAVMESH_CHOICES[key]
            value = str(raw).strip().lower()
            if value not in choices:
                raise ValueError(f"{name} must be one of {', '.join(choices)}, got {raw!r}")
            out.append((key, value))
        elif kind is bool:
            out.append((key, _boolean(raw, False, name=name)))
        elif kind is int:
            out.append((key, _bounded_int(raw, 0, minimum=int(lo), maximum=int(hi), name=name)))
        else:
            out.append((key, _finite_float(raw, 0.0, minimum=lo, maximum=hi, name=name)))
    return tuple(out)


def _navmesh_memory(data: Mapping[str, Any]) -> "NavmeshMemoryConfig":
    spec: dict[str, tuple[type, float, float]] = {
        "enabled": (bool, 0, 1), "max_total_mb": (float, 10.0, 1_000_000.0),
        "max_world_mb": (float, 5.0, 1_000_000.0), "max_sessions_per_world": (int, 1, 10000),
        "max_session_mb": (float, 1.0, 100_000.0), "min_session_keyframes": (int, 0, 100000),
        "pose_flush_s": (float, 1.0, 3600.0), "thumb_width": (int, 64, 1280), "thumb_quality": (int, 20, 95),
    }
    return NavmeshMemoryConfig(**dict(_navmesh_overrides(data, spec, prefix="navmesh.memory")))


@dataclass(frozen=True)
class NavmeshMemoryConfig:
    """[navmesh.memory]：按世界分区的关键帧记忆（位姿 + 地图侧 ORB 特征 + 缩略图），在
    ``<state_dir>/navmesh_memory/``。字段与 backend ``nav_memory.MemoryConfig`` 同名同义。
    world_key 未设置（POST /worldmodel/world）时不写。钉住的会话永不被配额清理删除。"""

    enabled: bool = True
    max_total_mb: float = 4096.0
    max_world_mb: float = 1024.0
    max_sessions_per_world: int = 30
    max_session_mb: float = 512.0
    min_session_keyframes: int = 20
    pose_flush_s: float = 10.0
    thumb_width: int = 320
    thumb_quality: int = 70


@dataclass(frozen=True)
class NavmeshConfig:
    """在线建图导航（/worldmodel/navmesh）的配置面。

    ``world_scale`` 是唯一真值源：世界米 = 追踪米 × s（追踪米即地图单位，= 双目按
    ``expected_baseline_m`` 算出的深度单位）。**它随 avatar / 身高变**：

    * 基准（2026-10-05 实测）：缩放盘 **1.26 m** / 玩家 **1.5 m** 时 **0.755**，
      由房间里的实物竖尺锚定到 **±5%**（`research/tools/room_ruler.py`；
      证据见 `Docs/漂移形态诊断（2026-10-05）.md` §10.8/§10.10）。
    * **换身高按比例变**：``s = 0.755 × (本场眼高 ÷ 1.2577)``（例：眼高设 1.6 ⇒ **0.96**）。
      在线会话开头自动乘（``avatar_ref_eye_height_m``，眼高取自 OSC 缓存，缓存没有就现问
      OSCQuery；都拿不到就不乘），这里只写标定 avatar 的基准值。会话中途缩放偏离 >1% 且稳住 2 s
      ⇒ 自动重开会话（旧图按旧尺度建，不能续用），记在 status.avatar_scale.restarts。
    * 只改这里的配置值：`MapperConfig` / `LoopConfig` 里的同名值是占位，会被它覆盖。

    ``expected_baseline_m`` 是启动自检的期望双目基线：0.126 只有自编 AnyaDance 驱动才有，
    SteamVR 注册回发行版会静默回到 0.063（深度噪声翻倍、跨会话记忆混用）。0 表示不检查。
    **改这个不改 ``world_scale``**（它同时进分子分母，约掉）。
    ``online`` / ``mapper`` / ``loop`` 只存用户显式写了的覆盖项，其余沿用 backend 默认。
    """

    world_scale: float = 0.755
    expected_baseline_m: float = 0.126
    baseline_tol_m: float = 0.01
    loop_closure: bool = True
    online: NavmeshOverrides = ()
    mapper: NavmeshOverrides = ()
    loop: NavmeshOverrides = ()
    prior: NavmeshOverrides = ()
    semantic: NavmeshOverrides = ()
    memory: NavmeshMemoryConfig = NavmeshMemoryConfig()


@dataclass(frozen=True)
class VisionConfig:
    """模型无关的感知 worker 配置；具体 detector 由后端注入。"""

    enabled: bool = False
    source: str = "none"
    capture: str = "desktop_mirror"
    local_backend: str = "openvino"
    # 本地检测器必须显式部署：缺少模型时保持感知不可用，不发布猜测实体。
    # ``model_path`` 可以指向 OpenVINO IR XML、ONNX 文件或包含其中之一的目录。
    model_path: str | None = None
    labels_path: str | None = None
    device: str = "AUTO"
    # ONNX 模型的可选 NVIDIA 路径。auto 在 OpenVINO NPU/GPU 之后探测，prefer
    # 把 CUDA 放在所有 OpenVINO 设备之前，disabled 完全跳过。依赖保持可选。
    onnxruntime_cuda: str = "auto"
    onnxruntime_cuda_device_id: int = 0
    fallback_backend: str = "none"
    confidence_threshold: float = 0.35
    input_width: int = 640
    input_height: int = 640
    horizontal_fov_deg: float = CAMERA_HORIZONTAL_FOV_DEG
    max_detections: int = 64
    # 检测框宽/高占画面的最小比例，用于滤掉几十像素级别的高分假阳性。
    # ``min_box_ratio`` 是两轴的共同默认值；站立的人是高而窄的，单一阈值下
    # 总是宽度先卡，所以宽阈值默认更松，让高度成为主判据。0 表示关闭对应轴。
    min_box_ratio: float = 0.02
    min_box_width_ratio: float | None = 0.008
    min_box_height_ratio: float | None = 0.02
    # 仅当前后端会话有效的 Avatar 外观重识别。它把易变 track_id 映射为稳定
    # entity_id；不落盘，也不声称获得 VRChat 的 usr_/avtr_ 身份。
    identity_reid_enabled: bool = True
    identity_reid_similarity: float = 0.90
    identity_reid_margin: float = 0.04
    identity_reid_retention_s: float = 1800.0
    identity_reid_max_identities: int = 128
    # 可选的 OSNet 外观嵌入模型（ONNX）。配置后替换颜色直方图描述子；模型
    # 缺失或 onnxruntime 不可用时回落直方图并沿用 identity_reid_similarity。
    # 嵌入向量的工作点与直方图完全不同，所以阈值分开配。
    identity_reid_model_path: str | None = None
    identity_reid_model_similarity: float = 0.75
    # main_llm 不另起独立模型请求：它把一次有界语义任务作为被动上下文并入
    # 当前/下一次宿主多模态对话，分类结果再通过工具回填到本地稳定 ID 缓存。
    semantic_backend: str = "main_llm"
    # 独立后端可以直接从配置面板保存 endpoint/model；API key 仍只从环境变量
    # 读取，避免把凭据混入可导出、可提交的普通 JSON/TOML 配置。
    semantic_endpoint: str | None = None
    semantic_model: str = "gpt-4o-mini"
    semantic_max_per_minute: int = 30
    # 主 LLM 看图会占用对话 token。未解决的 selector 至少间隔这么久才允许
    # 产生下一张候选图；请求本身不唤醒模型，普通用户回合可以顺便消费它。
    semantic_main_llm_min_interval_s: float = 12.0
    # 预览按间隔更新，检测另存最近一组同帧像素和实体。OpenVR 只在读图时编码。
    frame_cache_interval_s: float = 1.0
    frame_max_width: int = 960
    frame_jpeg_quality: int = 70
    # agent 主动拉图的每分钟上限。滑动窗口，0 表示禁止拉图（不是不限量）。
    # 主动唤醒配的图不走这个预算，它自己有 12 s 的最小间隔。
    frame_max_per_minute: int = 10
    # -1 表示自动探测。优先使用物理监视器而不是 MSS 虚拟桌面，DXcam 会探测
    # 所有可见适配器/输出。
    monitor_index: int = -1
    dxcam_device_idx: int = -1
    dxcam_output_idx: int = -1
    dxcam_backend: str = "auto"
    # 约 30 Hz 的采集轮询；队列仍只保留最新帧，避免处理跟不上时积压延迟。
    interval_ms: int = 33
    queue_size: int = 1
    # 检测器的 CPU 上限。``detector_threads`` 同时拧两个池子：ONNX Runtime 自己的
    # ``SessionOptions``，以及 numpy/BLAS 的进程级 OpenMP 池（见
    # ``backend.local_perception.cap_openmp_threads``）。实测后者才是大头——仅采集
    # 路径（检测器换成空实现、零次推理）就空转自旋掉 7.23 核，收口后 0.11 核，而
    # 吞吐一模一样。``detector_interval_ms`` 管的是另一个轴：一秒里推几次。
    # 整条流水线实测 7.04 核 → 1.22 核，单次延迟 469ms → 328ms（少了抢核的线程）。
    # ``detector_threads`` 取 0 表示两个池子都不设上限，只留给基准测量。
    # ``detector_interval_ms`` 是 CPU/未知设备的安全间隔；实际解析到 OpenVINO
    # GPU/NPU 或 ORT CUDA 时改用 ``detector_accelerator_interval_ms``。两者取 0
    # 都表示对应设备不限速；它们只限推理，不限给 agent 看的帧缓存。
    detector_threads: int = 2
    detector_interval_ms: int = 500
    detector_accelerator_interval_ms: int = 500
    lifecycle_watermark_limit: int = 4096
    # 按标题定位采集窗口，非空时将窗口屏幕坐标作为采集区域传给帧源。
    # 仅限 Windows；其他平台静默忽略。窗口未找到时回落到全屏采集。
    window_title: str = ""
    # 重新解析窗口矩形的间隔。窗口被拖动、改分辨率或全屏切换后，启动时解析的
    # 那份坐标就过期了，采集会一直抓错位置。0 表示只在启动时解析一次。
    window_track_interval_ms: int = 5000


@dataclass(frozen=True)
class BodyConfig:
    """只解析身体运行参数，忽略客户端的连接信息、聊天设置和插件元数据。"""

    host: str = "127.0.0.1"
    port: int = 39570
    rate_hz: int = 60
    default_duration_ms: int = 600
    max_queue_size: int = 8
    clip_directory: str = "motions"
    clip_max_file_bytes: int = 64 * 1024 * 1024
    clip_max_frames: int = 18000
    clip_max_duration_seconds: float = 300.0
    behavior: BehaviorConfig = BehaviorConfig()
    vmc_idle: VmcIdleConfig = VmcIdleConfig(manage_host_output=False)
    ardy: ArdyMotionConfig = ArdyMotionConfig()
    vrchat_osc: VrchatOscConfig = VrchatOscConfig()
    driver_log: DriverLogConfig = DriverLogConfig()
    input: ControllerInputConfig = ControllerInputConfig()
    autonomy: AutonomyConfig = AutonomyConfig()
    world_memory: WorldMemoryConfig = WorldMemoryConfig()
    world_model: WorldModelConfig = WorldModelConfig()
    navmesh: NavmeshConfig = NavmeshConfig()
    vision: VisionConfig = VisionConfig(semantic_backend="none")
    profile: BodyProfile = BodyProfile()
    safety: SafetyConfig = SafetyConfig()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "BodyConfig":
        root = data or {}
        anyadance = _section(root, "anyadance")
        profile = _section(root, "body_profile")
        motion = _section(root, "motion")
        clips = _section(root, "clips")
        behavior = _section(root, "behavior")
        vmc_idle = _section(root, "vmc_idle")
        ardy = _section(root, "ardy")
        vrchat_osc = _section(root, "vrchat_osc")
        driver_log = _section(root, "driver_log")
        input_config = _section(root, "input")
        autonomy = _section(root, "autonomy")
        world_memory = _section(root, "world_memory")
        world_model = _section(root, "world_model")
        vision = _section(root, "vision")
        safety = _section(root, "safety")

        host = str(anyadance.get("host", "127.0.0.1")).strip()
        if not host:
            raise ValueError("anyadance.host must not be empty")

        body_profile = BodyProfile(
            height_m=_finite_float(profile.get("height_m"), 1.50, minimum=0.8, maximum=2.0, name="body_profile.height_m"),
            shoulder_width_m=_finite_float(profile.get("shoulder_width_m"), 0.36, minimum=0.15, maximum=0.8, name="body_profile.shoulder_width_m"),
            shoulder_drop_m=_finite_float(profile.get("shoulder_drop_m"), 0.18, minimum=0.05, maximum=0.5, name="body_profile.shoulder_drop_m"),
            arm_length_m=_finite_float(profile.get("arm_length_m"), 0.58, minimum=0.25, maximum=1.0, name="body_profile.arm_length_m"),
        )
        safety_config = SafetyConfig(
            max_position_abs_m=_finite_float(safety.get("max_position_abs_m"), 3.0, minimum=0.5, maximum=30.0, name="safety.max_position_abs_m"),
            max_y_m=_finite_float(safety.get("max_y_m"), 2.0, minimum=1.0, maximum=25.0, name="safety.max_y_m"),
            max_linear_speed_mps=_finite_float(safety.get("max_linear_speed_mps"), 2.0, minimum=0.1, maximum=10.0, name="safety.max_linear_speed_mps"),
            max_angular_speed_dps=_finite_float(safety.get("max_angular_speed_dps"), 360.0, minimum=30.0, maximum=1440.0, name="safety.max_angular_speed_dps"),
            max_action_duration_ms=_bounded_int(safety.get("max_action_duration_ms"), 5000, minimum=100, maximum=30000, name="safety.max_action_duration_ms"),
        )
        if safety_config.max_y_m > safety_config.max_position_abs_m:
            # 每个轴都会检查位置边界；如果 Y 轴上限高于此值，就会拒绝 .nya
            # 加载器已经限制到该边界的帧。
            raise ValueError(
                "safety.max_y_m must not exceed safety.max_position_abs_m"
            )
        clip_directory = str(clips.get("directory", "motions")).strip()
        if not clip_directory or any(char in clip_directory for char in ("/", "\\", ":")) or clip_directory in {".", ".."}:
            raise ValueError("clips.directory must be a single relative directory name")

        def osc_host(key: str, default: str) -> str:
            value = str(vrchat_osc.get(key, default)).strip()
            if not value or "\x00" in value:
                raise ValueError(f"vrchat_osc.{key} must not be empty")
            return value

        raw_awareness = vrchat_osc.get("awareness_parameters", VrchatOscConfig.awareness_parameters)
        if not isinstance(raw_awareness, (list, tuple)) or len(raw_awareness) > 32:
            raise ValueError("vrchat_osc.awareness_parameters must be an array with at most 32 names")
        awareness_parameters: list[str] = []
        for raw_name in raw_awareness:
            name = str(raw_name).strip()
            if not name or len(name) > 128 or "/" in name or "\x00" in name:
                raise ValueError("vrchat_osc.awareness_parameters contains an invalid parameter name")
            if name not in awareness_parameters:
                awareness_parameters.append(name)
        osc_config = VrchatOscConfig(
            enabled=_boolean(vrchat_osc.get("enabled"), True, name="vrchat_osc.enabled"),
            send_host=osc_host("send_host", "127.0.0.1"),
            send_port=_bounded_int(vrchat_osc.get("send_port"), 9000, minimum=1, maximum=65535, name="vrchat_osc.send_port"),
            listen_host=osc_host("listen_host", "127.0.0.1"),
            listen_port=_bounded_int(vrchat_osc.get("listen_port"), 9001, minimum=1, maximum=65535, name="vrchat_osc.listen_port"),
            allowed_sender=osc_host("allowed_sender", "127.0.0.1"),
            input_pulse_ms=_bounded_int(vrchat_osc.get("input_pulse_ms"), 100, minimum=20, maximum=1000, name="vrchat_osc.input_pulse_ms"),
            parameter_cache_size=_bounded_int(vrchat_osc.get("parameter_cache_size"), 256, minimum=16, maximum=2048, name="vrchat_osc.parameter_cache_size"),
            awareness_parameters=tuple(awareness_parameters),
        )

        multicast_group = str(driver_log.get("multicast_group", "239.255.39.71")).strip()
        try:
            parsed_group = ipaddress.ip_address(multicast_group)
        except ValueError as exc:
            raise ValueError("driver_log.multicast_group must be an IPv4 address") from exc
        if parsed_group.version != 4 or not parsed_group.is_multicast:
            raise ValueError("driver_log.multicast_group must be an IPv4 multicast address")
        interface_host = str(driver_log.get("interface_host", "127.0.0.1")).strip()
        if not interface_host or "\x00" in interface_host:
            raise ValueError("driver_log.interface_host must not be empty")
        driver_log_config = DriverLogConfig(
            enabled=_boolean(driver_log.get("enabled"), True, name="driver_log.enabled"),
            multicast_group=multicast_group,
            listen_port=_bounded_int(driver_log.get("listen_port"), 39571, minimum=1, maximum=65535, name="driver_log.listen_port"),
            interface_host=interface_host,
            stale_after_ms=_bounded_int(driver_log.get("stale_after_ms"), 3000, minimum=100, maximum=60000, name="driver_log.stale_after_ms"),
            history_size=_bounded_int(driver_log.get("history_size"), 64, minimum=8, maximum=512, name="driver_log.history_size"),
            action_timeline_enabled=_boolean(
                driver_log.get("action_timeline_enabled"), False,
                name="driver_log.action_timeline_enabled"),
            action_timeline_path=(
                str(driver_log.get("action_timeline_path", "logs/action_timeline.jsonl")).strip()
                or "logs/action_timeline.jsonl"
            ),
            action_timeline_fps=_finite_float(
                driver_log.get("action_timeline_fps"), 20.0,
                minimum=1.0, maximum=240.0, name="driver_log.action_timeline_fps"),
        )
        primary_input = str(input_config.get("primary", "anyadance")).strip().lower() or "anyadance"
        if primary_input not in {"anyadance", "osc"}:
            raise ValueError("input.primary must be anyadance or osc")
        controller_input_config = ControllerInputConfig(
            primary=primary_input,
            rate_hz=_bounded_int(
                input_config.get("rate_hz"),
                _bounded_int(anyadance.get("rate_hz"), 60, minimum=10, maximum=120, name="anyadance.rate_hz"),
                minimum=10,
                maximum=120,
                name="input.rate_hz",
            ),
            osc_fallback=_boolean(input_config.get("osc_fallback"), True, name="input.osc_fallback"),
            max_hold_ms=_bounded_int(
                input_config.get("max_hold_ms"),
                10000,
                minimum=100,
                maximum=30000,
                name="input.max_hold_ms",
            ),
            emergency_release_ms=_bounded_int(
                input_config.get("emergency_release_ms"),
                50,
                minimum=20,
                maximum=500,
                name="input.emergency_release_ms",
            ),
        )
        autonomy_config = AutonomyConfig(
            manual_arm=_boolean(autonomy.get("manual_arm"), True, name="autonomy.manual_arm"),
            session_ttl_minutes=_bounded_int(
                autonomy.get("session_ttl_minutes"),
                0,
                minimum=0,
                maximum=0,
                name="autonomy.session_ttl_minutes",
            ),
        )
        world_memory_config = WorldMemoryConfig(
            persist_world=_boolean(world_memory.get("persist_world"), True, name="world_memory.persist_world"),
            persist_players=_boolean(world_memory.get("persist_players"), False, name="world_memory.persist_players"),
        )
        world_model_config = WorldModelConfig(
            enabled=_boolean(world_model.get("enabled"), False, name="world_model.enabled"),
            persist=_boolean(world_model.get("persist"), True, name="world_model.persist"),
        )
        navmesh = _section(root, "navmesh")
        navmesh_top = {"world_scale", "expected_baseline_m", "baseline_tol_m", "loop_closure",
                       "mapper", "loop", "prior", "semantic", "memory"}
        for sub in ("mapper", "loop", "prior", "semantic", "memory"):
            if sub in navmesh and not isinstance(navmesh[sub], Mapping):
                raise ValueError(f"navmesh.{sub} must be a table")
        navmesh_config = NavmeshConfig(
            world_scale=_finite_float(navmesh.get("world_scale"), 0.755, minimum=0.05, maximum=20.0, name="navmesh.world_scale"),
            expected_baseline_m=_finite_float(navmesh.get("expected_baseline_m"), 0.126, minimum=0.0, maximum=0.5, name="navmesh.expected_baseline_m"),
            baseline_tol_m=_finite_float(navmesh.get("baseline_tol_m"), 0.01, minimum=0.0, maximum=0.2, name="navmesh.baseline_tol_m"),
            loop_closure=_boolean(navmesh.get("loop_closure"), True, name="navmesh.loop_closure"),
            online=_navmesh_overrides(navmesh, NAVMESH_ONLINE_KEYS, prefix="navmesh", nested=frozenset(navmesh_top)),
            mapper=_navmesh_overrides(_section(navmesh, "mapper"), NAVMESH_MAPPER_KEYS, prefix="navmesh.mapper"),
            loop=_navmesh_overrides(_section(navmesh, "loop"), NAVMESH_LOOP_KEYS, prefix="navmesh.loop"),
            prior=_navmesh_overrides(_section(navmesh, "prior"), NAVMESH_PRIOR_KEYS, prefix="navmesh.prior"),
            semantic=_navmesh_overrides(_section(navmesh, "semantic"), NAVMESH_SEMANTIC_KEYS, prefix="navmesh.semantic"),
            memory=_navmesh_memory(_section(navmesh, "memory")),
        )
        vision_source = str(vision.get("source", "none")).strip().lower() or "none"
        # 兼容旧配置，迁移后不再创建窗口捕捉会话。
        if vision_source == "wgc":
            vision_source = "openvr"
        if vision_source not in {"none", "mss", "dxcam", "desktop_mirror", "openvr", "external"}:
            raise ValueError("vision.source must be none, mss, dxcam, desktop_mirror, openvr, or external")
        capture_backend = str(vision.get("capture", "desktop_mirror")).strip().lower() or "desktop_mirror"
        if capture_backend == "wgc":
            capture_backend = "openvr"
        if capture_backend not in {"desktop_mirror", "mss", "dxcam", "openvr", "external"}:
            raise ValueError("vision.capture must be desktop_mirror, mss, dxcam, openvr, or external")
        local_backend = str(vision.get("local_backend", "openvino")).strip().lower() or "openvino"
        if local_backend not in {"openvino", "none", "external"}:
            raise ValueError("vision.local_backend must be openvino, none, or external")
        def optional_path(name: str) -> str | None:
            raw = vision.get(name)
            if raw is None:
                return None
            value = str(raw).strip()
            if not value:
                return None
            if len(value) > 1024 or "\x00" in value:
                raise ValueError(f"vision.{name} is too long or contains NUL")
            return value
        model_path = optional_path("model_path")
        labels_path = optional_path("labels_path")
        device = str(vision.get("device", "AUTO")).strip() or "AUTO"
        if len(device) > 32 or "\x00" in device:
            raise ValueError("vision.device must be a short non-empty string")
        onnxruntime_cuda = str(
            vision.get("onnxruntime_cuda", "auto")
        ).strip().lower() or "auto"
        if onnxruntime_cuda not in {"auto", "prefer", "disabled"}:
            raise ValueError("vision.onnxruntime_cuda must be auto, prefer, or disabled")
        fallback_backend = str(vision.get("fallback_backend", "none")).strip().lower() or "none"
        if fallback_backend not in {"none", "opencv_hog"}:
            raise ValueError("vision.fallback_backend must be none or opencv_hog")
        semantic_backend = str(vision.get("semantic_backend", cls.vision.semantic_backend)).strip().lower() or cls.vision.semantic_backend
        if semantic_backend not in {"main_llm", "openai_compatible", "none", "external"}:
            raise ValueError(
                "vision.semantic_backend must be main_llm, openai_compatible, none, or external"
            )
        semantic_endpoint = optional_path("semantic_endpoint")
        if semantic_endpoint is not None and not semantic_endpoint.lower().startswith(("http://", "https://")):
            raise ValueError("vision.semantic_endpoint must be an http(s) URL")
        semantic_model = str(vision.get("semantic_model", "gpt-4o-mini")).strip()
        if not semantic_model or len(semantic_model) > 256 or "\x00" in semantic_model:
            raise ValueError("vision.semantic_model must be a short non-empty string")
        dxcam_backend = str(vision.get("dxcam_backend", "auto")).strip().lower() or "auto"
        if dxcam_backend not in {"auto", "dxgi", "winrt"}:
            raise ValueError("vision.dxcam_backend must be auto, dxgi, or winrt")
        shared_box_ratio = _finite_float(
            vision.get("min_box_ratio"),
            0.02,
            minimum=0.0,
            maximum=0.5,
            name="vision.min_box_ratio",
        )
        detector_interval_ms = _bounded_int(
            vision.get("detector_interval_ms"),
            500,
            minimum=0,
            maximum=10000,
            name="vision.detector_interval_ms",
        )
        vision_config = VisionConfig(
            enabled=_boolean(vision.get("enabled"), False, name="vision.enabled"),
            source=vision_source,
            capture=capture_backend,
            local_backend=local_backend,
            model_path=model_path,
            labels_path=labels_path,
            device=device,
            onnxruntime_cuda=onnxruntime_cuda,
            onnxruntime_cuda_device_id=_bounded_int(
                vision.get("onnxruntime_cuda_device_id"),
                0,
                minimum=0,
                maximum=31,
                name="vision.onnxruntime_cuda_device_id",
            ),
            fallback_backend=fallback_backend,
            confidence_threshold=_finite_float(
                vision.get("confidence_threshold"),
                0.35,
                minimum=0.0,
                maximum=1.0,
                name="vision.confidence_threshold",
            ),
            input_width=_bounded_int(
                vision.get("input_width"),
                640,
                minimum=32,
                maximum=4096,
                name="vision.input_width",
            ),
            input_height=_bounded_int(
                vision.get("input_height"),
                640,
                minimum=32,
                maximum=4096,
                name="vision.input_height",
            ),
            horizontal_fov_deg=_finite_float(
                vision.get("horizontal_fov_deg"),
                CAMERA_HORIZONTAL_FOV_DEG,
                minimum=1.0,
                maximum=180.0,
                name="vision.horizontal_fov_deg",
            ),
            max_detections=_bounded_int(
                vision.get("max_detections"),
                64,
                minimum=1,
                maximum=512,
                name="vision.max_detections",
            ),
            min_box_ratio=shared_box_ratio,
            min_box_width_ratio=_axis_box_ratio(
                vision.get("min_box_width_ratio"),
                legacy=shared_box_ratio if "min_box_ratio" in vision else None,
                default=0.008,
                name="vision.min_box_width_ratio",
            ),
            min_box_height_ratio=_axis_box_ratio(
                vision.get("min_box_height_ratio"),
                legacy=shared_box_ratio if "min_box_ratio" in vision else None,
                default=0.02,
                name="vision.min_box_height_ratio",
            ),
            identity_reid_enabled=_boolean(
                vision.get("identity_reid_enabled"),
                True,
                name="vision.identity_reid_enabled",
            ),
            identity_reid_similarity=_finite_float(
                vision.get("identity_reid_similarity"),
                0.90,
                minimum=0.5,
                maximum=0.999,
                name="vision.identity_reid_similarity",
            ),
            identity_reid_margin=_finite_float(
                vision.get("identity_reid_margin"),
                0.04,
                minimum=0.0,
                maximum=0.5,
                name="vision.identity_reid_margin",
            ),
            identity_reid_retention_s=_finite_float(
                vision.get("identity_reid_retention_s"),
                1800.0,
                minimum=1.0,
                maximum=86400.0,
                name="vision.identity_reid_retention_s",
            ),
            identity_reid_max_identities=_bounded_int(
                vision.get("identity_reid_max_identities"),
                128,
                minimum=1,
                maximum=1024,
                name="vision.identity_reid_max_identities",
            ),
            identity_reid_model_path=optional_path("identity_reid_model_path"),
            identity_reid_model_similarity=_finite_float(
                vision.get("identity_reid_model_similarity"),
                0.75,
                minimum=0.5,
                maximum=0.999,
                name="vision.identity_reid_model_similarity",
            ),
            semantic_backend=semantic_backend,
            semantic_endpoint=semantic_endpoint,
            semantic_model=semantic_model,
            semantic_max_per_minute=_bounded_int(
                vision.get("semantic_max_per_minute"),
                30,
                minimum=1,
                maximum=30,
                name="vision.semantic_max_per_minute",
            ),
            semantic_main_llm_min_interval_s=_finite_float(
                vision.get("semantic_main_llm_min_interval_s"),
                12.0,
                minimum=5.0,
                maximum=120.0,
                name="vision.semantic_main_llm_min_interval_s",
            ),
            frame_cache_interval_s=_finite_float(
                vision.get("frame_cache_interval_s"),
                1.0,
                minimum=0.0,
                maximum=30.0,
                name="vision.frame_cache_interval_s",
            ),
            frame_max_width=_bounded_int(
                vision.get("frame_max_width"),
                960,
                minimum=0,
                maximum=3840,
                name="vision.frame_max_width",
            ),
            frame_jpeg_quality=_bounded_int(
                vision.get("frame_jpeg_quality"),
                70,
                minimum=30,
                maximum=95,
                name="vision.frame_jpeg_quality",
            ),
            frame_max_per_minute=_bounded_int(
                vision.get("frame_max_per_minute"),
                10,
                minimum=0,
                maximum=60,
                name="vision.frame_max_per_minute",
            ),
            monitor_index=_bounded_int(
                vision.get("monitor_index"),
                -1,
                minimum=-1,
                maximum=32,
                name="vision.monitor_index",
            ),
            dxcam_device_idx=_bounded_int(
                vision.get("dxcam_device_idx"),
                -1,
                minimum=-1,
                maximum=32,
                name="vision.dxcam_device_idx",
            ),
            dxcam_output_idx=_bounded_int(
                vision.get("dxcam_output_idx"),
                -1,
                minimum=-1,
                maximum=32,
                name="vision.dxcam_output_idx",
            ),
            dxcam_backend=dxcam_backend,
            interval_ms=_bounded_int(
                vision.get("interval_ms"),
                33,
                minimum=10,
                maximum=2000,
                name="vision.interval_ms",
            ),
            queue_size=_bounded_int(
                vision.get("queue_size"),
                1,
                minimum=1,
                maximum=4,
                name="vision.queue_size",
            ),
            detector_threads=_bounded_int(
                vision.get("detector_threads"),
                2,
                minimum=0,
                maximum=32,
                name="vision.detector_threads",
            ),
            detector_interval_ms=detector_interval_ms,
            detector_accelerator_interval_ms=_bounded_int(
                vision.get("detector_accelerator_interval_ms"),
                detector_interval_ms,
                minimum=0,
                maximum=10000,
                name="vision.detector_accelerator_interval_ms",
            ),
            lifecycle_watermark_limit=_bounded_int(
                vision.get("lifecycle_watermark_limit"),
                4096,
                minimum=256,
                maximum=65536,
                name="vision.lifecycle_watermark_limit",
            ),
            window_title=str(vision.get("window_title", "")).strip()[:256],
            window_track_interval_ms=_bounded_int(
                vision.get("window_track_interval_ms"),
                5000,
                minimum=0,
                maximum=60000,
                name="vision.window_track_interval_ms",
            ),
        )
        behavior_config = BehaviorConfig(
            default_crossfade_ms=_bounded_int(
                behavior.get("default_crossfade_ms"),
                400,
                minimum=0,
                maximum=5000,
                name="behavior.default_crossfade_ms",
            ),
            protect_full_body_motion=_boolean(
                behavior.get("protect_full_body_motion"),
                True,
                name="behavior.protect_full_body_motion",
            ),
            prefer_vmd_expressions=_boolean(
                behavior.get("prefer_vmd_expressions"),
                True,
                name="behavior.prefer_vmd_expressions",
            ),
            transition_history_size=_bounded_int(
                behavior.get("transition_history_size"),
                16,
                minimum=4,
                maximum=64,
                name="behavior.transition_history_size",
            ),
        )
        vmc_idle_config = VmcIdleConfig(
            enabled=_boolean(vmc_idle.get("enabled"), True, name="vmc_idle.enabled"),
            listen_host=str(vmc_idle.get("listen_host", "127.0.0.1")).strip(),
            listen_port=_bounded_int(
                vmc_idle.get("listen_port"),
                39539,
                minimum=1,
                maximum=65535,
                name="vmc_idle.listen_port",
            ),
            allowed_sender=str(vmc_idle.get("allowed_sender", "127.0.0.1")).strip(),
            stale_after_ms=_bounded_int(
                vmc_idle.get("stale_after_ms"),
                500,
                minimum=100,
                maximum=5000,
                name="vmc_idle.stale_after_ms",
            ),
            manage_host_output=_boolean(
                vmc_idle.get("manage_host_output"),
                cls.vmc_idle.manage_host_output,
                name="vmc_idle.manage_host_output",
            ),
            host_api_url=str(
                vmc_idle.get("host_api_url", "http://127.0.0.1:48911")
            ).strip(),
            host_api_timeout_seconds=_finite_float(
                vmc_idle.get("host_api_timeout_seconds"),
                3.0,
                minimum=0.2,
                maximum=30.0,
                name="vmc_idle.host_api_timeout_seconds",
            ),
            host_output_host=str(
                vmc_idle.get("host_output_host", "127.0.0.1")
            ).strip(),
            host_send_rate_hz=_bounded_int(
                vmc_idle.get("host_send_rate_hz"),
                60,
                minimum=1,
                maximum=120,
                name="vmc_idle.host_send_rate_hz",
            ),
        )
        if not vmc_idle_config.listen_host or "\x00" in vmc_idle_config.listen_host:
            raise ValueError("vmc_idle.listen_host must not be empty")
        if not vmc_idle_config.allowed_sender or "\x00" in vmc_idle_config.allowed_sender:
            raise ValueError("vmc_idle.allowed_sender must not be empty")
        if not vmc_idle_config.host_api_url or "\x00" in vmc_idle_config.host_api_url:
            raise ValueError("vmc_idle.host_api_url must not be empty")
        if not vmc_idle_config.host_output_host or "\x00" in vmc_idle_config.host_output_host:
            raise ValueError("vmc_idle.host_output_host must not be empty")

        ardy_url = str(ardy.get("service_url", "http://127.0.0.1:2346")).strip()
        if not ardy_url.lower().startswith(("http://", "https://")) or "\x00" in ardy_url:
            raise ValueError("ardy.service_url must be an http(s) URL")
        ardy_prompt = str(ardy.get("default_prompt", "A person stands calmly.")).strip()
        if not ardy_prompt or len(ardy_prompt) > 320 or "\x00" in ardy_prompt:
            raise ValueError("ardy.default_prompt must be a non-empty string up to 320 characters")
        ardy_config = ArdyMotionConfig(
            enabled=_boolean(ardy.get("enabled"), False, name="ardy.enabled"),
            service_url=ardy_url,
            timeout_s=_finite_float(ardy.get("timeout_s"), 3.0, minimum=0.3, maximum=30.0, name="ardy.timeout_s"),
            hmd_stabilize=_boolean(ardy.get("hmd_stabilize"), True, name="ardy.hmd_stabilize"),
            crossfade_ms=_bounded_int(ardy.get("crossfade_ms"), 300, minimum=0, maximum=2000, name="ardy.crossfade_ms"),
            prefetch_lead_s=_finite_float(ardy.get("prefetch_lead_s"), 0.90, minimum=0.1, maximum=1.8, name="ardy.prefetch_lead_s"),
            stale_after_s=_finite_float(ardy.get("stale_after_s"), 1.50, minimum=0.2, maximum=10.0, name="ardy.stale_after_s"),
            default_prompt=ardy_prompt,
            living_idle=_boolean(ardy.get("living_idle"), True, name="ardy.living_idle"),
            living_idle_interval_s=_finite_float(
                ardy.get("living_idle_interval_s"),
                5.5,
                minimum=3.0,
                maximum=120.0,
                name="ardy.living_idle_interval_s",
            ),
        )

        return cls(
            host=host,
            port=_bounded_int(anyadance.get("port"), 39570, minimum=1, maximum=65535, name="anyadance.port"),
            rate_hz=controller_input_config.rate_hz,
            default_duration_ms=_bounded_int(motion.get("default_duration_ms"), 600, minimum=100, maximum=safety_config.max_action_duration_ms, name="motion.default_duration_ms"),
            max_queue_size=_bounded_int(motion.get("max_queue_size"), 8, minimum=1, maximum=64, name="motion.max_queue_size"),
            clip_directory=clip_directory,
            clip_max_file_bytes=_bounded_int(clips.get("max_file_bytes"), 64 * 1024 * 1024, minimum=1024, maximum=256 * 1024 * 1024, name="clips.max_file_bytes"),
            clip_max_frames=_bounded_int(clips.get("max_frames"), 18000, minimum=1, maximum=100000, name="clips.max_frames"),
            clip_max_duration_seconds=_finite_float(clips.get("max_duration_seconds"), 300.0, minimum=0.1, maximum=3600.0, name="clips.max_duration_seconds"),
            behavior=behavior_config,
            vmc_idle=vmc_idle_config,
            ardy=ardy_config,
            vrchat_osc=osc_config,
            driver_log=driver_log_config,
            input=controller_input_config,
            autonomy=autonomy_config,
            world_memory=world_memory_config,
            world_model=world_model_config,
            navmesh=navmesh_config,
            vision=vision_config,
            profile=body_profile,
            safety=safety_config,
        )


@dataclass(frozen=True)
class BackendConnectionConfig:
    """插件外壳连接独立身体后端的配置。

    - ``external``：插件外壳与后端完全解耦，仅通过 HTTP 连向已独立运行的
      ``backend/process.py``，不拉起也不关闭后端进程，支持后端随时重启自动重连。
    - ``managed``：旧式托管模式，由插件在启动时自行拉起本地子进程。
    """

    mode: str = "external"
    url: str = "http://127.0.0.1:48912"
    token: str = "dev"
    health_timeout_s: float = 1.5


@dataclass(frozen=True)
class ChatboxRelayConfig:
    """把宿主对话轮转发到 VRChat 聊天框。

    只转发角色真正说出口的那句（``turn_type == "proactive_reply"``）。宿主往
    conversations store 里同时抄了「她收到的指令」和「她说出的回复」两类记录，
    指令是输入而不是发言——转发它等于把用户私聊内容广播给周围所有玩家。
    """

    enabled: bool = True
    poll_interval_s: float = 1.0
    max_count: int = 20
    max_chars: int = 144
    # 只显示「谁在说话」这一个前缀。VRChat 聊天框上限 144 字符，前缀每多一个
    # 字符就少一个字符的正文；默认关掉，让正文自己占满额度。
    include_speaker: bool = False


@dataclass(frozen=True)
class PluginConfig(BodyConfig):
    """兼容旧插件和托管模式。独立后端只使用 BodyConfig。"""

    vmc_idle: VmcIdleConfig = VmcIdleConfig()
    vision: VisionConfig = VisionConfig()
    backend: BackendConnectionConfig = BackendConnectionConfig()
    chatbox_relay: ChatboxRelayConfig = ChatboxRelayConfig()

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "PluginConfig":
        body = super().from_mapping(data)
        root = data or {}
        backend = _section(root, "backend")
        chatbox_relay = _section(root, "chatbox_relay")
        backend_mode = str(backend.get("mode", "external")).strip().lower() or "external"
        if backend_mode not in {"external", "managed"}:
            raise ValueError("backend.mode must be 'external' or 'managed'")
        backend_url = str(backend.get("url", "http://127.0.0.1:48912")).strip().rstrip("/")
        if not backend_url.lower().startswith(("http://", "https://")) or "\x00" in backend_url:
            raise ValueError("backend.url must be an http(s) URL")
        backend_token = str(backend.get("token", "dev")).strip()
        if not backend_token or "\x00" in backend_token:
            raise ValueError("backend.token must not be empty")
        backend_config = BackendConnectionConfig(
            mode=backend_mode,
            url=backend_url,
            token=backend_token,
            health_timeout_s=_finite_float(
                backend.get("health_timeout_s"),
                1.5,
                minimum=0.2,
                maximum=15.0,
                name="backend.health_timeout_s",
            ),
        )

        chatbox_relay_config = ChatboxRelayConfig(
            enabled=_boolean(chatbox_relay.get("enabled"), True, name="chatbox_relay.enabled"),
            poll_interval_s=_finite_float(
                chatbox_relay.get("poll_interval_s"),
                1.0,
                minimum=0.2,
                maximum=30.0,
                name="chatbox_relay.poll_interval_s",
            ),
            # 轮询拉回的历史条数。取值要盖得住一次慢轮询期间积累的记录，否则
            # 中间那句会被永久跳过——游标只会前进，不会回补。
            max_count=_bounded_int(
                chatbox_relay.get("max_count"),
                20,
                minimum=1,
                maximum=200,
                name="chatbox_relay.max_count",
            ),
            # 上限跟着 VRChat /chatbox/input 的硬限制走，不能放宽：超过 144 字符
            # 的那句会被 send_chatbox 直接拒掉，转发器只能截断或丢弃。
            max_chars=_bounded_int(
                chatbox_relay.get("max_chars"),
                144,
                minimum=1,
                maximum=144,
                name="chatbox_relay.max_chars",
            ),
            include_speaker=_boolean(
                chatbox_relay.get("include_speaker"),
                False,
                name="chatbox_relay.include_speaker",
            ),
        )

        return replace(body, backend=backend_config, chatbox_relay=chatbox_relay_config)
