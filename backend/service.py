"""由独立 AnyaDance 后端进程持有的运行时。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, replace
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .host_vmc import HostVmcController

from .adapters import (
    ActionTimeline,
    BodyCommand,
    BodyConfig,
    BodyScheduler,
    ClipLibrary,
    DriverLogListener,
    VmcIdleRelay,
    VrchatOscBridge,
    resolve_expression,
)
from .cognition import CognitionRuntime
from .autonomy import AutonomyRuntime
from .navigator import LocalNavigator
from .openvr_source import OpenVRFrameSource
from .vision import (
    cap_openmp_threads,
    configure_opencv_threads,
    preload_inference_runtime,
    DesktopMirrorFrameSource,
    DxcamFrameSource,
    find_window_region,
    FrameDetector,
    FrameSource,
    OpenVinoLocalDetector,
    OpenAICompatibleSemanticBackend,
    MssFrameSource,
    VisionObservation,
    VisionRuntime,
    VisionWorker,
    WindowTrackedFrameSource,
)
from .world_state import WorldStateStore
from .world_model import WorldModel
from .vrchat_log import VRChatLogWatcher
from .ardy_bridge import (
    ArdyMotionBridge,
    ArdyRuntimeSettings,
    CompositeIdleSource,
    MotionContext,
    sanitize_inline_motion_prompt,
)
from .nav_memory import NavMemoryStore, config_from_plugin as nav_memory_config, world_dir_name
from .nav_online import OnlineNavConfig, OnlineNavigator
from .nav_prior import prior_meta
from .locomotion import (
    ArdyMotionSample,
    LocomotionController,
    LocomotionDecision,
    LocomotionMode,
    MotionFeedbackSample,
    NavLocomotionSnapshot,
    SchedulerHeadingSample,
    VALID_LOCOMOTION_MODES,
    max_safe_speed_for_distance,
    stopping_distance_m,
    vrc_axis_to_speed_mps as _loco_axis_to_speed_mps,
    vrc_speed_mps_to_axis as _loco_speed_mps_to_axis,
)
from .blackboard import BodyBlackboard
from .executive import EmbodiedExecutive, ExecutiveSettings


_VMC_CALIBRATION_RETRY_SECONDS = 5.0
# 宿主输出 rawRestPose 帧的时长，与 host_vmc 的 duration_sec 默认值一致。握手返回即
# 受理，但基准要等合格的 T Pose 帧到达才锁上（vmc_idle 要过解剖学校验），本线程得等过
# 这个窗口才能判断基准有没有真的锁上；否则 needs_recalibration() 在帧到达前恒为真，
# 会退化成紧循环。
_VMC_T_POSE_WINDOW_SECONDS = 2.0
# 基准已就绪时的空转间隔。宿主暂停或 VMC 输出重启会清空基准，本线程要在那之后
# 主动补一次 T Pose，所以它必须比首次校准活得久。
_VMC_CALIBRATION_IDLE_POLL_SECONDS = 1.0
_WORLD_GATE_BYPASS_ACTIONS = frozenset({"stop", "disable", "reset", "cancel"})
# 手掌朝向由 motion.palm_rotation 解析，非法值在调度线程上抛 ValueError。
# 那时 submit() 早已返回 accepted=true，所以要在入队前挡下来。
_PALM_ORIENTATIONS = frozenset({"neutral", "forward", "down", "inward"})
_PALM_ACTIONS = frozenset({"arm_pose", "move_hand"})
_OSC_AXIS_MIN = -1.0
_OSC_AXIS_MAX = 1.0
_OSC_DURATION_MIN_MS = 100
_OSC_DURATION_MAX_MS = 10000


def _env_flag(name: str, default: bool = False) -> bool:
    """环境变量开关：1/true/yes/on 为真；未设置或空串取 default。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _emit_event(event: str, **fields: Any) -> None:
    """拆卸/退出路径的结构化事件日志（stderr，JSON 一行）。

    为什么不走 self.logger：standalone 模式（backend/process.py）根本不注入 logger，
    那里 self.logger 恒为 None —— 2880 行那条注释记的正是同一类事故（警告彻底消失）。
    而「关机为什么慢、卡在哪一步」只有这条路径能说清楚，不能依赖一个可能为 None 的
    对象，也不能依赖还没配置的 logging。
    """
    try:
        print(
            json.dumps({"event": event, **fields}, ensure_ascii=False),
            file=sys.stderr,
            flush=True,
        )
    except (OSError, ValueError, TypeError):
        pass

# OSC 前进轴满轴对应的实际移动速度（m/s）。方案 v3 §9.1 的速度平台实测：
# 前进/后退众数 4.0-4.1、p99 4.00，所以满轴推杆就是 4.0 m/s。
# ⚠️ 这是**世界米/秒**，而 nav_follow 的 forward 是 0..1 的轴值 —— 两者差一个系数，
# 混用会把「策略比跟随器慢 16 倍」看成「慢 4 倍」（剖析 §15.17 就踩过这个）。
_OSC_FULL_AXIS_MPS = 4.0

_OSC_HOLD_MIN_MS = 20
_OSC_HOLD_MAX_MS = 1000
# 满舵转向速度。把 (horizontal, duration_ms) 这套摇杆语义换算成角度：
# horizontal=1.0 保持 500ms 就是 90°。调度器还会按 safety.max_angular_speed_dps
# 再限一次速，这个常数只决定「一条指令要转多少」。
TURN_SPEED_DPS = 180.0
# 叠框编号只供人和多模态模型在单帧内选择。映射短期留在内存，让主 LLM
# 思考数秒后仍能提交 T1/T2；真正执行前还会重新确认稳定 ID 当前可见。
_TARGET_REF_CACHE_TTL_S = 60.0
_TARGET_REF_CACHE_LIMIT = 16
# 这只是把主 LLM 的离散空间选择映射为一条短转向；它不是人物选择器，不能
# 携带或推导 target_id。
_WANDER_DIRECTION_TURN_DEG = {
    "left": 25.0,
    "forward": 0.0,
    "right": -25.0,
}
# 本地检测器只产出人形轨迹，world.entities 里永远不会出现海报、屏幕、家具这类
# 静态物体。主 LLM 可以在画面里看见它们并提交分类，但 SemanticCandidateCache
# 的分类只能作为属性附着到本地检测已有的框上（见 vision.enrich_observation），
# 造不出新实体——所以对这类目标建语义任务必然以 semantic_target_not_found 收场，
# 白烧一张图还让模型误以为在等确认。这里提前识别出来，改走方位角闲逛。
_HUMANOID_SELECTOR_TYPES = frozenset(
    {"npc", "player", "avatar", "person", "humanoid"}
)


def _selector_is_locally_detectable(selector: Mapping[str, Any] | None) -> bool:
    """selector 描述的目标本地检测器能否产出实体框。

    只有人形类别能被确认。``object`` 和空类别都不行：前者明确指向非人物体，
    后者只有标签没有类别，无法保证落在人形轨迹上。
    """
    if not isinstance(selector, Mapping):
        return False
    semantic_type = str(selector.get("semantic_type") or "").strip().lower()
    return semantic_type in _HUMANOID_SELECTOR_TYPES



def _effective_detector_interval_ms(config: Any, detector: Any | None) -> int:
    """按实际推理设备选择检测间隔，未知状态一律走 CPU 安全值。"""
    fallback = max(0, int(config.detector_interval_ms))
    if detector is None:
        return fallback
    try:
        status = detector.status()
    except Exception:
        return fallback
    if not isinstance(status, Mapping):
        return fallback
    runtime = str(status.get("runtime") or "").strip().lower()
    resolved = str(status.get("resolved_device") or "").split(".", 1)[0].upper()
    accelerated = (
        runtime == "openvino" and resolved in {"GPU", "NPU"}
    ) or (
        runtime == "onnxruntime_cuda" and resolved == "CUDA"
    )
    if accelerated:
        return max(0, int(config.detector_accelerator_interval_ms))
    return fallback


def _osc_axis_value(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(numeric) or not _OSC_AXIS_MIN <= numeric <= _OSC_AXIS_MAX:
        raise ValueError(f"{name} must be between {_OSC_AXIS_MIN:g} and {_OSC_AXIS_MAX:g}")
    return numeric


def _controller_value(value: Any, name: str) -> float:
    """归一化扳机/握把数值（AnyaDance 协议范围为 0..1）。"""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return numeric


def _osc_duration_ms(value: Any, default: int, name: str = "duration_ms") -> int:
    if value is None:
        value = default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if (
        not math.isfinite(numeric)
        or not numeric.is_integer()
        or not _OSC_DURATION_MIN_MS <= numeric <= _OSC_DURATION_MAX_MS
    ):
        raise ValueError(
            f"{name} must be an integer between {_OSC_DURATION_MIN_MS} and {_OSC_DURATION_MAX_MS}"
        )
    return int(numeric)


def _osc_hold_ms(value: Any, default: int) -> int:
    if value is None:
        value = default
    if isinstance(value, bool):
        raise ValueError("hold_ms must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("hold_ms must be an integer") from exc
    if (
        not math.isfinite(numeric)
        or not numeric.is_integer()
        or not _OSC_HOLD_MIN_MS <= numeric <= _OSC_HOLD_MAX_MS
    ):
        raise ValueError(
            f"hold_ms must be an integer between {_OSC_HOLD_MIN_MS} and {_OSC_HOLD_MAX_MS}"
        )
    return int(numeric)


def _controller_hold_ms(value: Any, default: int, maximum: int) -> int:
    if value is None:
        value = default
    if isinstance(value, bool):
        raise ValueError("hold_ms must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("hold_ms must be an integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or not 20 <= numeric <= maximum:
        raise ValueError(f"hold_ms must be an integer between 20 and {maximum}")
    return int(numeric)


# 实测 VRChat OSC 模拟摇杆曲线（直连 9000/9001 实测精确到 4 位小数）：
# - 死区严格为 |axis| <= 0.10；超出死区后完全线性：v = v_max * (|axis| - 0.10) / 0.90；
# - 标准世界满轴移速：前后 4.00 m/s、左右横移 3.00 m/s（运行中按稳态 OSC 速度慢速 EMA 自动适配任意世界）。
_VRC_AXIS_DEADZONE = 0.10
_VRC_DEFAULT_FWD_MAX_MPS = 4.00
_VRC_DEFAULT_RIGHT_MAX_MPS = 3.00
# ARDY 根速度反驱线性摇杆参数：
# - 前馈 60 ms 精确抵消实测 VRChat 50 Hz 连续摇杆约 60 ms（3 帧）相位滞后；
# - 每次发送携带 120 ms 死人保护 TTL，即便跟随线程异常阻塞 VRChat 也会在 120 ms 内自动归零。
_ARDY_VEL_DRIVE_LEAD_S = 0.06
# 停步减速阶段 VRChat 胶囊体自身存在 ~120-150 ms 惯性滑行滞后：前馈拉长至 140 ms 并在 <= 0.20 m/s 干脆松杆，
# 让 VRChat 自身惯性刚好吸收最后几厘米并在 ARDY 落脚瞬间精准归零，彻底消灭停下后的冰面滑行。
_ARDY_VEL_DRIVE_BRAKE_LEAD_S = 0.14
_ARDY_VEL_DRIVE_BRAKE_CUTOFF_MPS = 0.20
_ARDY_VEL_DRIVE_PERIOD_S = 0.02
_ARDY_VEL_DRIVE_AXIS_TTL_S = 0.12
# 起步等待宽限 3.50 s：覆盖首次 waypoints 编译 / GPU 瞬时抖动 / runaway seed 重试（~0.8–2.8 s），
# 确保 ARDY 真正迈步才推摇杆（消灭站立平推滑冰）；若 motion-service 离线仍 0 ms 切回开环 OSC 防死锁。
_ARDY_VEL_DRIVE_START_GRACE_S = 3.50
_ARDY_VEL_DRIVE_FALLBACK_MAX_MPS = 1.00
# 正常停步减速尾迹上限 1.65 s：覆盖 ~0.30 s GPU 推理尾段 + ~1.1 s 自然收脚步（双脚停稳即提前退出；急停 stop_movement 与近障仍 0 ms 硬清零）。
_ARDY_VEL_DRIVE_DECEL_TAIL_MAX_S = 1.65


def vrc_axis_to_speed_mps(
    axis: float,
    max_speed_mps: float,
    deadzone: float = _VRC_AXIS_DEADZONE,
) -> float:
    """将 VRChat 模拟摇杆输入 ``[-1, 1]`` 按死区与满轴速度换算为期望世界移速（m/s）。"""
    mag = abs(float(axis))
    if mag <= deadzone or max_speed_mps <= 1e-6:
        return 0.0
    eff = min(1.0, (mag - deadzone) / max(1e-6, 1.0 - deadzone))
    return math.copysign(eff * float(max_speed_mps), axis)


def vrc_speed_mps_to_axis(
    speed_mps: float,
    max_speed_mps: float,
    deadzone: float = _VRC_AXIS_DEADZONE,
) -> float:
    """将目标世界移速（m/s）反解为带死区补偿的 VRChat 线性摇杆值 ``[-1, 1]``。"""
    mag = abs(float(speed_mps))
    if mag < 0.04 or max_speed_mps <= 1e-6:
        return 0.0
    eff = min(1.0, mag / float(max_speed_mps))
    axis_mag = deadzone + (1.0 - deadzone) * eff
    return math.copysign(min(1.0, axis_mag), speed_mps)


@dataclass
class _LocomotionIntent:
    """ARDY 根速度闭环驱动期间的上层移动意图（由 set_locomotion 写入，50 Hz 跟随环消费）。"""

    vertical: float
    horizontal: float
    duration_s: float
    duration_ms: float
    created_at: float
    started_at: float
    expires_at: float
    awaiting_walk_start: bool = False
    entered_walking: bool = False
    navigation: bool = False
    peak_fwd_mps: float = 0.0
    peak_right_mps: float = 0.0


@dataclass
class _DecelTail:
    """正常到达/定时走位结束后的有界减速尾迹（严禁加速超速，近障或急停立即 0 ms 清空）。"""

    started_at: float
    sign_fwd: float
    sign_right: float
    max_fwd_mps: float
    max_right_mps: float
    low_vel_since: float = 0.0
    navigation: bool = False
    path_chase: bool = False
    late_ramped: bool = False
    last_out_fwd_mps: float = 0.0
    last_out_right_mps: float = 0.0
    remaining_budget_m: float | None = None
    consumed_m: float = 0.0
    last_step_t: float = 0.0


class _DryRunDatagramTransport:
    """只记录帧数、不触碰网络的调度器传输层。"""

    local_port = None

    def __init__(self) -> None:
        self.sent_packets = 0

    def send(self, _payload: bytes, _target: tuple[str, int]) -> None:
        self.sent_packets += 1

    def close(self) -> None:
        return


class UnknownSnapshotField(ValueError):
    """snapshot(fields=...) 收到未知字段名；仅该异常应对应 HTTP 400。"""


class BackendService:
    """在插件进程之外持有所有长期运行的身体与视觉资源。"""

    @property
    def _http_client_addr(self) -> str | None:
        return getattr(self._http_context, "client_addr", None)

    @_http_client_addr.setter
    def _http_client_addr(self, value: str | None) -> None:
        self._http_context.client_addr = value

    def __init__(
        self,
        config_data: Mapping[str, Any],
        config_dir: str | Path,
        *,
        state_dir: str | Path | None = None,
        logger: Any = None,
        dry_run: bool = False,
        vision_source: FrameSource | None = None,
        vision_detector: FrameDetector | None = None,
        vision_source_factory: Callable[[], FrameSource] | None = None,
        vrchat_log_dir: str | Path | None = None,
    ) -> None:
        self.config = BodyConfig.from_mapping(config_data)
        self.config_dir = Path(config_dir)
        self._vrchat_log_dir = vrchat_log_dir
        self.vrchat_log: VRChatLogWatcher | None = None
        # 运行时写盘一律走 state_dir，绝不落回 config_dir。宿主把安装目录当成包
        # 内容的指纹：start_plugin 先比对 plugin.meta.json 里的 source_files，一
        # 致就直接用打包期算好的元数据，不一致就回落到起一个 worker 子进程去真
        # import 一遍插件。我们往安装目录写下一个 world_memory.json，文件集就对
        # 不上了——于是装完的第一次启动走快路径正常，插件自己跑一轮把目录写脏之
        # 后，后续每次启动都改走 worker，而那条路在本机必崩（见下）。
        #
        # worker 崩的是宿主的锅，但我们躲得开：父进程按 UTF-8 写请求，子进程的
        # sys.stdin 在 cp936 机器上是 gbk/surrogateescape，于是 body.toml 里
        # [plugin.entries] 的中文被解成孤立代理对；worker 回写结果时那句
        # .encode("utf-8") 正好落在它 except BaseException 的外面，UnicodeEncodeError
        # 直接掀掉进程，stderr 又已重定向到 devnull——宿主只看到 "worker exited
        # with code 1"，一路压扁成 "start_plugin failed"。不写脏目录，就永远走
        # 不到那条路径。
        self.state_dir = Path(state_dir) if state_dir is not None else self.config_dir
        self.logger = logger
        self.dry_run = bool(dry_run)
        # numpy/cv2 此时已由顶层导入链加载，环境变量只对之后新加载的 OpenMP 运行时有效；
        # 这里通过已加载模块句柄做运行时收口（OpenBLAS 只下调、绝不加载新 DLL），并
        # 统一设置进程级 OpenCV 线程池（SGBM/ORB/resize/DNN 共用）。
        self._openmp = cap_openmp_threads(self.config.vision.detector_threads)
        self._opencv_threads = configure_opencv_threads(self.config.vision.opencv_threads)
        if self.config.vision.opencv_threads > 0 and not self._opencv_threads.get("applied"):
            self.logger.warning(
                "OpenCV thread configuration was not applied (%s): %s",
                self.config.vision.opencv_threads, self._opencv_threads.get("error"),
            )
        # 同样必须早于建采集源：WinRT/WGC 会话的 is_border_required 只在
        # duplicator 的 __post_init__ 里读一次环境变量，相机建完再设就没用了。
        # 不设时 WGC 会沿屏幕外沿画一圈黄色捕获指示框（Windows 的采集提示），
        # 而且这条路径本身就比 DXGI 重。dxcam 仅在环境变量显式给值时才去设这个
        # 属性，所以默认值得由我们补上；用户已显式设置时不覆盖，Windows 拒绝
        # 该请求时 dxcam 只记一条警告，不影响采集。
        os.environ.setdefault("DXCAM_WINRT_BORDER_REQUIRED", "0")
        # 也必须早于建采集源，而且理由更硬：dxcam[winrt] 会把
        # winrt.windows.graphics.* 的 C++/WinRT 扩展拉进进程，之后
        # ``import onnxruntime`` 就会卡 4.3 秒再报 DLL 初始化失败(1114)。
        # 顺序是单向的——ORT 先进来则两者共存无碍。详见
        # ``preload_inference_runtime``。
        self._ort_preload = preload_inference_runtime()
        if not self._ort_preload["ok"] and self.logger is not None:
            self.logger.warning(
                "ONNX Runtime 预热失败，检测器将不可用：%s", self._ort_preload["error"]
            )
        # FrameSource 持有操作系统句柄，调用 ``close()`` 后刻意不再复用。
        # 为已配置的来源保留工厂，使视觉停止/启动接口可以销毁并重新创建句柄。
        # 注入的来源只保证一个生命周期；测试或旁路进程可显式提供工厂来重复创建。
        self._vision_source_factory = vision_source_factory
        self._mirror_lock = threading.RLock()
        self._vision_source_external = vision_source is not None and vision_source_factory is None
        self._vision_stop_reason = "not_configured"
        if vision_source is None:
            vision_source = self._build_configured_vision_source()
        self._vision_source = vision_source
        if vision_detector is None and self.config.vision.enabled and self.config.vision.local_backend == "openvino":
            configured_model = self.config.vision.model_path or os.getenv("VRC_OPENVINO_MODEL")
            configured_labels = self.config.vision.labels_path or os.getenv("VRC_OPENVINO_LABELS")
            # body.toml 中的路径相对于后端配置目录，而不是进程工作目录。
            # 未配置路径时，环境变量覆盖仍保持历史上的绝对/相对路径行为。
            if configured_model and not Path(configured_model).is_absolute() and self.config.vision.model_path:
                configured_model = str(self.config_dir / configured_model)
            if configured_labels and not Path(configured_labels).is_absolute() and self.config.vision.labels_path:
                configured_labels = str(self.config_dir / configured_labels)
            configured_reid_model = self.config.vision.identity_reid_model_path
            if configured_reid_model and not Path(configured_reid_model).is_absolute():
                configured_reid_model = str(self.config_dir / configured_reid_model)
            vision_detector = OpenVinoLocalDetector(
                model_path=configured_model,
                labels_path=configured_labels,
                device=self.config.vision.device,
                onnxruntime_cuda=self.config.vision.onnxruntime_cuda,
                onnxruntime_cuda_device_id=self.config.vision.onnxruntime_cuda_device_id,
                confidence_threshold=self.config.vision.confidence_threshold,
                input_width=self.config.vision.input_width,
                input_height=self.config.vision.input_height,
                horizontal_fov_deg=self.config.vision.horizontal_fov_deg,
                max_detections=self.config.vision.max_detections,
                min_box_ratio=self.config.vision.min_box_ratio,
                min_box_width_ratio=self.config.vision.min_box_width_ratio,
                min_box_height_ratio=self.config.vision.min_box_height_ratio,
                identity_reid_enabled=self.config.vision.identity_reid_enabled,
                identity_reid_similarity=self.config.vision.identity_reid_similarity,
                identity_reid_margin=self.config.vision.identity_reid_margin,
                identity_reid_retention_s=self.config.vision.identity_reid_retention_s,
                identity_reid_max_identities=self.config.vision.identity_reid_max_identities,
                identity_reid_model_path=configured_reid_model,
                identity_reid_model_similarity=self.config.vision.identity_reid_model_similarity,
                fallback_backend=self.config.vision.fallback_backend,
                intra_op_threads=self.config.vision.detector_threads,
            )
        vision_semantic: Any | None = None
        if self.config.vision.enabled and self.config.vision.semantic_backend == "openai_compatible":
            endpoint = (
                os.getenv("VRC_VLM_ENDPOINT")
                or os.getenv("OPENAI_BASE_URL")
                or self.config.vision.semantic_endpoint
            )
            model = (
                os.getenv("VRC_VLM_MODEL")
                or os.getenv("OPENAI_VLM_MODEL")
                or self.config.vision.semantic_model
                or "gpt-4o-mini"
            )
            api_key = os.getenv("VRC_VLM_API_KEY") or os.getenv("OPENAI_API_KEY")
            if endpoint:
                vision_semantic = OpenAICompatibleSemanticBackend(
                    endpoint=endpoint,
                    model=model,
                    api_key=api_key,
                    max_per_minute=self.config.vision.semantic_max_per_minute,
                    # 显式传：限流窗口与 status().last_call_age_ms 必须和 VisionRuntime 同域。
                    clock=time.perf_counter,
                )
        self.clip_library = ClipLibrary(self.config_dir / self.config.clip_directory, self.config)
        # W1 世界身份子系统。身份会落盘（`<state_dir>/world_identity.json`）：重启后自动沿用
        # **用户显式设过**的值并标 `restored`；系统仍不猜世界（见 world_model 模块 docstring）。
        # 具体启停由 /worldmodel/start|stop 接口驱动，不随后端 service.start() 自动拉起。
        self.world_model = WorldModel(
            enabled=self.config.world_model.enabled,
            persist=self.config.world_model.persist,
            state_dir=self.state_dir,
        )
        self.world_state = WorldStateStore(
            lifecycle_watermark_limit=self.config.vision.lifecycle_watermark_limit,
            # 显式传：store 的 observed_at 要和 vision 侧同域（否则 ingest 的 clamp 会吞掉偏差）。
            clock=time.perf_counter,
            persistence_path=self.state_dir / "world_memory.json",
            # 除非调用方明确提供该配置段，否则隔离库/测试调用方。独立运行的
            # body.toml 会启用持久化配置段。
            persist_world=self.config.world_memory.persist_world and "world_memory" in config_data,
            persist_players=self.config.world_memory.persist_players and "world_memory" in config_data,
        )
        effective_detector_interval_ms = _effective_detector_interval_ms(
            self.config.vision, vision_detector
        )
        self.vision = VisionRuntime(
            self.world_state,
            detector=vision_detector,
            semantic=vision_semantic,
            main_llm_semantic=(self.config.vision.semantic_backend == "main_llm"),
            main_llm_min_interval_s=self.config.vision.semantic_main_llm_min_interval_s,
            observation_callback=self._on_vision_observation,
            detect_interval_s=effective_detector_interval_ms / 1000.0,
            cpu_detect_interval_s=self.config.vision.detector_interval_ms / 1000.0,
            frame_cache_interval_s=self.config.vision.frame_cache_interval_s,
            frame_cache_max_width=self.config.vision.frame_max_width,
            frame_cache_quality=self.config.vision.frame_jpeg_quality,
        )
        self.vision_worker: VisionWorker | None = None
        if self.config.vision.enabled and vision_source is not None:
            self.vision_worker = self._new_vision_worker(vision_source)
            self._vision_stop_reason = "configured"
            # 后端进程尚未启动 worker，不要把持久化或最近的世界数据当成新帧暴露。
            self.vision.set_capture_state(False, "not_started")
        else:
            self.vision.set_capture_state(
                False,
                "disabled_in_config" if not self.config.vision.enabled else "not_configured",
            )
        self.scheduler: BodyScheduler | None = None
        self.osc: VrchatOscBridge | None = None
        self.driver_log: DriverLogListener | None = None
        # 动作时间轴（路线历史通道）。默认不启用：config.driver_log.action_timeline_enabled
        # 为 False 时它就是 None，所有接线点退化成 no-op，行为与它出现之前完全一致。
        self.action_timeline: ActionTimeline | None = None
        self.vmc_idle: VmcIdleRelay | None = None
        self.ardy: ArdyMotionBridge | None = None
        self._last_locomotion_stop_mono: float = 0.0
        # 档位 B（静止起步同步预热）：从完全静止首次发移动指令时，提前写入目标速度前瞻并唤醒 ARDY
        # 生成真实首步，再向 VRChat 发移动轴（上限 340 ms 对齐 LAS2 并发时的 ~320 ms 推理耗时，
        # ARDY 一切出待机即刻提前返回，使迈脚与位移 0 ms 咬合）；持续行走/导航/急停均 0 ms 延迟。
        self._locomotion_start_anticipation_ms: int = 340
        self._locomotion_prewarm: tuple[float, float, float] | None = None
        # VRChat 模拟摇杆满轴世界移速（m/s）：按实测死区 0.10 + 线性斜率标定（默认 4.00 / 3.00 m/s），
        # 运行中持续用稳态 OSC VelocityZ/X 慢速 EMA 自动校准，适配不同世界移速。
        self._vrc_fwd_max_mps: float = _VRC_DEFAULT_FWD_MAX_MPS
        self._vrc_right_max_mps: float = _VRC_DEFAULT_RIGHT_MAX_MPS
        # ARDY 瞬时根速度闭环反驱 VRChat 线性摇杆状态（50 Hz 跟随线程 + 急停立即硬清零）。
        self._ardy_vel_drive_enabled: bool = True
        self._vel_drive_lock = threading.RLock()
        self._vel_drive_stop = threading.Event()
        self._vel_drive_wakeup = threading.Event()
        self._vel_drive_thread: threading.Thread | None = None
        self._locomotion_intent: _LocomotionIntent | None = None
        self._locomotion_decel_tail: _DecelTail | None = None
        self._vel_drive_last_axes: tuple[float, float] = (0.0, 0.0)
        self._vel_drive_last_ardy_vel: tuple[float, float] = (0.0, 0.0)
        self._vel_drive_nonzero_since: float = 0.0
        self._navmesh_safety_fault: str | None = None
        self._last_explicit_zero_vel_perf: float | None = None
        self._unified_nav_snapshot: NavLocomotionSnapshot | None = None
        self._unified_last_turn_sent_deg: float = 0.0
        self._unified_in_hard_stop: bool = False
        self._unified_last_regime_key: tuple[int, str, bool, bool] | None = None
        self._stop_cal_pending: tuple[str, float, list[tuple[float, float]]] | None = None
        _raw_loco_mode = str(os.getenv("VRC_NAVMESH_LOCOMOTION_MODE") or "unified").strip().lower()
        _init_loco_mode: LocomotionMode = (
            _raw_loco_mode if _raw_loco_mode in VALID_LOCOMOTION_MODES else "unified"  # type: ignore[assignment]
        )
        self._locomotion_controller = LocomotionController(
            mode=_init_loco_mode,
            vrc_fwd_max_mps=self._vrc_fwd_max_mps,
            vrc_right_max_mps=self._vrc_right_max_mps,
        )
        self._locomotion_cmd_started_mono: float = 0.0
        self._prev_osc_vfwd: float = 0.0
        self._prev_osc_vright: float = 0.0
        # 原地转身协同参数：ARDY 在线且原地转身时，将调度器转速从 360°/s 限到平稳真人步频 ~95°/s，
        # 配合 heading_only 约束与预热，避免高速转盘甩转或离心侧倾。
        self._ardy_standing_turn_speed_dps: float = 95.0
        # 统一预停提前量（匹配 LAS2 并发时 ~320 ms 推理耗时）：
        # - 定时行走（duration_ms >= 700）：剩余 <= 320 ms 时提前触发 idle 收步，避免摇杆松开后多踏空气；
        # - 原地转身：剩余角度进入末段减速区（~23°，含平滑减速约剩余 0.38 s）时提前触发 idle 收势，
        #   让新待机段刚好在转速归零瞬间落地，彻底消除停转后延迟 300 ms 才切换的顿挫。
        self._ardy_walk_pre_stop_lead_ms: float = 320.0
        self._ardy_turn_pre_stop_lead_s: float = 0.24
        self._locomotion_cmd_duration_ms: float = 0.0
        self._turn_prewarm: tuple[float, float] | None = None
        self._nav_turn_rate_rps: float = 0.0
        self._nav_turn_last_mono: float = 0.0
        self._nav_turn_wait_since: float = 0.0
        self._nav_turn_zero_omega_since: float = 0.0
        self._nav_curve_yaw_rps: float = 0.0
        self._nav_curve_last_mono: float = 0.0
        self._locomotion_stop_gen: int = 0
        self._expression_generation: int | None = None
        self._expression_block: str | None = None
        self._locomotion_stop_event = threading.Event()
        self._idle_source: CompositeIdleSource | None = None
        self.host_vmc: HostVmcController | None = None
        self._vmc_calibration_stop = threading.Event()
        self._vmc_calibration_thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._target_ref_cache: dict[int, dict[str, Any]] = {}
        # 主 LLM 只负责一次语义选择；选择完成后由后端自动接续本地导航，避免
        # 让模型再复制稳定 ID、再发一次“走过去”，从而把行为做成遥控器。
        self._pending_semantic_intent: dict[str, Any] | None = None
        self._started = False
        self._last_error: str | None = None
        self._expression_side_count = 0
        self._motion_intent_counts: dict[str, int] = {}
        # turn 来源账本：play-space yaw 的每一次转身都必须能归因。只看
        # turn_commands 总数无法回答"这 282 条是谁发的"——导航器、HTTP
        # set_turn、调试工具共用一个调度器通道，不记账就只剩猜测。
        self._turn_trace_lock = threading.Lock()
        self._turn_source_counts: dict[str, int] = {}
        self._turn_trace: deque[dict[str, Any]] = deque(maxlen=64)
        # HTTP 处理线程在分发请求前写入的客户端地址（ip:port）。turn 账本
        # 取它归因到具体客户端连接；非 HTTP 路径（导航器）读到 None 属预期。
        self._http_context = threading.local()
        self.autonomy = AutonomyRuntime(
            world_provider=lambda: self.vision.snapshot(),
            release_inputs=self._release_all_inputs,
            session_ttl_s=self.config.autonomy.session_ttl_minutes * 60.0,
            # 延迟解析 self.navigator：它在下面才构造，这个回调只会在运行期触发。
            on_world_changed=lambda: self.navigator.reset_direction_memory(
                "world_changed"
            ),
        )
        # 导航器是本地有界控制环，刻意与 LLM 和视觉 worker 分离；只有观察到
        # 新鲜且可见的目标后，才发送短时 AnyaDance 轴更新。
        self.navigator = LocalNavigator(
            wander_guard=lambda: self.navmesh.wander_block_reason(),
            world_provider=lambda: self.vision.snapshot(),
            goal_provider=lambda: self.autonomy.snapshot(),
            send_axes=self._navigator_send_axes,
            send_turn=self._navigator_send_turn,
            release_inputs=self._navigator_release_inputs,
            motion_provider=self._navigator_motion_feedback,
            turn_state_provider=self._navigator_turn_state,
            complete_goal=self._navigator_complete_goal,
            turn_retarget_supported=True,
        )
        # navmesh 持久记忆：按世界分区；上次没正常结束的会话在这里标成 interrupted。
        self.navmesh_memory = NavMemoryStore(
            Path(os.getenv("VRC_NAVMESH_MEMORY_DIR") or (self.state_dir / "navmesh_memory")),
            nav_memory_config(self.config.navmesh.memory),
        )
        try:
            self.navmesh_memory.recover()
        except OSError:
            pass
        # 在线增量 navmesh：显式 start 才开 OpenVR 会话，默认不占 SteamVR。
        self.navmesh = OnlineNavigator(
            motion_history=self._navmesh_motion_history,
            vertical_history=self._navmesh_vertical_history,
            param_history=self._navmesh_param_history,
            avatar_snapshot=self._navmesh_avatar_snapshot,
            send_move=lambda forward, ms: self.set_locomotion(forward, 0.0, ms, navigation=True),
            send_turn=self._navigator_send_turn,
            stop_motion=self.stop_movement,
            soft_stop_motion=self.soft_stop_locomotion,
            drive_block_reason=self._navmesh_drive_block,
            # 录制默认不开；开了落到 state_dir（或 VRC_NAVMESH_RECORD_DIR），不写安装目录。
            record_root=Path(os.getenv("VRC_NAVMESH_RECORD_DIR") or (self.state_dir / "navmesh_recordings")),
            cfg=OnlineNavConfig.from_plugin(self.config.navmesh),
            memory=self.navmesh_memory,
            world_identity=self.world_model.identity,
        )
        # 供语义建图剔除视野内动态玩家，以及社交跟随 10 Hz 读取实时玩家 3D 方位
        self.navmesh._person_bboxes_fn = self._visible_person_bboxes_norm
        self.navmesh._players_provider = self._collect_players_context
        self.navmesh._awaiting_walk_start_fn = self._ardy_awaiting_walk_start
        self.navmesh._unified_control_cb = self._on_navmesh_control_snapshot
        self.navmesh._motion_feedback_fn = self._navmesh_motion_feedback_and_axes_zero
        self.navmesh._vrc_fwd_max_mps_fn = lambda: self._vrc_fwd_max_mps
        self.navmesh.share_vision = isinstance(vision_source, OpenVRFrameSource)
        self.navmesh.before_sensors_open = self._release_left_eye
        # 串行化 navmesh_start 与 world_model_set_world（锁序：_navmesh_world_lock →
        # navmesh.life_lock → world_model._lock），避免判完未运行就并发启动的竞态。
        self._navmesh_world_lock = threading.Lock()
        self._control_metrics_lock = threading.Lock()
        self._control_metrics = {
            "count": 0,
            "last_operation": None,
            "last_latency_ms": None,
            "max_latency_ms": 0.0,
            "by_operation": {},
        }
        self.cognition = CognitionRuntime(
            self._cognition_sources,
            world_provider=lambda: self.vision.snapshot(),
            # 显式传：StateEstimator 拿 observed_at 与 now 比较，必须和 vision 侧同域。
            # 跨域的后果是 min(now, observed_at) 把新鲜的观测钳成 ~0 age，且 sources.stale 乱翻。
            clock=time.perf_counter,
        )
        # 进程内共享状态黑板 + 独立中层行动大脑（0 ms 直读 NavMesh/视觉/语义地图）。
        self.blackboard = BodyBlackboard()
        self.executive = EmbodiedExecutive(
            self,
            self.blackboard,
            settings=ExecutiveSettings(),
            logger=self.logger,
        )

    # ---- 在线增量 navmesh（航位推算 + 镜像双目）----
    def _navmesh_motion_history(self) -> list[dict[str, Any]]:
        osc = self.osc
        return [] if osc is None else osc.motion_history(limit=64)

    def _navmesh_vertical_history(self) -> list[dict[str, Any]]:
        osc = self.osc
        fn = None if osc is None else getattr(osc, "vertical_history", None)
        return [] if fn is None else fn(limit=64)

    def _navmesh_param_history(self) -> list[dict[str, Any]]:
        osc = self.osc
        fn = None if osc is None else getattr(osc, "param_history", None)
        return [] if fn is None else fn(limit=256)

    def _navmesh_avatar_snapshot(self) -> dict[str, Any]:
        osc = self.osc
        fn = None if osc is None else getattr(osc, "avatar_scale_snapshot", None)
        # query=True：缓存没收到眼高时现问 VRChat OSCQuery —— world_scale 要按它换算。
        return {} if fn is None else fn(query=True)

    def _ardy_awaiting_walk_start(self) -> bool:
        """当前是否正等待 ARDY 生成首段 walking 动作（尚未向 VRChat 推杆），供导航碰壁检测暂停计次。"""
        with self._vel_drive_lock:
            if self._unified_nav_snapshot is not None:
                # 统一控制器没有旧版 intent。片段失效或尚未起步时没有推杆，静止不代表顶到了墙。
                return self._vel_drive_last_axes == (0.0, 0.0)
            intent = self._locomotion_intent
            return bool(intent is not None and intent.awaiting_walk_start)

    def _navmesh_drive_block(self) -> str | None:
        """None = 可以驾驶；否则是不能动的原因。与自主目标互斥。"""
        if not self._started or self.osc is None or self.scheduler is None:
            return "backend_not_started"
        autonomy = self.autonomy.snapshot()
        if not autonomy.get("armed"):
            return "autonomy_not_armed"
        if autonomy.get("goal"):
            # 本地导航器正在执行自主目标，两个控制环不能同时发轴。
            return "autonomy_goal_active"
        return None

    def navmesh_status(self, include_grid: bool = False,
                       layer: str = "tristate", annotate: bool = False,
                       grid_version: str | None = None) -> dict[str, Any]:
        status = self.navmesh.status()
        vl = getattr(self, "vrchat_log", None)
        status["vrchat_log"] = vl.status() if vl is not None else {"active": False}
        ctrl = getattr(self, "_locomotion_controller", None)
        if ctrl is not None:
            loco_st = ctrl.snapshot_status()
            loco_st["safety_fault"] = getattr(self, "_navmesh_safety_fault", None)
            status["locomotion"] = loco_st
        if include_grid:
            if not annotate and hasattr(self.navmesh, "grid_view_checked"):
                view, version, unchanged = self.navmesh.grid_view_checked(
                    layer, known_version=grid_version,
                )
                if version is not None:
                    status["grid_version"] = version
                if unchanged:
                    status["grid_unchanged"] = True
                    return status
                if grid_version is not None:
                    status["grid_unchanged"] = False
                status["grid_png_base64"] = None if view is None else view.pop("png_base64")
                status["grid_meta"] = view
            else:
                view = self.navmesh.grid_view(layer, annotate=True) if annotate else self.navmesh.grid_view(layer)
                status["grid_png_base64"] = None if view is None else view.pop("png_base64")
                status["grid_meta"] = view
        return status

    def navmesh_locomotion_status(self) -> dict[str, Any]:
        """返回导航运动控制器当前模式、统计、安全故障和影子对比摘要。"""
        ctrl = self._locomotion_controller
        st = ctrl.snapshot_status()
        st["safety_fault"] = self._navmesh_safety_fault
        return st

    def set_navmesh_locomotion_mode(self, mode: str) -> dict[str, Any]:
        """单一导航模式开关（legacy / shadow / unified）；仅允许在静止无目标时切换。"""
        norm = str(mode or "").strip().lower()
        if norm not in VALID_LOCOMOTION_MODES:
            return {"ok": False, "reason": f"invalid_mode:{mode}", "mode": self._locomotion_controller.mode}
        with self._vel_drive_lock:
            axes_idle = (
                abs(self._vel_drive_last_axes[0]) <= 1e-4
                and abs(self._vel_drive_last_axes[1]) <= 1e-4
                and self._locomotion_intent is None
                and self._locomotion_decel_tail is None
            )
        nav = getattr(self, "navmesh", None)
        nav_mode = "idle"
        if nav is not None:
            sess = getattr(nav, "session", None)
            if sess is not None:
                nav_mode = str(getattr(sess, "mode", "idle") or "idle")
        has_goal = nav_mode not in ("idle", "done")
        with self._vel_drive_lock:
            ok, reason = self._locomotion_controller.set_mode(
                norm,  # type: ignore[arg-type]
                is_stationary=axes_idle,
                has_active_goal=has_goal,
            )
            if ok:
                self._unified_nav_snapshot = None
                self._unified_in_hard_stop = False
                self._unified_last_regime_key = None
        return {"ok": ok, "reason": reason, "mode": self._locomotion_controller.mode}

    def rollback_navmesh_locomotion(self) -> dict[str, Any]:
        """故障回退：立刻清轴、撤销目标、丢弃旧动作段并切回含 P0 修复的 legacy，不重置地图。"""
        self.stop_movement()
        nav = getattr(self, "navmesh", None)
        if nav is not None and callable(getattr(nav, "cancel", None)):
            try:
                nav.cancel(soft=False)
            except TypeError:
                nav.cancel()
        with self._vel_drive_lock:
            self._unified_nav_snapshot = None
            self._unified_in_hard_stop = False
            self._unified_last_regime_key = None
            self._locomotion_controller.set_mode("legacy", force_rollback=True)
        return {"ok": True, "mode": self._locomotion_controller.mode}

    def navmesh_coverage(self) -> dict[str, Any]:
        """覆盖俯视快照：伴生覆盖网格（观测计数/近看质量）+ 洞分类 + 诚实进度指标。只读。"""
        view = self.navmesh.coverage_view()
        return view if view is not None else {"available": False, "reason": "no_map_yet"}

    def _release_left_eye(self) -> None:
        # 也覆盖导航内部的故障恢复、身高变化等自动重启。
        with self._mirror_lock:
            if isinstance(self._vision_source, OpenVRFrameSource):
                self._vision_source.release_solo()

    def navmesh_start(self, record: bool = False, record_images: bool = False,
                      semantic: bool | None = None) -> dict[str, Any]:
        with self._navmesh_world_lock:
            if not self._started:
                return {**self.navmesh.status(), "ok": False, "reason": "backend_not_started"}
            res = self.navmesh.start(record=record, record_images=record_images, semantic=semantic)
            return {"ok": True, **res}

    def navmesh_set_dashboard_auto_close(self, enabled: bool) -> dict[str, Any]:
        self.navmesh.dashboard_auto_close.set_enabled(enabled)
        return {"ok": True, **self.navmesh.dashboard_auto_close.status()}

    def navmesh_las2_restart(self, force: bool = False) -> dict[str, Any]:
        """关闭旧 LAS2 子进程并在后台重新预热；navmesh 运行中时暂跑 SGBM，就绪后自动热切回 LAS2。"""
        if not self._started:
            return {"ok": False, "reason": "backend_not_started",
                    "stereo_backend": self.navmesh.stereo_backend_status()}
        return self.navmesh.relaunch_las2(force=bool(force))

    def navmesh_las2_aoti_build(self, force: bool = False) -> dict[str, Any]:
        """在后台低优先级编译当前分辨率的 LAS2-M AOTInductor `.pt2` 加速包（不阻塞当前会话）。"""
        if not self._started:
            return {"ok": False, "reason": "backend_not_started",
                    "stereo_backend": self.navmesh.stereo_backend_status()}
        return self.navmesh.build_las2_aoti(force=bool(force))

    def navmesh_recover_tracking(self, mode: str = "auto", reason: str = "manual") -> dict[str, Any]:
        """从丢追/重定位失败状态恢复追踪（支持重新扫视重定位或原地归档重开定位段）。"""
        if not self._started:
            return {"ok": False, "reason": "backend_not_started"}
        return self.navmesh.recover_tracking(mode=str(mode or "auto"), reason=str(reason or "manual"))

    def navmesh_semantic_landmarks(self, query: str | None = None, category: str | None = None,
                                   navigable_only: bool = False, include_overhead: bool = False,
                                   include_props: bool = True, affordance: str | None = None) -> dict[str, Any]:
        return self.navmesh.semantic_landmarks(
            query=query, category=category, navigable_only=bool(navigable_only),
            include_overhead=bool(include_overhead), include_props=bool(include_props),
            affordance=affordance,
        )

    def navmesh_semantic_goto(self, entity_id: Any = None, query: Any = None) -> dict[str, Any]:
        return self.navmesh.goto_landmark(
            entity_id=None if entity_id is None else str(entity_id),
            query=None if query is None else str(query),
        )

    def navmesh_frontiers(self, limit: Any = 8) -> dict[str, Any]:
        try:
            lim = max(1, min(16, int(limit)))
        except (TypeError, ValueError):
            lim = 8
        return self.navmesh.list_frontiers(limit=lim)

    def navmesh_goto_frontier(self, frontier_id: Any) -> dict[str, Any]:
        if frontier_id is None or not str(frontier_id).strip():
            return {"ok": False, "reason": "frontier_id_required"}
        return self.navmesh.goto_frontier(str(frontier_id))

    def navmesh_zones(self, limit: Any = 6) -> dict[str, Any]:
        try:
            lim = max(1, min(16, int(limit)))
        except (TypeError, ValueError):
            lim = 6
        return self.navmesh.list_zones(limit=lim)

    def _snapshot_world_for_players(self) -> tuple[dict[str, Any], bool]:
        """读取视觉/世界状态快照，并判断 VRChat 玩家日志通道是否已接入（权威在场名单）。"""
        snap: dict[str, Any] = {}
        vis = getattr(self, "vision", None)
        ws_store = getattr(self, "world_state", None)
        try:
            if vis is not None and callable(getattr(vis, "snapshot", None)):
                snap = vis.snapshot() or {}
            elif ws_store is not None and callable(getattr(ws_store, "snapshot", None)):
                snap = ws_store.snapshot() or {}
        except Exception:  # noqa: BLE001
            return {}, False
        vrchat_log_active = bool(getattr(self, "vrchat_log", None) is not None and self.vrchat_log.active)
        for e in snap.get("entities") or ():
            if not isinstance(e, dict):
                continue
            eid = str(e.get("id") or "")
            src = e.get("source")
            src_list = [src] if isinstance(src, str) else (list(src) if isinstance(src, (list, tuple)) else [])
            if eid.startswith("vrchat:player:") or "vrchat_log" in src_list:
                vrchat_log_active = True
                break
        if not vrchat_log_active:
            for ev in snap.get("events") or ():
                if not isinstance(ev, dict):
                    continue
                src = ev.get("source")
                src_list = [src] if isinstance(src, str) else (list(src) if isinstance(src, (list, tuple)) else [])
                if "vrchat_log" in src_list:
                    vrchat_log_active = True
                    break
        if not vrchat_log_active and ws_store is not None:
            for attr_name in ("_source_reset_watermarks", "_delete_watermarks"):
                wm = getattr(ws_store, attr_name, None)
                if isinstance(wm, dict) and any("vrchat_log" in str(k) for k in wm.keys()):
                    vrchat_log_active = True
                    break
        return snap, vrchat_log_active

    @staticmethod
    def _visual_person_ok(
        entity: Mapping[str, Any],
        *,
        for_mask: bool = False,
        has_roster: bool = False,
    ) -> tuple[float, float, float, float] | None:
        """校验本地视觉人物框的置信度与表观尺寸，过滤空房画作/面板头像等 YOLO 假阳性。"""
        bx = entity.get("bbox")
        if not (isinstance(bx, (list, tuple)) and len(bx) >= 4):
            return None
        try:
            x1, y1, x2, y2 = (float(bx[i]) for i in range(4))
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
        y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
        bw, bh = x2 - x1, y2 - y1
        if has_roster:
            min_w, min_h, min_area, min_conf = (0.035, 0.12, 0.005, 0.50) if for_mask else (0.03, 0.10, 0.004, 0.45)
        else:
            min_w, min_h, min_area, min_conf = (0.045, 0.16, 0.009, 0.60) if for_mask else (0.04, 0.14, 0.008, 0.55)
        if bw < min_w or bh < min_h or (bw * bh) < min_area:
            return None
        if "confidence" in entity and entity.get("confidence") is not None:
            try:
                conf = float(entity["confidence"])
            except (TypeError, ValueError):
                return None
            if not math.isfinite(conf) or conf < min_conf:
                return None
        return (x1, y1, x2, y2)

    def _visible_person_bboxes_norm(self, max_age_ms: float = 1500.0) -> list[tuple[float, float, float, float]]:
        """读取世界状态中近期可见人物/Avatar 的归一化 2D 框，供语义建图屏蔽动态玩家。"""
        snap, vrchat_log_active = self._snapshot_world_for_players()
        if not snap:
            return []
        has_other_player = False
        for e in snap.get("entities") or ():
            if not isinstance(e, dict):
                continue
            eid = str(e.get("id") or "")
            if eid.startswith("vrchat:player:"):
                attrs = e.get("attributes") if isinstance(e.get("attributes"), dict) else {}
                if not (attrs.get("is_local") or attrs.get("is_self")):
                    has_other_player = True
                    break
        # 玩家日志权威确认房内无其他玩家时，直接放行静态建图，不被画作/面板头像误遮罩。
        if vrchat_log_active and not has_other_player:
            return []
        person_lbls = {"person", "player", "avatar", "人物", "玩家"}
        est_fn = getattr(self.navmesh, "estimate_bbox_world", None)
        is_refl_fn = getattr(self.navmesh, "is_mirror_reflection", None)
        out: list[tuple[float, float, float, float]] = []
        for e in snap.get("entities") or ():
            if not isinstance(e, dict) or e.get("visible") is False:
                continue
            eid = str(e.get("id") or "")
            lbl = str(e.get("label") or "").strip().lower()
            if not (eid.startswith("avatar:session:") or lbl in person_lbls):
                continue
            age = e.get("age_ms")
            if isinstance(age, (int, float)) and float(age) > float(max_age_ms):
                continue
            box = self._visual_person_ok(e, for_mask=True, has_roster=has_other_player)
            if box is not None:
                if callable(is_refl_fn):
                    r3d_m = None
                    if callable(est_fn):
                        try:
                            r3d_m = est_fn(box)
                        except Exception:  # noqa: BLE001
                            r3d_m = None
                    try:
                        if is_refl_fn(
                            xy_m=None if not isinstance(r3d_m, dict) else r3d_m.get("xy_m"),
                            bbox_norm=box,
                            bearing_deg=None if not isinstance(r3d_m, dict) else r3d_m.get("bearing_deg"),
                            range_source=None if not isinstance(r3d_m, dict) else r3d_m.get("range_source"),
                        ):
                            continue
                    except Exception:  # noqa: BLE001
                        pass
                out.append(box)
        return out

    def _collect_players_context(self, *, include_bbox: bool = False) -> dict[str, Any]:
        """桥接已有 VRChat 日志玩家名单与本地视觉人形/ReID 轨迹，并用双目点云融合 3D 测距。"""
        snap, vrchat_log_active = self._snapshot_world_for_players()
        roster: list[str] = []
        roster_seen: set[str] = set()
        visible_players: list[dict[str, Any]] = []
        person_lbls = {"person", "player", "avatar", "人物", "玩家"}
        est_fn = getattr(self.navmesh, "estimate_bbox_world", None)
        is_refl_fn = getattr(self.navmesh, "is_mirror_reflection", None)
        reflections_filtered = 0
        visual_raw: list[dict[str, Any]] = []
        for e in snap.get("entities") or ():
            if not isinstance(e, dict):
                continue
            eid = str(e.get("id") or "")
            lbl = str(e.get("label") or "").strip()
            attrs = e.get("attributes") if isinstance(e.get("attributes"), dict) else {}
            if eid.startswith("vrchat:player:"):
                if attrs.get("is_local") or attrs.get("is_self"):
                    continue
                name = str(attrs.get("display_name") or attrs.get("name") or lbl or eid.rsplit(":", 1)[-1]).strip()
                name = "".join(ch for ch in " ".join(name.split()) if 32 <= ord(ch) < 127)[:24].strip()
                if name and name.lower() not in roster_seen:
                    roster_seen.add(name.lower())
                    roster.append(name)
                continue
            if not (eid.startswith("avatar:session:") or lbl.lower() in person_lbls):
                continue
            if e.get("visible") is False:
                continue
            visual_raw.append(e)
        # VRChat 玩家日志已在线且权威确认房内无其他玩家时，屏蔽纯视觉误检，避免空房报幽灵玩家。
        allow_visual = not (vrchat_log_active and not roster)
        if allow_visual:
            has_roster = bool(roster)
            for e in visual_raw:
                bx = self._visual_person_ok(e, for_mask=False, has_roster=has_roster)
                if bx is None:
                    continue
                eid = str(e.get("id") or "")
                attrs = e.get("attributes") if isinstance(e.get("attributes"), dict) else {}
                r3d = None
                if callable(est_fn):
                    try:
                        r3d = est_fn(bx)
                    except Exception:  # noqa: BLE001
                        r3d = None
                if callable(is_refl_fn):
                    try:
                        if is_refl_fn(
                            xy_m=None if not isinstance(r3d, dict) else r3d.get("xy_m"),
                            bbox_norm=bx,
                            bearing_deg=None if not isinstance(r3d, dict) else r3d.get("bearing_deg"),
                            range_source=None if not isinstance(r3d, dict) else r3d.get("range_source"),
                        ):
                            reflections_filtered += 1
                            continue
                    except Exception:  # noqa: BLE001
                        pass
                short_id = eid.split(":")[-1][:14] if ":" in eid else eid[:14]
                if eid.startswith("avatar:session:"):
                    short_id = f"av_{short_id[:8]}"
                disp = str(attrs.get("display_name") or "").strip()
                disp = "".join(ch for ch in " ".join(disp.split()) if 32 <= ord(ch) < 127)[:20].strip()
                age_ms = float(e.get("age_ms") or 0.0)
                st_s = str(e.get("state") or "")
                rec_p: dict[str, Any] = {
                    "id": eid,
                    "tag": disp or short_id,
                    "dist_m": None if not isinstance(r3d, dict) else r3d.get("dist_m"),
                    "dir": None if not isinstance(r3d, dict) else r3d.get("dir"),
                    "bearing_deg": None if not isinstance(r3d, dict) else r3d.get("bearing_deg"),
                    "xy_m": None if not isinstance(r3d, dict) else r3d.get("xy_m"),
                    "range_source": None if not isinstance(r3d, dict) else r3d.get("range_source"),
                    "state": None if st_s in ("", "unknown") else st_s[:16],
                    "age_s": round(max(0.0, age_ms / 1000.0), 1),
                }
                if include_bbox:
                    rec_p["bbox"] = [round(v, 4) for v in bx]
                visible_players.append(rec_p)
        visible_players.sort(key=lambda p: (
            float("inf") if p.get("dist_m") is None else float(p["dist_m"]),
            float(p.get("age_s") or 0.0),
            str(p.get("id") or ""),
        ))
        out_p: dict[str, Any] = {
            "in_world_count": len(roster),
            "vrchat_log_active": vrchat_log_active,
            "roster": roster[:16],
            "visible": visible_players[:6],
        }
        vl = getattr(self, "vrchat_log", None)
        if vl is not None and vl.active:
            vst = vl.status()
            if vst.get("world_id"):
                out_p["vrchat_world_id"] = vst["world_id"]
            if vst.get("room_name"):
                out_p["vrchat_room_name"] = vst["room_name"]
        if reflections_filtered > 0:
            out_p["reflections_filtered"] = reflections_filtered
        return out_p

    def navmesh_context(
        self,
        *,
        query: Any = None,
        include_history: bool = True,
        refresh: bool = False,
        near_m: Any = 8.0,
        near_limit: Any = 8,
    ) -> dict[str, Any]:
        """聚合通用 L0 空间上下文（分 ``static_text`` / ``dynamic_text``，附带历史标签缓存、armed 状态与可选 RAG）。"""
        import urllib.parse as _up

        try:
            nm = max(1.0, min(30.0, float(near_m)))
        except (TypeError, ValueError):
            nm = 8.0
        try:
            nl = max(1, min(20, int(near_limit)))
        except (TypeError, ValueError):
            nl = 8
        q_s = None if query is None or not str(query).strip() else str(query).strip()

        mem = getattr(self.navmesh, "_mem", None)
        mem_st = mem.status() if mem is not None else {}
        wid = mem_st.get("world_id") or (world_dir_name(str(mem_st["world_key"])) if mem_st.get("world_key") else None)
        cur_sid = mem_st.get("session_id")
        if not wid and getattr(self, "world_model", None) is not None:
            ident = self.world_model.identity()
            wk = ident.get("world_key") if isinstance(ident, dict) else None
            wid = world_dir_name(str(wk)) if wk else None

        past_labels: list[str] = []
        if include_history and wid and hasattr(self.navmesh_memory, "world_label_summary"):
            try:
                past_labels = self.navmesh_memory.world_label_summary(wid, exclude_session=cur_sid, limit=16)
            except Exception:  # noqa: BLE001
                past_labels = []

        ctx = self.navmesh.spatial_context(
            query=q_s, near_m=nm, near_limit=nl, past_labels=past_labels, refresh_lists=bool(refresh),
        )
        aut = self.autonomy.snapshot() if getattr(self, "autonomy", None) is not None else {}
        armed = bool(aut.get("armed"))
        left_s = aut.get("armed_left_s")
        arm_tag = f"armed=true({int(round(float(left_s)))}s)" if (armed and isinstance(left_s, (int, float))) else f"armed={'true' if armed else 'false'}"
        dyn_lines = str(ctx.get("dynamic_text") or "").splitlines()
        if dyn_lines:
            dyn_lines[0] = f"{dyn_lines[0]} | {arm_tag}"
        else:
            dyn_lines = [f"[NOW] {arm_tag}"]

        matched_hist: list[dict[str, Any]] = []
        if include_history and q_s and wid and hasattr(self.navmesh_memory, "recall_semantic_keyframes"):
            try:
                hist = self.navmesh_memory.recall_semantic_keyframes(
                    wid, query=q_s, exclude_session=cur_sid, limit=2,
                )
                for h in hist:
                    h["thumb_url"] = "/worldmodel/navmesh/memory/thumb?" + _up.urlencode(
                        {"world": wid, "session": h["session_id"], "k": int(h["k"])}
                    )
                matched_hist = list(hist)
                if matched_hist and not ctx.get("matched_landmarks"):
                    dyn_lines.append("MATCH_PAST: " + " | ".join(
                        f"{h.get('label', '?')}(session={h.get('session_id')},k={h.get('k')})" for h in matched_hist
                    ))
            except Exception:  # noqa: BLE001
                matched_hist = []

        players_info = self._collect_players_context()
        p_vis = players_info.get("visible") or []
        p_ros = players_info.get("roster") or []
        if p_vis or p_ros:
            p_parts: list[str] = []
            for vp in p_vis:
                d_s = f"{vp['dist_m']:.1f}m" if isinstance(vp.get("dist_m"), (int, float)) else "?m"
                dir_s = vp.get("dir") or ""
                st_tag = f",{vp['state']}" if vp.get("state") else ""
                p_parts.append(f"{vp['tag']} {d_s} {dir_s}({vp['age_s']:.1f}s{st_tag})".strip())
            p_seg: list[str] = []
            if p_parts:
                p_seg.append(", ".join(p_parts))
            if p_ros:
                p_seg.append("roster: " + ", ".join(p_ros[:8]))
            dyn_lines.append(
                f"PLAYERS(in_world={players_info['in_world_count']}, visible={len(p_vis)}): " + " | ".join(p_seg)
            )

        ctx["armed"] = armed
        ctx["armed_left_s"] = None if left_s is None else round(float(left_s), 1)
        ctx["players"] = players_info
        ctx["matched_history"] = matched_hist
        ctx["dynamic_text"] = "\n".join(dyn_lines)
        ctx["text"] = f"{ctx['static_text']}\n{ctx['dynamic_text']}"
        return ctx

    def navmesh_events(
        self,
        *,
        since: Any = 0,
        wait_s: Any = 0.0,
        kinds: Any = None,
    ) -> dict[str, Any]:
        """长轮询导航事件流（``seq > since``），用于高层 LLM 异步唤醒与零轮询等待。"""
        try:
            since_i = max(0, int(since))
        except (TypeError, ValueError):
            since_i = 0
        try:
            w_s = max(0.0, min(30.0, float(wait_s)))
        except (TypeError, ValueError):
            w_s = 0.0
        k_list: list[str] | None = None
        if isinstance(kinds, str) and kinds.strip():
            k_list = [s.strip() for s in kinds.split(",") if s.strip()]
        elif isinstance(kinds, (list, tuple)):
            k_list = [str(s).strip() for s in kinds if str(s).strip()]
        return self.navmesh.wait_events(since=since_i, wait_s=w_s, kinds=k_list)

    def navmesh_find_and_goto(
        self,
        *,
        query: Any = None,
        affordance: Any = None,
        category: Any = None,
        auto_explore: bool = True,
    ) -> dict[str, Any]:
        """复合技能「找并去」：先查已有语义地标直达，否则自动探索并在 VLM 认出后立即转导航。"""
        q_s = None if query is None or not str(query).strip() else str(query).strip()
        aff_s = None if affordance is None or not str(affordance).strip() else str(affordance).strip()
        cat_s = None if category is None or not str(category).strip() else str(category).strip()
        return self.navmesh.find_and_goto(
            query=q_s, affordance=aff_s, category=cat_s, auto_explore=bool(auto_explore),
        )

    def navmesh_follow_player(
        self,
        *,
        target: Any = None,
        stop_dist_m: Any = 1.6,
        resume_dist_m: Any = None,
        max_lost_s: Any = 12.0,
        approach_once: bool = False,
    ) -> dict[str, Any]:
        """启动 10 Hz 社交跟随（或单次走近玩家 ``approach_once=True``）。"""
        t_s = None if target is None or not str(target).strip() else str(target).strip()
        try:
            sd = float(stop_dist_m)
        except (TypeError, ValueError):
            sd = 1.6
        rd: float | None = None
        if resume_dist_m is not None and str(resume_dist_m).strip() != "":
            try:
                rd = float(resume_dist_m)
            except (TypeError, ValueError):
                rd = None
        try:
            ml = float(max_lost_s)
        except (TypeError, ValueError):
            ml = 12.0
        return self.navmesh.follow_player(
            target=t_s, stop_dist_m=sd, resume_dist_m=rd,
            max_lost_s=ml, approach_once=bool(approach_once),
        )

    def navmesh_som_frame(
        self,
        *,
        max_width: Any = 640,
        max_age_ms: Any = 3000,
        jpeg_quality: Any = 82,
    ) -> dict[str, Any]:
        """获取第一人称 3D Set-of-Mark 标注图（叠加视野内主地标 ``#1..#k``、距离、可见真人与三向走廊余隙）。"""
        import base64
        import cv2
        import numpy as np

        try:
            mw = max(240, min(1280, int(max_width)))
        except (TypeError, ValueError):
            mw = 640
        try:
            limit_ms = max(250, min(30000, int(max_age_ms)))
        except (TypeError, ValueError):
            limit_ms = 3000
        try:
            jq = max(50, min(95, int(jpeg_quality)))
        except (TypeError, ValueError):
            jq = 82

        bgr: Any = None
        frame_meta: dict[str, Any] = {}
        vis = getattr(self, "vision", None)
        if vis is not None and callable(getattr(vis, "latest_frame", None)):
            try:
                fr = dict(vis.latest_frame(max_age_ms=limit_ms, overlay=False) or {})
                raw_bytes = fr.get("data")
                if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
                    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    frame_meta = {
                        "frame_id": fr.get("frame_id"),
                        "age_ms": fr.get("age_ms"),
                    }
            except Exception:  # noqa: BLE001
                bgr = None
        if bgr is None:
            # 不能用未经场景校验的历史帧绕过遮挡或过期检查。
            sample = self.navmesh.vision_sample() if self.navmesh.running else None
            if sample is not None and 0 <= time.perf_counter() - sample[0] <= limit_ms / 1000:
                bgr = cv2.cvtColor(sample[1], cv2.COLOR_RGB2BGR)
        if bgr is None:
            return {"ok": False, "available": False, "reason": "no_recent_frame"}
        players = self._collect_players_context(include_bbox=True).get("visible") or []
        out = self.navmesh.annotate_first_person_som(
            bgr, players=players, max_width=mw, jpeg_quality=jq,
        )
        jpg = out.pop("jpeg_bytes", None)
        if isinstance(jpg, (bytes, bytearray)):
            out["data_base64"] = base64.b64encode(bytes(jpg)).decode("ascii")
            out["bytes"] = len(jpg)
        out.update(frame_meta)
        return out

    def navmesh_brief(
        self,
        *,
        since_static_rev: Any = None,
        since_entity_seq: Any = 0,
        since_event_seq: Any = 0,
        with_image: Any = "none",
        query: Any = None,
        refresh: bool = False,
        include_history: bool = True,
        max_width: Any = 640,
    ) -> dict[str, Any]:
        """一跳决策包：聚合静态/动态上下文（命中 ``since_static_rev`` 时省去重复静文保 KV Cache）、增量 delta、恢复建议与可选 3D SoM/俯视图。"""
        try:
            s_ent = max(0, int(since_entity_seq))
        except (TypeError, ValueError):
            s_ent = 0
        try:
            s_ev = max(0, int(since_event_seq))
        except (TypeError, ValueError):
            s_ev = 0
        img_mode = str(with_image or "none").strip().lower()
        if img_mode not in ("none", "som", "overview", "both"):
            img_mode = "none"

        ctx = self.navmesh_context(
            query=query, include_history=bool(include_history), refresh=bool(refresh),
        )
        delta = self.navmesh.spatial_delta(since_entity_seq=s_ent, since_event_seq=s_ev)
        rev = str(ctx.get("static_rev") or "")
        since_rev_s = str(since_static_rev or "").strip()
        static_unchanged = bool(since_rev_s and rev and since_rev_s == rev)
        rec_opts = self.navmesh.recovery_options()

        prompt_parts: list[str] = []
        if not static_unchanged and ctx.get("static_text"):
            prompt_parts.append(str(ctx["static_text"]))
        if ctx.get("dynamic_text"):
            prompt_parts.append(str(ctx["dynamic_text"]))
        d_segs: list[str] = []
        if delta["new_landmarks"]:
            nl_s = ", ".join(f"{x['label']}({x['id']})" for x in delta["new_landmarks"][:6])
            d_segs.append(f"+{delta['new_landmarks_total']}lm: {nl_s}")
        if delta["events"]:
            ev_s = ", ".join(f"{e['kind']}:{e.get('reason', '')}".rstrip(":") for e in delta["events"][-4:])
            d_segs.append(f"events: {ev_s}")
        if d_segs:
            prompt_parts.append("DELTA: " + " | ".join(d_segs))

        out: dict[str, Any] = {
            "ok": True,
            "available": bool(ctx.get("available")),
            "running": bool(ctx.get("running")),
            "mode": ctx.get("mode"),
            "with_image": img_mode,
            "world": ctx.get("world"),
            "session": ctx.get("session"),
            "static_rev": rev,
            "static_unchanged": static_unchanged,
            "static_text": None if static_unchanged else ctx.get("static_text"),
            "dynamic_text": ctx.get("dynamic_text"),
            "delta": delta,
            "cursors": {
                "static_rev": rev,
                "entity_seq": int(delta["latest_entity_seq"]),
                "event_seq": int(delta["event_seq"]),
            },
            "armed": ctx.get("armed"),
            "players": ctx.get("players"),
            "interactive_landmarks": ctx.get("interactive_landmarks"),
            "matched_landmarks": ctx.get("matched_landmarks"),
            "matched_history": ctx.get("matched_history"),
            "recovery_options": rec_opts,
        }
        if img_mode in ("som", "both"):
            som = self.navmesh_som_frame(max_width=max_width)
            out["som_frame"] = som
            if som.get("marks"):
                m_s = " | ".join(
                    f"{m['mark']} {m['label']} {m['dist_m']}m" + (f"[{','.join(m['affordances'])}]" if m.get("affordances") else "")
                    for m in som["marks"][:8]
                )
                prompt_parts.append(f"SOM_MARKS: {m_s}")
        if img_mode in ("overview", "both"):
            out["overview"] = self.navmesh.grid_view(layer="tristate", annotate=True)
        out["prompt_text"] = "\n".join(prompt_parts)
        return out

    def navmesh_act(self, payload: Mapping[str, Any] | None) -> dict[str, Any]:
        """统一高层导航入口（``goto`` / ``find_and_goto`` / ``explore`` / ``cancel``）。

        支持 ``wait_s=0`` 异步快返（<50 ms，附带估算距离/耗时与 ``event_seq``），以及 ``wait_s>0``
        服务端事件驱动等待并在终态直接附带最新 ``dynamic_text``、``delta``、失败 ``recovery_options`` 与可选 SoM 图。
        """
        data = dict(payload) if isinstance(payload, Mapping) else {}
        action = str(data.get("action") or data.get("intent") or "goto").strip().lower()
        with_image = str(data.get("with_image") or "none").strip().lower()
        if with_image not in ("none", "som", "overview", "both"):
            with_image = "none"
        try:
            wait_s = max(0.0, min(90.0, float(data.get("wait_s") or 0.0)))
        except (TypeError, ValueError):
            wait_s = 0.0
        auto_cancel = data.get("auto_cancel", True) is not False

        st0 = self.navmesh.status()
        pose0 = st0.get("pose") if isinstance(st0.get("pose"), dict) else None
        xy0 = pose0.get("xy_m") if (pose0 and isinstance(pose0.get("xy_m"), list) and len(pose0["xy_m"]) >= 2) else None
        ev_start = self.navmesh.event_seq()
        ent_start = self.navmesh.spatial_delta()["latest_entity_seq"]
        t0 = time.monotonic()

        if action in ("cancel", "stop"):
            res = self.navmesh.cancel()
            return {"ok": bool(res.get("ok")), "action": "cancel", "result": res, "event_seq": self.navmesh.event_seq()}

        if action == "explore":
            res = self.navmesh.explore()
        elif action in ("follow", "follow_player", "approach_player"):
            once_flag = (action == "approach_player") or (data.get("approach_once") is True)
            res = self.navmesh_follow_player(
                target=data.get("player") or data.get("target") or data.get("query") or data.get("q"),
                stop_dist_m=data.get("stop_dist_m", 1.6),
                resume_dist_m=data.get("resume_dist_m"),
                max_lost_s=data.get("max_lost_s", 12.0),
                approach_once=once_flag,
            )
        elif action == "find_and_goto":
            res = self.navmesh_find_and_goto(
                query=data.get("query") or data.get("q"),
                affordance=data.get("affordance"),
                category=data.get("category"),
                auto_explore=data.get("auto_explore", True) is not False,
            )
        elif action == "goto":
            player_tgt = data.get("player")
            mark = data.get("mark")
            eid = data.get("entity_id") or data.get("id")
            q_s = data.get("query") or data.get("q")
            aff = data.get("affordance")
            zone = data.get("zone") or data.get("zone_id")
            frontier = data.get("frontier") or data.get("frontier_id")
            direction = data.get("direction") or data.get("dir")
            bearing = data.get("bearing_deg")
            if player_tgt:
                res = self.navmesh_follow_player(
                    target=player_tgt,
                    stop_dist_m=data.get("stop_dist_m", 1.6),
                    resume_dist_m=data.get("resume_dist_m"),
                    max_lost_s=data.get("max_lost_s", 12.0),
                    approach_once=True,
                )
            elif mark:
                res = self.navmesh.goto_landmark(entity_id=str(mark))
            elif eid:
                res = self.navmesh.goto_landmark(entity_id=str(eid))
            elif zone:
                res = self.navmesh_goto_zone(zone)
            elif frontier:
                res = self.navmesh_goto_frontier(frontier)
            elif direction is not None or bearing is not None:
                res = self.navmesh_goto_relative(
                    direction=direction, bearing_deg=bearing, dist_m=data.get("dist_m", 3.0),
                )
            elif data.get("x") is not None and data.get("y") is not None:
                res = self.navmesh_goto(data.get("x"), data.get("y"), clamp=data.get("clamp") is True)
            elif aff and not q_s:
                res = self.navmesh_find_and_goto(
                    affordance=aff, category=data.get("category"),
                    auto_explore=data.get("auto_explore", False) is True,
                )
            elif q_s:
                res = self.navmesh.goto_landmark(query=str(q_s))
            else:
                return {"ok": False, "reason": "goto_target_required"}
        else:
            return {"ok": False, "reason": f"unknown_action:{action}"}

        if not res.get("ok"):
            return {
                "ok": False,
                "action": action,
                "reason": res.get("reason"),
                "result": res,
                "recovery_options": self.navmesh.recovery_options(),
            }

        if wait_s <= 0.0:
            return {
                "ok": True,
                "async": True,
                "action": action,
                "result": res,
                "event_seq": int(res.get("event_seq") or self.navmesh.event_seq()),
                "est_dist_m": res.get("est_dist_m"),
                "est_eta_s": res.get("est_eta_s"),
            }

        # 事件驱动服务端等待（取代客户端高频轮询）
        ev_cur = ev_start
        deadline = t0 + wait_s
        done_ok = False
        done_reason = "timeout"
        term_kinds = {
            "arrived", "arrived_view", "aborted", "explore_done",
            "target_not_found", "player_lost", "cancelled", "session_stopped",
        }
        if action in ("follow", "follow_player") and not (data.get("approach_once") is True):
            term_kinds.add("player_reached")
        blocked_since: float | None = None
        while True:
            st = self.navmesh.status()
            mode = str(st.get("mode") or "")
            step = st.get("last_step") if isinstance(st.get("last_step"), dict) else {}
            step_st = str(step.get("state") or "")
            step_rs = str(step.get("reason") or "")
            act_lm = (st.get("semantic") or {}).get("active_landmark")
            act_st = str(act_lm.get("state") or "") if isinstance(act_lm, dict) else ""
            fg = st.get("find_goal") if isinstance(st.get("find_goal"), dict) else None
            fg_st = str(fg.get("state") or "") if fg else ""
            fl = st.get("follow_goal") if isinstance(st.get("follow_goal"), dict) else None
            fl_st = str(fl.get("state") or "") if fl else ""
            if st.get("drive_block"):
                done_ok = False
                done_reason = f"drive_blocked:{st['drive_block']}"
                break
            if fg_st == "not_found":
                done_ok = False
                done_reason = "target_not_found"
                break
            follow_active = bool(fl is not None and fl_st in ("chasing", "holding", "seeking_last_known", "scanning"))
            still_align = (
                follow_active
                or step_st in ("align_landmark", "relocalizing")
                or (act_st == "approaching" and step_st == "arrived")
            )
            if mode in ("idle", "done") and not still_align and (time.monotonic() - t0) >= 0.15:
                if act_st == "aborted":
                    done_ok, done_reason = False, f"aborted:{step_st or 'unknown'}"
                elif act_st in ("arrived", "arrived_view"):
                    done_ok, done_reason = True, act_st
                elif mode == "done":
                    plan_r = str((st.get("last_plan") or {}).get("reason") or step_rs or "no_frontier")
                    done_ok = (fg_st != "not_found")
                    done_reason = plan_r
                elif step_st == "player_lost":
                    done_ok, done_reason = False, "player_lost"
                elif step_st in ("arrived", "done", "", "idle"):
                    done_ok, done_reason = True, "arrived"
                else:
                    done_ok, done_reason = False, f"{mode}:{step_st}"
                break
            if step_st == "blocked":
                if blocked_since is None:
                    blocked_since = time.monotonic()
                elif (time.monotonic() - blocked_since) >= 4.0:
                    done_ok, done_reason = False, f"blocked:{step_rs or 'blocked'}"
                    break
            else:
                blocked_since = None
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                done_ok, done_reason = False, "timeout"
                break
            ev_res = self.navmesh.wait_events(since=ev_cur, wait_s=min(1.5, rem))
            ev_cur = int(ev_res.get("seq") or ev_cur)
            hit_term = next((e for e in (ev_res.get("events") or ()) if str(e.get("kind")) in term_kinds), None)
            if hit_term is not None:
                k_ev = str(hit_term.get("kind"))
                if k_ev in ("arrived", "arrived_view", "explore_done", "player_reached"):
                    done_ok = True
                    done_reason = str(hit_term.get("reason") or k_ev)
                    break
                if k_ev in ("aborted", "target_not_found", "player_lost", "cancelled", "session_stopped"):
                    done_ok = False
                    done_reason = k_ev if k_ev != "aborted" else f"aborted:{hit_term.get('reason') or 'unknown'}"
                    break

        if not done_ok and auto_cancel:
            self.navmesh.cancel()
        elapsed_s = round(time.monotonic() - t0, 2)
        st_end = self.navmesh.status()
        pose_e = st_end.get("pose") if isinstance(st_end.get("pose"), dict) else None
        xy_e = pose_e.get("xy_m") if (pose_e and isinstance(pose_e.get("xy_m"), list) and len(pose_e["xy_m"]) >= 2) else None
        moved_m = (
            None if (xy0 is None or xy_e is None)
            else round(math.hypot(float(xy_e[0]) - float(xy0[0]), float(xy_e[1]) - float(xy0[1])), 2)
        )
        receipt = self.navmesh_brief(
            since_static_rev=data.get("since_static_rev"),
            since_entity_seq=ent_start,
            since_event_seq=ev_start,
            with_image=with_image,
            include_history=False,
        )
        return {
            "ok": bool(done_ok),
            "async": False,
            "action": action,
            "done_reason": done_reason,
            "elapsed_s": elapsed_s,
            "moved_m": moved_m,
            "result": res,
            "receipt": receipt,
        }

    def navmesh_goto_zone(self, zone_id: Any) -> dict[str, Any]:
        if zone_id is None or not str(zone_id).strip():
            return {"ok": False, "reason": "zone_id_required"}
        return self.navmesh.goto_zone(str(zone_id))

    def navmesh_goto_relative(
        self,
        direction: Any = None,
        bearing_deg: Any = None,
        dist_m: Any = 3.0,
    ) -> dict[str, Any]:
        try:
            dm = float(dist_m)
        except (TypeError, ValueError):
            return {"ok": False, "reason": "dist_m_must_be_number"}
        bd: float | None = None
        if bearing_deg is not None and str(bearing_deg).strip() != "":
            try:
                bd = float(bearing_deg)
            except (TypeError, ValueError):
                return {"ok": False, "reason": "bearing_deg_must_be_number"}
        dir_s = None if direction is None or not str(direction).strip() else str(direction).strip()
        return self.navmesh.goto_relative(direction=dir_s, bearing_deg=bd, dist_m=dm)

    def navmesh_recall_keyframes(
        self,
        *,
        entity_id: Any = None,
        query: Any = None,
        frontier_id: Any = None,
        zone_id: Any = None,
        x: Any = None,
        y: Any = None,
        kf_id: Any = None,
        radius_m: Any = 8.0,
        limit: Any = 3,
        include_history: bool = False,
        world: Any = None,
        session: Any = None,
    ) -> dict[str, Any]:
        import urllib.parse as _up

        try:
            lim = max(1, min(12, int(limit)))
        except (TypeError, ValueError):
            lim = 3
        try:
            rad = max(0.5, min(50.0, float(radius_m)))
        except (TypeError, ValueError):
            rad = 8.0
        fx = fy = None
        if x is not None or y is not None:
            try:
                fx, fy = float(x), float(y)
            except (TypeError, ValueError):
                return {"ok": False, "reason": "x_y_must_be_numbers", "keyframes": []}
        ki = None
        if kf_id is not None and str(kf_id).strip() != "":
            try:
                ki = int(kf_id)
            except (TypeError, ValueError):
                return {"ok": False, "reason": "kf_must_be_int", "keyframes": []}

        eid_s = None if entity_id is None or not str(entity_id).strip() else str(entity_id).strip()
        q_s = None if query is None or not str(query).strip() else str(query).strip()
        fid_s = None if frontier_id is None or not str(frontier_id).strip() else str(frontier_id).strip()
        zid_s = None if zone_id is None or not str(zone_id).strip() else str(zone_id).strip()
        if ki is None and eid_s is None and q_s is None and fid_s is None and zid_s is None and fx is None:
            return {"ok": False, "reason": "target_required", "keyframes": []}

        def _resolve_world_id(cur_wid: str | None) -> str | None:
            if world is not None and str(world).strip():
                raw_w = str(world).strip()
                try:
                    self.navmesh_memory._world(raw_w)
                    return raw_w
                except (KeyError, ValueError):
                    return world_dir_name(raw_w)
            if cur_wid:
                return cur_wid
            ident = self.world_model.identity() if getattr(self, "world_model", None) is not None else None
            wk = ident.get("world_key") if isinstance(ident, dict) else None
            return world_dir_name(str(wk)) if wk else None

        # 直接按 (world, session, k) 取任意场次缩略图（即使 navmesh 当前已停止）
        if ki is not None and (session is not None and str(session).strip()):
            wid = _resolve_world_id(None)
            sid = str(session).strip()
            has_t = False
            if wid:
                try:
                    self.navmesh_memory.thumbnail(wid, sid, ki)
                    has_t = True
                except (KeyError, ValueError, OSError):
                    has_t = False
            url = (
                "/worldmodel/navmesh/memory/thumb?" + _up.urlencode({"world": wid, "session": sid, "k": ki})
                if wid else None
            )
            return {
                "ok": True, "mode": "kf", "world_id": wid, "session_id": sid,
                "target": {"kf_id": ki},
                "keyframes": [{"k": ki, "world_id": wid, "session_id": sid, "source": "explicit",
                               "has_thumb": has_t, "thumb_url": url}],
            }

        cur_res: dict[str, Any] = {"ok": False, "keyframes": []}
        if getattr(self.navmesh, "running", False):
            cur_res = self.navmesh.recall_keyframes(
                entity_id=eid_s, query=q_s, frontier_id=fid_s, zone_id=zid_s, x=fx, y=fy, kf_id=ki,
                radius_m=rad, limit=lim,
            )
        items = list(cur_res.get("keyframes") or ())
        wid = _resolve_world_id(cur_res.get("world_id"))
        cur_sid = cur_res.get("session_id")
        out: dict[str, Any] = {
            "ok": bool(cur_res.get("ok")),
            "mode": cur_res.get("mode") or ("landmark" if (eid_s or q_s) else "xy"),
            "world_id": wid,
            "session_id": cur_sid,
            "target": cur_res.get("target") or ({"entity_id": eid_s} if eid_s else ({"query": q_s} if q_s else {})),
            "keyframes": items,
        }
        if not out["ok"] and cur_res.get("reason"):
            out["reason"] = cur_res["reason"]
        elif not out["ok"] and not include_history:
            out["reason"] = "navmesh_not_running"

        if include_history:
            if fx is not None or fid_s is not None or zid_s is not None:
                out["history_skipped_reason"] = "different_session_frames"
            elif (eid_s or q_s) and wid:
                need = max(0, lim - len(items))
                hist = (
                    self.navmesh_memory.recall_semantic_keyframes(
                        wid, query=q_s, entity_id=eid_s, exclude_session=cur_sid, limit=need,
                    )
                    if need > 0 else []
                )
                for h in hist:
                    h["thumb_url"] = "/worldmodel/navmesh/memory/thumb?" + _up.urlencode(
                        {"world": wid, "session": h["session_id"], "k": int(h["k"])}
                    )
                items.extend(hist)
                out["history_count"] = len(hist)
                out["ok"] = True
                if not items and not out.get("reason"):
                    out["reason"] = "landmark_not_found"
                elif items:
                    out.pop("reason", None)
            elif eid_s or q_s:
                out["history_skipped_reason"] = "world_unknown"
        return out

    def navmesh_stop(self) -> dict[str, Any]:
        return {"ok": True, **self.navmesh.stop()}

    def navmesh_goto(self, x: Any, y: Any, clamp: bool = False) -> dict[str, Any]:
        try:
            fx, fy = float(x), float(y)
        except (TypeError, ValueError):
            return {"ok": False, "reason": "x_y_must_be_numbers"}
        return self.navmesh.goto(fx, fy, clamp=bool(clamp))

    def navmesh_route(
        self,
        waypoints: Any,
        *,
        look_at_xy: Any = None,
        look_at_yaw_deg: Any = None,
        clamp: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(waypoints, (list, tuple)) or not waypoints:
            return {"ok": False, "reason": "waypoints_required"}
        return self.navmesh.follow_route(
            waypoints,
            look_at_xy=look_at_xy,
            look_at_yaw_deg=look_at_yaw_deg,
            clamp=bool(clamp),
        )

    def navmesh_overview_image(self, *, max_width: int = 576, quality: int = 72) -> dict[str, Any]:
        """渲染带 2 m 坐标网格、可走走廊、F1/Z1 标号与当前朝向箭头的紧凑俯视 NavMesh 地图 JPEG。"""
        if not getattr(self.navmesh, "running", False):
            return {"ok": False, "reason": "navmesh_not_running"}
        try:
            view = self.navmesh.grid_view(layer="tristate", annotate=True)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"grid_view_error:{type(exc).__name__}"}
        if not isinstance(view, Mapping) or not view.get("png_base64"):
            return {"ok": False, "reason": "no_grid_yet"}
        try:
            import base64 as _b64
            import cv2 as _cv2
            import numpy as _np

            raw_png = _b64.b64decode(str(view["png_base64"]))
            arr = _np.frombuffer(raw_png, dtype=_np.uint8)
            img = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
            if img is None:
                return {"ok": False, "reason": "decode_failed"}
            h, w = img.shape[:2]
            mw = max(256, min(1024, int(max_width)))
            if w > mw:
                nh = max(1, int(round(h * (mw / float(w)))))
                img = _cv2.resize(img, (mw, nh), interpolation=_cv2.INTER_AREA)
            ok_enc, buf = _cv2.imencode(
                ".jpg",
                img,
                [int(_cv2.IMWRITE_JPEG_QUALITY), max(45, min(90, int(quality)))],
            )
            if not ok_enc:
                return {"ok": False, "reason": "encode_failed"}
            return {
                "ok": True,
                "jpeg_base64": _b64.b64encode(buf.tobytes()).decode("ascii"),
                "image_size": [int(img.shape[1]), int(img.shape[0])],
                "frontiers": view.get("frontiers") or [],
                "zones": view.get("zones") or [],
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"compress_error:{type(exc).__name__}"}

    def navmesh_explore(self) -> dict[str, Any]:
        return self.navmesh.explore()

    def navmesh_cancel(self, *, soft: bool = False) -> dict[str, Any]:
        try:
            return self.navmesh.cancel(soft=bool(soft))
        except TypeError:
            return self.navmesh.cancel()

    # ---- navmesh 记忆管理（列/看/改标签/钉住/删/清理）----
    def navmesh_memory_summary(self, sizes: bool = True) -> dict[str, Any]:
        """``sizes=False``：不扫目录算体积（见 ``NavMemoryStore.list_worlds``）。
        栅格页/主页面只要"有哪些世界、几场会话、有没有先验"，用轻的那档，别把请求超时打爆。"""
        base = {**self.navmesh_memory.summary(sizes=sizes),
                "world_list": self.navmesh_memory.list_worlds(sizes=sizes),
                "current_world": self.world_model.identity()}
        # 每个世界的**世界先验**在不在（只读 prior.json 摘要，不加载 npz）——"没设世界身份"
        # 与"设了但那个世界还没固化先验"是两件事，UI 要把它们分开说。
        base["priors"] = {w["world_id"]: prior_meta(self.navmesh_memory.root / w["world_id"])
                          for w in base["world_list"]}
        return base

    def navmesh_memory_sessions(self, world_id: Any) -> dict[str, Any]:
        return self._memory_call(lambda: {"world_id": world_id,
                                          "sessions": self.navmesh_memory.list_sessions(world_id)})

    def navmesh_memory_session(self, world_id: Any, session_id: Any) -> dict[str, Any]:
        return self._memory_call(lambda: self.navmesh_memory.session(world_id, session_id))

    def navmesh_memory_thumbnail(self, world_id: Any, session_id: Any, k: Any) -> bytes:
        return self.navmesh_memory.thumbnail(world_id, session_id, int(k))

    def navmesh_memory_update(self, world_id: Any, session_id: Any, label: Any = None,
                              pinned: Any = None) -> dict[str, Any]:
        return self._memory_call(lambda: self.navmesh_memory.update_session(
            world_id, session_id, label=label, pinned=pinned))

    def navmesh_memory_delete(self, world_id: Any, session_id: Any = None, scope: Any = None) -> dict[str, Any]:
        # 整个世界删除必须显式 scope="world"：漏传 session 不能变成删整个世界。
        if scope == "world":
            return self._memory_call(lambda: self.navmesh_memory.delete_world(world_id))
        if session_id is None:
            return {"ok": False, "reason": "session_required"}
        return self._memory_call(lambda: self.navmesh_memory.delete_session(world_id, session_id))

    def navmesh_memory_prune(self) -> dict[str, Any]:
        return self._memory_call(self.navmesh_memory.prune)

    @staticmethod
    def _memory_call(fn: Any) -> dict[str, Any]:
        # 管理错误是可预期的（id 不对、会话正在写）：给明确 reason，不让 HTTP 层当 400 异常。
        try:
            return {"ok": True, **fn()}
        except KeyError as exc:
            return {"ok": False, "reason": str(exc.args[0]) if exc.args else "not_found"}
        except (ValueError, PermissionError) as exc:
            return {"ok": False, "reason": str(exc)}
        except OSError as exc:
            return {"ok": False, "reason": f"io_error: {exc}"[:200]}

    def _new_vision_worker(self, source: FrameSource) -> VisionWorker:
        # 已配置的检测器对象可能存在，但可选模型不可用（例如未部署 OpenVINO
        # IR 模型包）。此时采集路径仍应可用：帧可以计数和诊断，但不能发布猜测的实体。
        candidates = [item for item in (self.vision.detector, self.vision.semantic) if item is not None]
        backend_available = False
        for candidate in candidates:
            try:
                status = candidate.status()
                if not isinstance(status, Mapping) or status.get("available") is not False:
                    backend_available = True
                    break
            except Exception:
                # 遵循 VisionWorker 的保守策略：探测后端时若抛出异常，视为可能可用，
                # 交给处理循环报告，而不是直接禁用采集。
                backend_available = True
                break
        return VisionWorker(
            self.vision,
            source,
            interval_s=self.config.vision.interval_ms / 1000.0,
            queue_size=self.config.vision.queue_size,
            capture_only=not backend_available,
            # 保持采集时刻与视觉缓存的时钟一致。
            clock=self.vision._clock,
        )

    def _build_configured_vision_source(self) -> FrameSource | None:
        """创建一个新的已配置采集源。

        本函数只负责构造来源。初始化和每次启动视觉 worker 时都会调用它，
        因此关闭后的 DXcam/MSS/WinRT 对象不会被交给新的 worker。

        若配置了 ``window_title``，采集区域取该窗口的屏幕坐标。窗口矩形不是
        一次性的：窗口被拖动或改分辨率后旧坐标就会一直抓错位置，因此默认包一层
        ``WindowTrackedFrameSource`` 按 ``window_track_interval_ms`` 重新解析。
        窗口未找到时回落到无裁剪模式，以免采集完全停止。
        """
        vision = self.config.vision
        if not vision.enabled or vision.source == "external" or vision.capture == "external":
            return None

        if vision.capture == "openvr" or vision.source == "openvr":
            return OpenVRFrameSource(lambda: self.navmesh, self._mirror_lock)

        if vision.capture == "mss" or vision.source == "mss":
            def build(region: Mapping[str, int] | None) -> FrameSource:
                return MssFrameSource(monitor_index=vision.monitor_index, region=region)
        elif vision.capture == "dxcam":
            def build(region: Mapping[str, int] | None) -> FrameSource:
                return DxcamFrameSource(
                    device_idx=vision.dxcam_device_idx,
                    output_idx=vision.dxcam_output_idx,
                    backend=vision.dxcam_backend,
                    region=region,
                )
        elif vision.capture == "desktop_mirror":
            def build(region: Mapping[str, int] | None) -> FrameSource:
                return DesktopMirrorFrameSource(
                    monitor_index=vision.monitor_index,
                    dxcam_device_idx=vision.dxcam_device_idx,
                    dxcam_output_idx=vision.dxcam_output_idx,
                    dxcam_backend=vision.dxcam_backend,
                    region=region,
                )
        else:
            return None

        if not vision.window_title:
            return build(None)
        if vision.window_track_interval_ms > 0:
            return WindowTrackedFrameSource(
                title=vision.window_title,
                factory=build,
                interval_s=vision.window_track_interval_ms / 1000.0,
            )
        # 显式关闭跟踪：保持历史行为，只在启动时解析一次窗口坐标。
        return build(find_window_region(vision.window_title))

    def _fresh_vision_source(self) -> FrameSource | None:
        """返回新分配的来源；无法重启时返回 ``None``。"""
        factory = self._vision_source_factory
        if factory is not None:
            source = factory()
            if source is None:
                raise RuntimeError("vision source factory returned no source")
            return source
        if self._vision_source_external:
            return None
        return self._build_configured_vision_source()

    @staticmethod
    def _vision_worker_not_configured(reason: str = "not_configured") -> dict[str, Any]:
        return {
            "enabled": False,
            "running": False,
            "capture_only": False,
            "reason": reason,
        }

    def _vision_worker_status(self) -> dict[str, Any]:
        worker = self.vision_worker
        if worker is None:
            return self._vision_worker_not_configured(self._vision_stop_reason)
        return worker.status()

    def _stop_vision_worker_locked(self, *, reason: str = "stopped") -> None:
        """在持有 ``_lock`` 时停止并丢弃 worker 及其来源。"""
        worker = self.vision_worker
        if worker is not None:
            try:
                worker.stop()
            finally:
                # ``VisionWorker.stop`` 会关闭来源，不能把已关闭的对象留给后续启动。
                self.vision_worker = None
        # 即使没有 worker 对象（例如重复停止或来源创建失败），也要让运行时门控
        # 保持权威。VisionWorker 的直接调用使用通用停止原因，这里恢复控制面原因，
        # 让 `/perception` 能解释采集为何结束。
        self.vision.set_capture_state(False, str(reason or "stopped"))
        self._vision_source = None
        self._vision_stop_reason = str(reason or "stopped")

    _SNAPSHOT_FIELD_ORDER: tuple[str, ...] = (
        "body", "vrchat_osc", "driver_log", "action_timeline", "idle_relay",
        "ardy", "host_vmc", "world", "vision_worker", "cognition",
        "autonomy", "navigation", "turn_trace", "control_latency",
        "stereo_backend", "backend",
    )

    @staticmethod
    def _cognition_source_summary(
        *, body: Mapping[str, Any], osc: Mapping[str, Any], driver: Mapping[str, Any],
        vmc: Mapping[str, Any], world: Mapping[str, Any], worker: Mapping[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """把一次采集到的各子系统快照裁剪成 cognition 的来源健康状况（纯函数）。"""
        return {
            "body": {
                "state": body.get("state"),
                "safety_state": body.get("safety_state"),
                "output_enabled": body.get("output_enabled"),
                "current_action": body.get("current_action"),
                "sent_packets": (body.get("udp") or {}).get("sent_packets", 0),
                "send_failures": (body.get("udp") or {}).get("send_failures", 0),
                "actual_hz": (body.get("metrics") or {}).get("actual_hz", 0.0),
            },
            "vrchat_osc": {
                "enabled": osc.get("enabled"),
                "connection": osc.get("connection"),
                "received_packets": osc.get("received_packets", 0),
                "parameter_count": osc.get("parameter_count", 0),
                "send_failures": osc.get("send_failures", 0),
            },
            "driver_log": {
                "enabled": driver.get("enabled"),
                "connection": driver.get("connection"),
                "received_packets": driver.get("received_packets", 0),
                "accepted_commands": driver.get("accepted_commands", 0),
                "rejected_commands": driver.get("rejected_commands", 0),
                "last_command_age_ms": driver.get("last_command_age_ms"),
            },
            "vmc_idle": {
                "enabled": vmc.get("enabled"),
                "connection": vmc.get("connection"),
                "source_available": vmc.get("source_available"),
                "received_packets": vmc.get("received_packets", 0),
                "last_frame_age_ms": vmc.get("last_frame_age_ms"),
            },
            "world": {
                "available": world.get("available"),
                "entity_count": (world.get("status") or {}).get("entity_count", 0),
                "event_count": (world.get("status") or {}).get("event_count", 0),
                "last_observation_age_ms": (world.get("status") or {}).get("last_observation_age_ms"),
                "vision_enabled": (world.get("vision") or {}).get("enabled", False),
            },
            "vision_worker": worker,
        }

    def _cognition_sources(self) -> dict[str, dict[str, Any]]:
        """暴露各数据源健康状况，且不会递归调用 ``snapshot``。"""
        return self._cognition_source_summary(
            body=self.scheduler.snapshot() if self.scheduler else {"state": "shutdown"},
            osc=self.osc.snapshot() if self.osc else {"enabled": False},
            driver=self.driver_log.snapshot() if self.driver_log else {"enabled": False},
            vmc=self.vmc_idle.snapshot() if self.vmc_idle else {"enabled": False},
            world=self.vision.snapshot(),
            worker=self._vision_worker_status(),
        )

    def _runtime_config_summary(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "anyadance_target": f"{cfg.host}:{cfg.port}",
            "rate_hz": cfg.rate_hz,
            "prefer_vmd_expressions": cfg.behavior.prefer_vmd_expressions,
            "vmc_idle_listen_address": f"{cfg.vmc_idle.listen_host}:{cfg.vmc_idle.listen_port}",
            "osc_send_target": f"{cfg.vrchat_osc.send_host}:{cfg.vrchat_osc.send_port}",
            "osc_listen_address": f"{cfg.vrchat_osc.listen_host}:{cfg.vrchat_osc.listen_port}",
            "driver_log_address": f"{cfg.driver_log.multicast_group}:{cfg.driver_log.listen_port}",
        }
    def _apply_driver_sender_conflict(self, body: dict[str, Any], driver: Mapping[str, Any]) -> None:
        """利用驱动遥测检测是否有其他进程写入 UDP 最新状态。"""
        senders = [str(item) for item in (driver.get("senders") or ()) if item]
        local_port = (body.get("udp") or {}).get("local_port")
        others: list[str] = []
        for sender in senders:
            try:
                sender_port = int(sender.rsplit(":", 1)[1])
            except (ValueError, IndexError):
                sender_port = None
            if local_port is None or sender_port != int(local_port):
                others.append(sender)
        udp = body.setdefault("udp", {})
        udp["other_senders"] = others
        if others:
            body["concurrent_sender_detection"] = "concurrent"
            state = self.autonomy.snapshot()
            if state.get("armed"):
                self.autonomy.disarm("another AnyaDance UDP sender detected")
        else:
            body["concurrent_sender_detection"] = "none" if senders else "unsupported"

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            try:
                self.vmc_idle = VmcIdleRelay(self.config.vmc_idle, self.config.profile, logger=self.logger)
                self.vmc_idle.start()
                ardy_cfg = self.config.ardy
                ardy_enabled = bool(ardy_cfg.enabled or _env_flag("VRC_ARDY_ENABLED", False))
                ardy_url = (os.getenv("VRC_ARDY_URL") or ardy_cfg.service_url).strip()
                self.ardy = ArdyMotionBridge(
                    ArdyRuntimeSettings(
                        enabled=ardy_enabled,
                        service_url=ardy_url,
                        timeout_s=ardy_cfg.timeout_s,
                        hmd_stabilize=ardy_cfg.hmd_stabilize,
                        crossfade_ms=ardy_cfg.crossfade_ms,
                        prefetch_lead_s=ardy_cfg.prefetch_lead_s,
                        stale_after_s=ardy_cfg.stale_after_s,
                        default_prompt=ardy_cfg.default_prompt,
                        living_idle=ardy_cfg.living_idle,
                        living_idle_interval_s=ardy_cfg.living_idle_interval_s,
                        relax_open_straight_heading=ardy_cfg.relax_open_straight_heading,
                    ),
                    self.config.profile,
                    self.config.safety,
                    context_provider=self._ardy_motion_context,
                    path_limit=self.navmesh.expression_path_limit,
                    world_scale_provider=self._ardy_world_scale,
                    logger=self.logger,
                )
                if ardy_enabled:
                    self.ardy.start()
                self._idle_source = CompositeIdleSource(
                    self.ardy,
                    self.vmc_idle,
                    crossfade_ms=ardy_cfg.crossfade_ms,
                )
                # 普通 VMC 接收不依赖宿主 API。仅显式托管时才加载 N.E.K.O 适配器。
                if self.config.vmc_idle.enabled and self.config.vmc_idle.manage_host_output:
                    from .host_vmc import HostVmcController

                    self.host_vmc = HostVmcController(self.config.vmc_idle, logger=self.logger)
                    self.host_vmc.start()
                    self._start_vmc_calibration()
                self.scheduler = BodyScheduler(
                    self.config,
                    logger=self.logger,
                    transport=_DryRunDatagramTransport() if self.dry_run else None,
                    idle_frame_source=self._idle_source,
                    motion_started_callback=self._on_motion_started,
                )
                self.scheduler.start()
                self.osc = VrchatOscBridge(self.config.vrchat_osc, logger=self.logger)
                self.osc.start()
                self._start_ardy_vel_drive_thread()
                # 动作时间轴（路线历史通道）：必须在监听器之前构造，因为它同时是
                # 监听器的 on_action sink。关闭时保持 None，监听器只做统计。
                if self.config.driver_log.action_timeline_enabled:
                    self.action_timeline = ActionTimeline(
                        self.config.driver_log.action_timeline_path,
                        self.config.driver_log.action_timeline_fps,
                        enabled=True,
                    )
                    # 服务启动即视为动作时间轴原点。若录像由外部（OBS）启动，录制侧
                    # 应在真正开录时调用 action_timeline_begin() 重新锚定——只允许在
                    # 还没有任何动作行落盘前重锚（见该方法），否则帧号会整体错位。
                    self.action_timeline.begin()
                self.driver_log = DriverLogListener(
                    self.config.driver_log,
                    logger=self.logger,
                    on_action=(self.action_timeline.ingest_driver_event
                               if self.action_timeline is not None else None),
                )
                self.driver_log.start()
                if self._vrchat_log_dir is not None or (
                    not self.dry_run
                    and os.getenv("VRC_DISABLE_LOG_WATCHER", "").strip().lower() not in ("1", "true", "yes")
                ):
                    self.vrchat_log = VRChatLogWatcher(
                        self.world_state,
                        log_dir=self._vrchat_log_dir,
                        logger=self.logger,
                    )
                    self.vrchat_log.start()
                if self.vision_worker is None and self.config.vision.enabled:
                    source = self._fresh_vision_source()
                    if source is not None:
                        self._vision_source = source
                        self.vision_worker = self._new_vision_worker(source)
                if self.vision_worker is not None:
                    if self.vision_worker.start():
                        self._vision_stop_reason = "running"
                self.navigator.start()
                # LAS2 预热放后台：首帧编译 ~80 s（热缓存）起，等到开 navmesh 会话才编就会卡住首帧。
                # 子进程模式下这里拉起的是 .venv_las 的 3.14 进程，主后端不必自带 torch，仍是非阻塞。
                self.navmesh.prewarm()
                self.executive.start()
                self._started = True
                self._last_error = None
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"[:500]
                self.stop()
                raise

    def _navigator_complete_goal(self, reason: str) -> None:
        """导航总时限到期时同时撤销语义单槽，避免后台继续刷新图片。"""
        self._clear_pending_semantic_intent()
        self.vision.clear_main_llm_semantic_request(reason)
        self.autonomy.complete_goal(reason)

    def _start_vmc_calibration(self) -> None:
        host_vmc = self.host_vmc
        relay = self.vmc_idle
        if host_vmc is None or relay is None:
            return
        if not self.config.vmc_idle.enabled or not self.config.vmc_idle.manage_host_output:
            return
        stop_event = threading.Event()
        self._vmc_calibration_stop = stop_event

        def calibrate() -> None:
            while not stop_event.is_set():
                if not host_vmc.snapshot()["active"]:
                    if not host_vmc.start():
                        stop_event.wait(_VMC_CALIBRATION_RETRY_SECONDS)
                        continue
                    if stop_event.is_set():
                        return
                # 首次启动要给基准，宿主暂停或 VMC 输出重启后丢掉的基准也要补。
                # 后者如果放任普通帧自锁，恢复后的第一个动画姿势就会成为手腕
                # 朝向与手指弯曲的零点，整套骨骼会一直错位。
                if not relay.needs_recalibration():
                    stop_event.wait(_VMC_CALIBRATION_IDLE_POLL_SECONDS)
                    continue
                relay.hold_calibration(reason="waiting_for_host_t_pose")
                calibrated = host_vmc.calibrate_rest_pose(
                    lambda: relay.reset_calibration(reason="host_t_pose"),
                    stop_event=stop_event,
                )
                if stop_event.is_set():
                    return
                if calibrated:
                    # 握手只是一次 POST，立刻回到循环顶部不会经过任何等待。而基准要等
                    # 宿主的 rawRestPose 帧真正到达、并通过 _require_t_pose_frame 的
                    # 解剖学校验才会锁上（vmc_idle._finalize_pending_locked 里置
                    # _had_baseline）。在那之前 needs_recalibration() 恒为真，不歇一下
                    # 就会变成一个打满宿主 API 的紧循环。等过 T Pose 的时长，让帧有机会
                    # 到达，再判断基准是否真的锁上。
                    stop_event.wait(_VMC_T_POSE_WINDOW_SECONDS)
                    continue
                if relay.has_baseline():
                    # 曾经有过基准：保持拒绝普通帧并继续重试，角色停在最后一帧，
                    # 而不是拿动画帧重新自锁出一个错误的静止姿势。
                    relay.require_rest_baseline(reason="t_pose_unavailable")
                else:
                    # 首次校准就失败：宿主可能没有可用的 T Pose 接口，退化为
                    # 由普通帧自锁，至少让待机中转可用。
                    relay.reset_calibration(reason="t_pose_unavailable")
                stop_event.wait(_VMC_CALIBRATION_RETRY_SECONDS)

        self._vmc_calibration_thread = threading.Thread(
            target=calibrate,
            name="neko-vmc-rest-calibration",
            daemon=True,
        )
        self._vmc_calibration_thread.start()

    def vmc_recalibrate(
        self,
        reason: Any = "panel_recalibrate",
        accept_current_pose: Any = False,
    ) -> dict[str, Any]:
        """重新锁定 VMC 静止基准，用来救「动作一直是歪的」。

        手腕朝向和手指弯曲的零点一旦锁在错误的姿势上，之后每一帧都带着同样的
        偏移，而中转本身一个错误都不报——`last_error` 是空的、帧也在正常接收，
        所以除了「看起来不对」以外没有任何信号。这条入口就是给那一刻用的。

        最关键的约束是**按了不能比不按更糟**：清掉基准之后如果没有人去重建，
        中转会一直拒绝普通帧、角色停在最后一帧，从「歪着能动」变成「正着不
        动」。所以先确认真的有校准线程会跑这次握手，再动状态；确认不了就原样
        拒绝，并在 reason 里给出退路。
        """
        normalized_reason = (
            str(reason or "panel_recalibrate").replace("\x00", "").strip()[:64]
            or "panel_recalibrate"
        )
        with self._lock:
            relay = self.vmc_idle
            thread = self._vmc_calibration_thread
        if relay is None or not self.config.vmc_idle.enabled:
            return {
                "accepted": False,
                "mode": "none",
                "reason": "VMC idle relay is disabled or not initialized",
                "calibration": {},
            }
        if accept_current_pose is True:
            # 退路：不等宿主 T Pose，下一个完整帧直接成为新基准。宿主给不出
            # T Pose 时（没有托管输出、REST 接口不通、握手反复超时）这是唯一能
            # 让中转重新动起来的办法。代价是基准质量取决于按下那一刻的姿势，
            # 所以不做默认——但它必须存在，否则严格路径失败就没有出口了。
            relay.reset_calibration(reason=normalized_reason)
            return {
                "accepted": True,
                "mode": "accept_current_pose",
                "reason": normalized_reason,
                "calibration": relay.snapshot().get("calibration", {}),
            }
        if not self.config.vmc_idle.manage_host_output or thread is None or not thread.is_alive():
            # 没有校准线程就没有人去请求 T Pose。此时清掉基准等于把角色永久冻在
            # 最后一帧，比错位更糟，所以一个字段都不改。
            return {
                "accepted": False,
                "mode": "none",
                "reason": (
                    "no host T-pose handshake is available (vmc_idle.manage_host_output "
                    "is off or the calibration worker is not running); retry with "
                    "accept_current_pose=true to lock the next ordinary frame instead"
                ),
                "calibration": relay.snapshot().get("calibration", {}),
            }
        relay.require_rest_baseline(reason=normalized_reason)
        return {
            "accepted": True,
            "mode": "host_t_pose",
            "reason": normalized_reason,
            "calibration": relay.snapshot().get("calibration", {}),
        }

    def _stop_vmc_calibration(self) -> None:
        self._vmc_calibration_stop.set()
        thread = self._vmc_calibration_thread
        if thread and thread.is_alive():
            thread.join(timeout=min(4.0, self.config.vmc_idle.host_api_timeout_seconds + 0.5))
        self._vmc_calibration_thread = None

    def _on_motion_started(self, command: BodyCommand, duration_s: float) -> None:
        if command.kind != "reach_and_grab" or self.osc is None:
            return
        action_id = command.action_id
        side = str(command.params["side"])

        def action_is_current() -> bool:
            if self.scheduler is None:
                return False
            snapshot = self.scheduler.snapshot()
            current = snapshot.get("current_action") or {}
            return (
                snapshot.get("output_enabled") is True
                and current.get("id") == action_id
                and current.get("name") == "reach_and_grab"
            )

        self.osc.schedule_input_pulse(
            "grab",
            side,
            delay_s=max(0.0, duration_s * 0.85),
            guard=action_is_current,
        )

    # LAS2 收尾（按真实 pid 收整棵树 + 等子进程退出 + 释放共享内存）在子进程正忙着
    # 编译时实测要 16.7 s（2026-11-05，--offline 冷启也是这个数），空闲已就绪时 ~1 s。
    # 退出路径上不值得为「编译中」这种情况等十几秒：taskkill /T /F 与 job 的
    # KILL_ON_JOB_CLOSE 已经保证子进程活不下来，等不到就继续拆其余资源。
    _STOP_NAVMESH_SHUTDOWN_BUDGET_S = 3.0

    def stop(self) -> None:
        """按依赖顺序拆掉全部运行时资源。

        每一步都单独计时并吞异常：拆卸是「尽力做完」而不是「做对」，任何一步失败都
        不该让后面的资源泄漏，更不该让进程退不出去。最后打一行 service_stop_steps，
        把「关机为什么慢」变成可直接读到的数字（以前它只表现为「关不掉」）。
        """
        timings: dict[str, float] = {}
        # 先停中层大脑与 SSE 黑板，避免停机途中再发新航点或阻塞 SSE 长连接。
        self._run_stop_step(timings, "executive_stop", self.executive.stop)
        self._run_stop_step(timings, "blackboard_close", self.blackboard.close)
        # 先停 navmesh 控制环（它会在 OSC/scheduler 拆除前发一次停车）。
        self._run_stop_step(timings, "navmesh_stop", self.navmesh.stop)
        # 会话 stop 不关 LAS2 子进程（已编译的进程要跨会话复用），只有后端收工才释放它。
        self._run_stop_step(
            timings,
            "navmesh_shutdown",
            self.navmesh.shutdown,
            budget_s=self._STOP_NAVMESH_SHUTDOWN_BUDGET_S,
        )
        with self._lock:
            # 先解除授权，释放虚拟控制器叠加层和 OSC 回退，再拆除 worker/套接字。
            self._pending_semantic_intent = None
            self._run_stop_step(
                timings,
                "autonomy_disarm",
                lambda: self.autonomy.disarm("backend_stopped"),
            )
            self._run_stop_step(timings, "navigator_stop", self.navigator.stop)
            self._run_stop_step(timings, "ardy_vel_drive", self._stop_ardy_vel_drive_thread)
            self._run_stop_step(timings, "vmc_calibration", self._stop_vmc_calibration)
            self._run_stop_step(
                timings,
                "vision_worker",
                lambda: self._stop_vision_worker_locked(reason="backend_stopped"),
            )
            self._run_stop_step(timings, "vision_close", self.vision.close)
            if self.driver_log:
                self._run_stop_step(timings, "driver_log", self.driver_log.stop)
            if self.vrchat_log:
                self._run_stop_step(timings, "vrchat_log", self.vrchat_log.stop)
                self.vrchat_log = None
            if self.action_timeline:
                self._run_stop_step(timings, "action_timeline", self.action_timeline.close)
            if self.osc:
                self._run_stop_step(timings, "osc", self.osc.stop)
            if self.scheduler:
                self._run_stop_step(timings, "scheduler", self.scheduler.shutdown)
            if self.host_vmc:
                self._run_stop_step(timings, "host_vmc", self.host_vmc.stop)
            if self.ardy:
                self._run_stop_step(timings, "ardy", self.ardy.stop)
            if self.vmc_idle:
                self._run_stop_step(timings, "vmc_idle", self.vmc_idle.stop)
            self.driver_log = None
            self.action_timeline = None
            self.osc = None
            self.scheduler = None
            self.host_vmc = None
            self.ardy = None
            self._idle_source = None
            self.vmc_idle = None
            self._started = False
        _emit_event(
            "service_stop_steps",
            total_s=round(sum(timings.values()), 2),
            steps=timings,
        )

    def _run_stop_step(
        self,
        timings: dict[str, float],
        name: str,
        action: Callable[[], Any],
        *,
        budget_s: float | None = None,
    ) -> None:
        """执行一步拆卸：计时、吞异常；给了 budget_s 就限时，超时后让它在后台收尾。

        限时步骤必须放到后台线程：它多半卡在子进程 wait 或第三方库的 join 上，主线程
        不能陪着等——退出路径的总时长由调用方（后端进程的看门狗）兜底。
        """
        started = time.perf_counter()
        try:
            if budget_s is None:
                action()
            else:
                worker = threading.Thread(
                    target=action,
                    name=f"backend-stop-{name}",
                    daemon=True,
                )
                worker.start()
                worker.join(timeout=budget_s)
                if worker.is_alive():
                    _emit_event(
                        "stop_step_budget_exceeded",
                        step=name,
                        budget_s=budget_s,
                    )
        except Exception as exc:  # noqa: BLE001 - 拆卸失败只留痕，不能挡住退出
            _emit_event(
                "stop_step_failed",
                step=name,
                error=f"{type(exc).__name__}: {exc}"[:240],
            )
        finally:
            timings[name] = round(time.perf_counter() - started, 2)

    def _release_all_inputs(self) -> None:
        """用于自主控制和关闭路径的尽力急停释放。"""
        self._clear_ardy_vel_drive_state(stop_osc=False)
        scheduler = self.scheduler
        if scheduler is not None:
            try:
                scheduler.submit("input_release", {"side": "all"})
            except Exception:
                pass
        osc = self.osc
        if osc is not None:
            try:
                osc.cancel_scheduled_inputs()
            except Exception:
                pass
            try:
                osc.stop_all_axes()
            except Exception:
                pass

    def autonomy_snapshot(self) -> dict[str, Any]:
        result = self.autonomy.snapshot()
        result["navigation"] = self.navigator.snapshot()
        with self._lock:
            pending = self._pending_semantic_intent
            result["pending_semantic_intent"] = (
                {
                    "request_id": pending.get("request_id"),
                    "action": pending.get("action"),
                    "text": pending.get("text"),
                    "selector": dict(pending.get("selector") or {}),
                    "route_planning": pending.get("route_planning") is True,
                }
                if isinstance(pending, Mapping)
                else None
            )
        return result

    def _clear_pending_semantic_intent(self) -> None:
        with self._lock:
            self._pending_semantic_intent = None

    def autonomy_arm(self, ttl_s: Any = None) -> dict[str, Any]:
        try:
            normalized = None if ttl_s is None else float(ttl_s)
        except (TypeError, ValueError, OverflowError):
            return {"accepted": False, "reason": "ttl_s must be a number", **self.autonomy.snapshot()}
        return {"accepted": True, **self.autonomy.arm(ttl_s=normalized)}

    def autonomy_disarm(self, reason: Any = "manual_disarm") -> dict[str, Any]:
        normalized_reason = str(reason or "manual_disarm")
        self._clear_pending_semantic_intent()
        self.vision.clear_main_llm_semantic_request(normalized_reason)
        return {"accepted": True, **self.autonomy.disarm(normalized_reason)}

    def autonomy_goal(
        self,
        text: Any,
        kind: Any = "explore",
        target_id: Any = None,
        selector: Any = None,
        constraints: Any = None,
        based_on_revision: Any = None,
        target_ref: Any = None,
        frame_revision: Any = None,
    ) -> dict[str, Any]:
        normalized_kind = str(kind or "explore").strip().lower()
        raw_target_id = str(target_id or "").replace("\x00", "").strip()
        raw_target_ref = str(target_ref or "").replace("\x00", "").strip().upper()
        if len(raw_target_id) > 96:
            return {
                **self.autonomy.snapshot(),
                "accepted": False,
                "reason_code": "invalid_target_id",
                "reason": "target_id must not exceed 96 characters",
            }
        if len(raw_target_ref) > 8:
            return {
                **self.autonomy.snapshot(),
                "accepted": False,
                "reason_code": "invalid_target_ref",
                "reason": "target_ref must not exceed 8 characters",
            }
        normalized_target_id = raw_target_id or None
        normalized_target_ref = raw_target_ref or None
        world = self.vision.snapshot()
        # 用提交瞬间的世界同步 revision；target_ref 可以来自十秒前的画面，但执行
        # 只能锁定此刻仍在视野中的同一个稳定实体。
        self.autonomy.update_world(world)
        autonomy = self.autonomy.snapshot()
        targeted_kinds = {"approach", "approach_observe", "follow", "interact", "socialize"}
        if normalized_kind in targeted_kinds and not autonomy.get("armed"):
            return {
                **autonomy,
                "accepted": False,
                "reason_code": "manual_arm_required",
                "reason": "VRChat autonomy is not manually armed",
            }
        resolved_by: str | None = None
        if normalized_target_ref:
            if normalized_kind not in targeted_kinds:
                return {
                    **autonomy,
                    "accepted": False,
                    "reason_code": "target_ref_unsupported_for_goal",
                    "reason": "target_ref is only supported for targeted autonomy goals",
                }
            if normalized_target_id:
                return {
                    **autonomy,
                    "accepted": False,
                    "reason_code": "target_selector_conflict",
                    "reason": "target_ref and target_id cannot be used together",
                }
            resolved = self._resolve_target_ref(normalized_target_ref, frame_revision)
            if not resolved.get("accepted"):
                return {**autonomy, **resolved}
            normalized_target_id = str(resolved["target_id"])
            resolved_by = "frame_target_ref"
        if normalized_kind in targeted_kinds:
            vision = world.get("vision") or {}
            semantic = vision.get("semantic") if isinstance(vision, Mapping) else {}
            if isinstance(semantic, Mapping) and semantic.get("last_error"):
                return {
                    "accepted": False,
                    "reason": "semantic vision is degraded; only safe exploration is allowed",
                    **self.autonomy.snapshot(),
                }
            if normalized_target_id is None:
                return {
                    **autonomy,
                    "accepted": False,
                    "reason_code": "target_id_required",
                    "reason": "target_ref and frame_revision are required for a visual target",
                    "instruction": "调用 vrc_vision_frame(overlay=true)，选择 T 编号后重试。",
                }
            visible_entity = self._visible_entity_by_id(world, normalized_target_id)
            if visible_entity is None:
                return {
                    **autonomy,
                    "accepted": False,
                    "reason_code": "target_id_not_visible",
                    "reason": "selected target is not currently visible in the latest world snapshot",
                    "target_ref": normalized_target_ref,
                    "instruction": "重新调用 vrc_vision_frame(overlay=true) 并选择当前画面中的 T 编号。",
                }
        # 方向记忆拒绝收口在这里：autonomy_wander_step 会先自己查一次（它必须在
        # 消费路线任务之前拒绝），但直接调 autonomy_goal(kind="wander") 的路径也
        # 必须走同一道闸，否则绕过工具层就能把刚撞过两次的方向再提一遍。
        refusal = self._refuse_blocked_bearing(normalized_kind, constraints)
        if refusal is not None:
            return refusal
        result = self.autonomy.submit_goal(
            text,
            kind,
            normalized_target_id,
            selector,
            constraints,
            based_on_revision,
        )
        if resolved_by:
            result["resolved_by"] = resolved_by
            result["resolved_target_ref"] = normalized_target_ref
            result["resolved_target_id"] = normalized_target_id
        if result.get("accepted"):
            # 任何显式新目标都会替换尚未完成的“识别后继续”意图。自动续接路径
            # 会在调用本方法前先取出并清空待决项，因此不会误删自己的数据。
            self._clear_pending_semantic_intent()
            goal = result.get("goal") if isinstance(result.get("goal"), Mapping) else {}
            if normalized_kind == "wander":
                # 方向分数来自主 LLM 当前画面，只写入短期预测记忆；导航器不能依据
                # 分数替 LLM 选择下一段路线。实测状态和撞墙历史由 DirectionMemory 保留。
                goal_constraints = (
                    goal.get("constraints")
                    if isinstance(goal.get("constraints"), Mapping)
                    else {}
                )
                direction_scores = goal_constraints.get("direction_scores")
                if isinstance(direction_scores, Mapping):
                    self.navigator.update_direction_scores(direction_scores)
            normalized_selector = goal.get("selector") if isinstance(goal.get("selector"), Mapping) else None
            if normalized_selector is not None:
                # 建立被动任务，不在这里调用模型。插件会把这张图并入当前/下一次
                # 主 LLM 对话，LocalNavigator 在此期间继续自己的高频循环。
                result["semantic_request"] = self.vision.request_main_llm_semantics(
                    normalized_selector,
                    reason="autonomy_selector_submitted",
                    force=True,
                )
            else:
                self.vision.clear_main_llm_semantic_request("goal_replaced_without_selector")
        return result

    def _refuse_blocked_bearing(
        self,
        kind: str,
        constraints: Any,
    ) -> dict[str, Any] | None:
        """已确认封死的方向一律拒绝；返回 None 表示放行。

        只管 wander：它是唯一由主 LLM 自选方向的行为。人物绑定的 approach/follow
        有具体目标，方向由目标决定，不该被扇区记忆挡下来。

        拒绝载荷刻意只有四个键，不带 autonomy 快照：这不是一次执行结果，多余的
        字段会让主 LLM 以为动作已经发生。也刻意**不**替它换一个方向——选路权在主
        LLM，本地静默换向会让它以为自己选的方向可走。
        """
        if kind != "wander" or not isinstance(constraints, Mapping):
            return None
        raw = constraints.get("turn_deg")
        if raw is None:
            return None
        try:
            bearing = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(bearing):
            return None
        if not self.navigator.should_refuse_bearing(bearing):
            return None
        return {
            "accepted": False,
            "reason_code": "recent_direction_blocked",
            "blocked_bearing_deg": bearing,
            "route_choice_owner": "main_llm",
        }

    def autonomy_wander_step(
        self,
        direction: Any,
        route_request_id: Any,
    ) -> dict[str, Any]:
        """消费主 LLM 当前路线任务并提交一段不绑定人物的短闲逛。"""
        normalized_direction = str(direction or "").replace("\x00", "").strip().lower()
        if normalized_direction not in _WANDER_DIRECTION_TURN_DEG:
            return {
                **self.autonomy_snapshot(),
                "accepted": False,
                "movement_started": False,
                "reason_code": "invalid_wander_direction",
                "reason": "direction must be left, forward or right",
            }
        normalized_request_id = (
            str(route_request_id or "").replace("\x00", "").strip()[:128]
        )
        if not normalized_request_id:
            return {
                **self.autonomy_snapshot(),
                "accepted": False,
                "movement_started": False,
                "reason_code": "route_request_id_required",
                "reason": "no injected main-LLM wander route is bound to this call",
            }

        # 用服务锁把“核对待决意图 → 消费精确图片请求 → 提交目标”串成一个原子
        # 控制事务，避免迟到工具调用覆盖用户刚提交的新目标。
        with self._lock:
            pending = self._pending_semantic_intent
            if not isinstance(pending, Mapping) or pending.get("route_planning") is not True:
                return {
                    **self.autonomy_snapshot(),
                    "accepted": False,
                    "movement_started": False,
                    "reason_code": "no_pending_wander_route",
                    "reason": "there is no pending main-LLM wander route",
                }
            expected_request_id = str(pending.get("request_id") or "")[:128]
            if normalized_request_id != expected_request_id:
                return {
                    **self.autonomy_snapshot(),
                    "accepted": False,
                    "movement_started": False,
                    "reason_code": "wander_route_request_mismatch",
                    "reason": "the injected route request was replaced before execution",
                }
            # 方向记忆拒绝必须在消费配对任务之前：拒绝不是执行结果，路线任务要原样
            # 留着让主 LLM 看着同一张画面重选。autonomy_goal 里还有同一道闸兜住直接
            # 提交的路径，但那道闸在消费之后才生效，所以这里必须先自己查一次。
            blocked_bearing = _WANDER_DIRECTION_TURN_DEG[normalized_direction]
            refusal = self._refuse_blocked_bearing(
                "wander", {"turn_deg": blocked_bearing}
            )
            if refusal is not None:
                return refusal
            claimed = self.vision.consume_main_llm_route_request(
                normalized_request_id
            )
            if not claimed.get("accepted"):
                reason_code = str(claimed.get("reason_code") or "route_request_rejected")
                if reason_code not in {
                    "route_request_id_mismatch",
                    "request_is_not_wander_route",
                }:
                    self._pending_semantic_intent = None
                return {
                    **self.autonomy_snapshot(),
                    "accepted": False,
                    "movement_started": False,
                    "reason_code": reason_code,
                    "reason": "the paired wander-route frame is no longer executable",
                    "route_request": dict(claimed),
                }

            pending = dict(pending)
            self._pending_semantic_intent = None
            raw_constraints = (
                dict(pending.get("constraints") or {})
                if isinstance(pending.get("constraints"), Mapping) else {}
            )
            try:
                requested_duration = float(raw_constraints.get("max_duration_s", 2.0))
            except (TypeError, ValueError, OverflowError):
                requested_duration = 2.0
            if not math.isfinite(requested_duration):
                requested_duration = 2.0
            constraints: dict[str, Any] = {
                "turn_deg": _WANDER_DIRECTION_TURN_DEG[normalized_direction],
                "max_duration_s": min(3.0, max(1.0, requested_duration)),
            }
            try:
                forward_axis = float(raw_constraints.get("max_forward_axis"))
            except (TypeError, ValueError, OverflowError):
                forward_axis = math.nan
            if math.isfinite(forward_axis) and 0.05 <= forward_axis <= 1.0:
                constraints["max_forward_axis"] = forward_axis

            # 明确传入 target_id=None、selector=None。路线方向永远不能升级为人物
            # 绑定；要接近或跟随人物必须重新走 T 编号与稳定 ID 流程。
            result = self.autonomy_goal(
                pending.get("text") or "在附近随便逛逛",
                "wander",
                None,
                None,
                constraints,
                claimed.get("frame_revision"),
            )
            return {
                "action": "wander",
                "movement_started": bool(result.get("accepted")),
                "resolved_by": "main_llm_wander_step",
                "direction": normalized_direction,
                "route_binding": {
                    "request_id": normalized_request_id,
                    "frame_revision": claimed.get("frame_revision"),
                    "request_age_ms": claimed.get("request_age_ms"),
                    "frame_age_ms": claimed.get("frame_age_ms"),
                    "target_binding": "none",
                },
                **result,
            }

    @staticmethod
    def _visible_entity_by_id(
        world: Mapping[str, Any], target_id: str | None,
    ) -> Mapping[str, Any] | None:
        """只按精确稳定 ID 取当前可见实体，不按标签或置信度猜目标。"""
        if not target_id:
            return None
        entities = world.get("entities") if isinstance(world.get("entities"), list) else []
        for entity in entities:
            if not isinstance(entity, Mapping):
                continue
            if str(entity.get("id") or "") == target_id and entity.get("visible") is True:
                return entity
        return None

    def _remember_target_refs(self, frame: Mapping[str, Any]) -> None:
        """缓存一次真正画进 JPEG 的 T 编号映射；不写磁盘、不保存像素。"""
        overlay = frame.get("overlay") if isinstance(frame.get("overlay"), Mapping) else {}
        if overlay.get("paired") is not True or overlay.get("drawn") is not True:
            return
        try:
            revision = int(overlay.get("revision"))
        except (TypeError, ValueError, OverflowError):
            return
        candidates = overlay.get("candidates") if isinstance(overlay.get("candidates"), list) else []
        refs: dict[str, str] = {}
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            ref = str(candidate.get("ref") or "").strip().upper()[:8]
            stable_id = str(candidate.get("target_id") or "").strip()[:96]
            if ref.startswith("T") and ref[1:].isdigit() and stable_id:
                refs[ref] = stable_id
        if not refs:
            return
        now = time.monotonic()
        with self._lock:
            self._prune_target_refs_locked(now)
            self._target_ref_cache[revision] = {
                "stored_at": now,
                "frame_id": str(overlay.get("frame_id") or "")[:128] or None,
                "refs": refs,
            }
            while len(self._target_ref_cache) > _TARGET_REF_CACHE_LIMIT:
                oldest = next(iter(self._target_ref_cache))
                self._target_ref_cache.pop(oldest, None)

    def _prune_target_refs_locked(self, now: float) -> None:
        expired = [
            revision
            for revision, entry in self._target_ref_cache.items()
            if now - float(entry.get("stored_at", 0.0) or 0.0) > _TARGET_REF_CACHE_TTL_S
        ]
        for revision in expired:
            self._target_ref_cache.pop(revision, None)

    def _resolve_target_ref(self, target_ref: str, frame_revision: Any) -> dict[str, Any]:
        """把 T 编号和帧版本原子解析为稳定 ID；任何歧义都拒绝。"""
        if not target_ref.startswith("T") or not target_ref[1:].isdigit() or int(target_ref[1:]) < 1:
            return {
                "accepted": False,
                "reason_code": "invalid_target_ref",
                "reason": "target_ref must look like T1 or T2",
            }
        if isinstance(frame_revision, bool):
            normalized_revision = None
        else:
            try:
                numeric_revision = float(frame_revision)
                normalized_revision = int(numeric_revision) if math.isfinite(numeric_revision) and numeric_revision.is_integer() else None
            except (TypeError, ValueError, OverflowError):
                normalized_revision = None
        if normalized_revision is None or normalized_revision < 0:
            return {
                "accepted": False,
                "reason_code": "frame_revision_required",
                "reason": "a non-negative frame_revision is required with target_ref",
            }
        now = time.monotonic()
        with self._lock:
            self._prune_target_refs_locked(now)
            entry = self._target_ref_cache.get(normalized_revision)
            if entry is None:
                return {
                    "accepted": False,
                    "reason_code": "target_ref_revision_unavailable",
                    "reason": "the selected overlay revision is unavailable or expired",
                    "frame_revision": normalized_revision,
                    "instruction": "重新调用 vrc_vision_frame(overlay=true) 获取当前 T 编号。",
                }
            refs = entry.get("refs") if isinstance(entry.get("refs"), Mapping) else {}
            stable_id = str(refs.get(target_ref) or "")[:96]
            if not stable_id:
                return {
                    "accepted": False,
                    "reason_code": "target_ref_not_found",
                    "reason": "target_ref was not present in the selected overlay revision",
                    "target_ref": target_ref,
                    "frame_revision": normalized_revision,
                    "available_refs": sorted(str(item) for item in refs),
                }
        return {
            "accepted": True,
            "target_id": stable_id,
            "target_ref": target_ref,
            "frame_revision": normalized_revision,
        }

    def autonomy_intent(
        self,
        action: Any,
        text: Any = None,
        target_id: Any = None,
        target_type: Any = "npc",
        target_label: Any = None,
        min_confidence: Any = 0.25,
        constraints: Any = None,
    ) -> dict[str, Any]:
        """把 Agent 的单步自然语言意图收紧为安全的本地导航目标。

        普通插件执行器一次通常只调用一个 entry，无法可靠地先观察、再复制 ID、
        最后提交目标。这里仅在当前画面恰好有一个经语义确认的匹配实体时替它完成
        这段机械绑定；多个候选仍交还主 LLM 选择，绝不按置信度偷偷挑人。
        """
        normalized_action = str(action or "").replace("\x00", "").strip().lower()
        if normalized_action == "status":
            return {"accepted": True, "action": "status", **self.autonomy_snapshot()}
        if normalized_action == "stop":
            return {"action": "stop", **self.autonomy_stop("agent_navigation_stop")}
        if normalized_action == "inspect_occluded_area":
            return {
                **self.autonomy.snapshot(),
                "accepted": False,
                "action": normalized_action,
                "reason_code": "unsupported_spatial_navigation",
                "reason": (
                    "local avoidance relies on a 2.5D incremental occupancy grid "
                    "(requires stereo depth and the local navigator to be enabled); "
                    "it spans only traversed areas and has no cross-occlusion global "
                    "reasoning, so it cannot route to or verify an occluded area"
                ),
                "instruction": "请让用户手动带路到可见位置，再观察新鲜画面。",
            }
        if normalized_action not in {"find", "approach", "follow", "depart", "wander"}:
            return {
                **self.autonomy.snapshot(),
                "accepted": False,
                "reason_code": "invalid_action",
                "reason": "action must be find, approach, follow, depart, wander, stop or status",
            }

        autonomy = self.autonomy.snapshot()
        if not autonomy.get("armed"):
            return {
                **autonomy,
                "accepted": False,
                "reason_code": "manual_arm_required",
                "reason": "VRChat autonomy is not manually armed",
                "instruction": "请先在 AnyaDance 身体调试台点击“启用自主控制”，再重试移动命令。",
            }
        if constraints is not None and not isinstance(constraints, Mapping):
            return {
                **autonomy,
                "accepted": False,
                "reason_code": "invalid_constraints",
                "reason": "constraints must be an object",
            }

        # 离开当前位置和 LLM 规划的闲逛路段都不是“选一个人”，不能为了复用
        # 目标导航而伪造 person selector。wander 的 constraints.turn_deg 必须由
        # LLM 看当前画面后明确给出；后台 Agent 没有带上方向时，把最新配对画面
        # 交回主多模态 LLM 规划，绝不能由导航器本地猜一条路线。
        if normalized_action in {"depart", "wander"}:
            world = self.vision.snapshot()
            self.autonomy.update_world(world)
            status = world.get("status") if isinstance(world.get("status"), Mapping) else {}
            revision = int(status.get("revision", 0) or 0)
            normalized_text = str(text or "").replace("\x00", "").strip()[:256]
            has_wander_direction = (
                normalized_action != "wander"
                or (
                    isinstance(constraints, Mapping)
                    and constraints.get("turn_deg") is not None
                )
            )
            if not has_wander_direction:
                # 旧目标必须先停稳；只保留手动 arm，等待主模型基于这张图提交
                # 一条最多三秒的短路段。该请求只驻留内存，不写原图到磁盘。
                self.autonomy.complete_goal("wander_intent_waiting_for_route")
                self.vision.clear_main_llm_semantic_request(
                    "wander_intent_replaces_semantic_request"
                )
                route_request = self.vision.request_main_llm_semantics(
                    {
                        "semantic_type": "object",
                        "label": "safe visible walkable direction",
                        "min_confidence": 0.0,
                    },
                    reason="agent_wander_direction_unresolved",
                    force=True,
                )
                if route_request.get("accepted"):
                    request_id = str(route_request.get("request_id") or "")[:128]
                    with self._lock:
                        self._pending_semantic_intent = {
                            "request_id": request_id,
                            "action": "wander",
                            "text": normalized_text or "在附近随便逛逛",
                            "selector": {},
                            "constraints": (
                                dict(constraints) if isinstance(constraints, Mapping) else {}
                            ),
                            "route_planning": True,
                        }
                    return {
                        **self.autonomy.snapshot(),
                        "accepted": False,
                        "route_request_accepted": True,
                        "completed": False,
                        "action": "wander",
                        "reason_code": "wander_direction_pending",
                        "reason": "the main multimodal LLM must choose a direction from the paired frame",
                        "pending_route": True,
                        "movement_started": False,
                        "route_request": route_request,
                        "instruction": (
                            "最新画面已交给主多模态模型选择单段路线；当前尚未移动。"
                            "不要声称已经出发，也不要重复提交闲逛；主模型会根据画面提交 turn_deg。"
                        ),
                    }
                return {
                    **self.autonomy.snapshot(),
                    "accepted": False,
                    "route_request_accepted": False,
                    "completed": False,
                    "action": "wander",
                    "reason_code": "wander_direction_frame_unavailable",
                    "reason": "no fresh paired frame is available for main-LLM route planning",
                    "pending_route": False,
                    "movement_started": False,
                    "route_request": route_request,
                    "instruction": "没有可供主模型规划路线的新鲜画面，动作没有开始。",
                }
            result = self.autonomy_goal(
                normalized_text or (
                    "离开当前位置" if normalized_action == "depart" else "在附近随便逛逛"
                ),
                normalized_action,
                None,
                None,
                constraints,
                revision,
            )
            return {
                "action": normalized_action,
                "movement_started": bool(result.get("accepted")),
                "resolved_by": (
                    "llm_planned_local_step"
                    if normalized_action == "wander"
                    else "bounded_local_behavior"
                ),
                **result,
            }

        normalized_type = str(target_type or "").replace("\x00", "").strip().lower()[:32]
        normalized_label = str(target_label or "").replace("\x00", "").strip()[:64]
        try:
            normalized_confidence = float(min_confidence)
        except (TypeError, ValueError, OverflowError):
            normalized_confidence = math.nan
        if not math.isfinite(normalized_confidence) or not 0.0 <= normalized_confidence <= 1.0:
            return {
                **autonomy,
                "accepted": False,
                "reason_code": "invalid_min_confidence",
                "reason": "min_confidence must be between 0 and 1",
            }
        selector: dict[str, Any] = {"min_confidence": normalized_confidence}
        if normalized_type:
            selector["semantic_type"] = normalized_type
        if normalized_label:
            selector["label"] = normalized_label
        if len(selector) == 1:
            return {
                **autonomy,
                "accepted": False,
                "reason_code": "selector_required",
                "reason": "target_type or target_label is required",
            }

        world = self.vision.snapshot()
        # 普通 Agent entry 可能正好落在 detector 回调之间；用本次精确快照同步
        # revision，避免把自己刚读到的 revision 误判成“来自未来”。
        self.autonomy.update_world(world)
        status = world.get("status") if isinstance(world.get("status"), Mapping) else {}
        revision = int(status.get("revision", 0) or 0)
        normalized_text = str(text or "").replace("\x00", "").strip()[:256]
        if normalized_action == "find":
            result = self.autonomy_goal(
                normalized_text or f"寻找 {normalized_label or normalized_type}",
                "explore",
                None,
                selector,
                constraints,
                revision,
            )
            return {"action": "find", "resolved_by": "semantic_selector", **result}

        normalized_target_id = str(target_id or "").replace("\x00", "").strip()[:96]
        if normalized_action == "approach" and not normalized_target_id and not normalized_text:
            navigation = self.navigator.snapshot()
            behavior = navigation.get("behavior") if isinstance(navigation.get("behavior"), Mapping) else {}
            outcome = behavior.get("last_outcome") if isinstance(behavior.get("last_outcome"), Mapping) else {}
            try:
                # 必须用 navigator 自己的时钟：这行原来是硬编码 time.monotonic()，跨域相减
                # 会得到负 age，被下面的 0.0 <= age 守卫静默拒绝，快路径永远走不到。
                # 必须用 navigator 自己的时钟。原先硬编码 time.monotonic()，跨域相减得负数，
                # 被下面的 0.0 <= age 守卫静默拒绝，快路径永远走不到。
                # 不设 getattr 兜底：兜底值恰好是错的域，宁可 AttributeError 炸出来。
                outcome_age_s = self.navigator._clock() - float(outcome.get("occurred_at_monotonic"))
            except (TypeError, ValueError, OverflowError):
                outcome_age_s = math.inf
            if (
                outcome.get("reason") == "approach_observe_complete"
                and 0.0 <= outcome_age_s <= 15.0
            ):
                return {
                    **self.autonomy.snapshot(),
                    "accepted": True,
                    "completed": True,
                    "action": normalized_action,
                    "movement_started": False,
                    "reason_code": "recent_approach_already_completed",
                    "reason": "the same unqualified background approach arrived after a recent completion",
                    "navigation": navigation,
                    "instruction": "最近一次接近观察已经完成；不要重复移动或创建语义任务。",
                }
        candidates = self._semantic_navigation_candidates(world, selector)
        if not normalized_target_id:
            if not candidates and not _selector_is_locally_detectable(selector):
                # 非人形目标：直接附上当前画面让主 LLM 一步估算方位并提交 wander。
                frame_result = self.vision.pull_frame(max_age_ms=2000)
                frame_data = frame_result.pop("data", None) if isinstance(frame_result, dict) else None
                return {
                    **self.autonomy.snapshot(),
                    "accepted": False,
                    "completed": False,
                    "action": normalized_action,
                    "reason_code": "target_not_locally_detectable",
                    "reason": (
                        "local detection only tracks humanoids; this target cannot be"
                        " resolved into a navigable entity"
                    ),
                    "pending_semantic": False,
                    "movement_started": False,
                    "frame": frame_result,
                    "frame_data": frame_data,
                    "instruction": (
                        "本机视觉只能锁定人物,海报/屏幕/家具无法导航。已附当前画面,立即"
                        "估算目标相对方位(正数左转、负数右转;目标在画面右侧填负值,"
                        "例如右前方填 -20)并调用 vrc_autonomy_goal(goal=\"朝目标"
                        "方向走走看\",kind=\"wander\",constraints={\"turn_deg\":估算角度,"
                        "\"max_duration_s\":3.0},based_on_revision=frame.revision)。"
                        "turn_deg 限 ±45°,更偏先 body_turn;max_duration_s 上限 3.0,"
                        "远处目标就填 3.0。不提交 target_id/target_ref/selector。"
                        "一段最多走 3~4 米,通常到不了:这是多段任务的第一段。"
                        "每段停下后你会收到新画面和 progress_m,那时再判断是继续提交下一段、"
                        "修正方向还是已经够近了。到达之前只能说朝那边走走看,不要说已经到了。"
                    ),
                }
            if not candidates:
                # 本地 person 检测只能给出稳定轨迹，无法断言它是 NPC、玩家还是
                # 海报。建立一次与当前画面配对的主多模态任务，并暂停旧目标；
                # commit 后若只得到一个匹配且仍可见的目标，后端会自动续接。
                # 这里只暂停旧目标，不撤销用户的手动 arm；语义任务完成后还要在
                # 同一授权会话里自动续接。complete_goal 会释放所有控制输入。
                self.autonomy.complete_goal("navigation_intent_waiting_for_semantics")
                self.vision.clear_main_llm_semantic_request(
                    "navigation_intent_replaces_semantic_request"
                )
                semantic_request = self.vision.request_main_llm_semantics(
                    selector,
                    reason="agent_navigation_target_unresolved",
                    force=True,
                )
                if semantic_request.get("accepted"):
                    request_id = str(semantic_request.get("request_id") or "")[:128]
                    with self._lock:
                        self._pending_semantic_intent = {
                            "request_id": request_id,
                            "action": normalized_action,
                            "text": normalized_text,
                            "selector": dict(selector),
                            "constraints": dict(constraints) if isinstance(constraints, Mapping) else constraints,
                        }
                    return {
                        **self.autonomy.snapshot(),
                        # accepted 只表示“移动目标已经进入执行态”。语义图片虽然已
                        # 成功排队，但角色尚未移动，不能复用 accepted=true 让上层
                        # 把两件事混为一谈。
                        "accepted": False,
                        "semantic_request_accepted": True,
                        "completed": False,
                        "action": normalized_action,
                        "reason_code": "semantic_target_pending",
                        "reason": "target semantics must be confirmed from the paired frame",
                        "pending_semantic": True,
                        "movement_started": False,
                        "semantic_request": semantic_request,
                        "instruction": (
                            "目标画面已交给主多模态模型确认；当前尚未移动。"
                            "不要重复提交移动，也不要声称已经到达；分类提交后后端会自动续接。"
                        ),
                    }
                return {
                    **self.autonomy.snapshot(),
                    "accepted": False,
                    "action": normalized_action,
                    "reason_code": "semantic_target_not_found",
                    "reason": "no verified target is visible and no paired semantic frame is available",
                    "pending_semantic": False,
                    "movement_started": False,
                    "semantic_request": semantic_request,
                    "instruction": "当前没有可确认的配对画面，动作没有开始。",
                }
            if len(candidates) != 1:
                return {
                    **autonomy,
                    "accepted": False,
                    "action": normalized_action,
                    "reason_code": "target_choice_required",
                    "reason": "multiple semantic targets match; the main LLM must choose an exact target_id",
                    "candidates": candidates,
                }
            normalized_target_id = str(candidates[0]["target_id"])
            resolved_by = "unique_semantic_target"
        else:
            resolved_by = "exact_target_id"
        # 高层的“走过去”默认是有限行为：到达后停稳并观察，而不是把永久目标
        # 留给主 LLM 一步步遥控。低层显式 follow 仍保持持续跟随语义。
        goal_kind = "approach_observe" if normalized_action == "approach" else normalized_action
        result = self.autonomy_goal(
            normalized_text or f"{normalized_action} {normalized_label or normalized_type}",
            goal_kind,
            normalized_target_id,
            None,
            constraints,
            revision,
        )
        return {
            "action": normalized_action,
            "resolved_by": resolved_by,
            "resolved_target_id": normalized_target_id,
            **result,
        }

    @staticmethod
    def _semantic_navigation_candidates(
        world: Mapping[str, Any],
        selector: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """返回当前可见且经语义确认的候选；负类别永远不能进入导航。"""
        expected_type = str(selector.get("semantic_type") or "").strip().lower()
        expected_label = str(selector.get("label") or "").strip().casefold()
        minimum = float(selector.get("min_confidence", 0.0) or 0.0)
        candidates: list[dict[str, Any]] = []
        entities = world.get("entities") if isinstance(world.get("entities"), list) else []
        for entity in entities:
            if not isinstance(entity, Mapping) or not entity.get("visible"):
                continue
            attributes = entity.get("attributes") if isinstance(entity.get("attributes"), Mapping) else {}
            semantic_type = str(attributes.get("semantic_type") or "").strip().lower()
            if not attributes.get("semantic_verified") or semantic_type in {
                "", "poster", "screen", "mirror", "unknown",
            }:
                continue
            label = str(entity.get("label") or "")
            confidence = float(entity.get("confidence", 0.0) or 0.0)
            if expected_type and semantic_type != expected_type:
                continue
            if expected_label and expected_label not in label.casefold():
                continue
            if confidence < minimum:
                continue
            candidates.append({
                "target_id": str(entity.get("id") or "")[:96],
                "label": label[:64],
                "semantic_type": semantic_type,
                "confidence": round(confidence, 4),
                "bearing_deg": attributes.get("bearing_deg"),
                "apparent_height": attributes.get("apparent_height"),
            })
        return candidates

    def autonomy_stop(self, reason: Any = "autonomy_stop") -> dict[str, Any]:
        normalized_reason = str(reason or "autonomy_stop")
        self._clear_pending_semantic_intent()
        self.vision.clear_main_llm_semantic_request(normalized_reason)
        return {"accepted": True, **self.autonomy.stop(normalized_reason)}

    def attach_vision(self, source: FrameSource, detector: FrameDetector) -> dict[str, Any]:
        """注入外部 detector；模型包和采集实现由调用方负责。"""
        with self._lock:
            self._stop_vision_worker_locked(reason="replaced")
            self._vision_source_factory = None
            self._vision_source_external = True
            self._vision_source = source
            self.vision.set_backends(detector=detector)
            worker: VisionWorker | None = None
            try:
                worker = self._new_vision_worker(source)
                self.vision_worker = worker
                started = self._started and worker.start()
                if self._started and not started:
                    # 后端已运行时，启动失败代表这次注入没有接管成功；关闭
                    # source 并清掉 worker，避免后续 start() 复用坏对象。
                    failure_status = worker.status()
                    worker.stop()
                    self.vision_worker = None
                    self._vision_source = None
                    self._vision_stop_reason = "attach_start_failed"
                    self.vision.set_capture_state(False, "attach_start_failed")
                    return {
                        "attached": False,
                        "started": False,
                        "reason": failure_status.get("last_error") or "vision worker failed to start",
                        "worker": failure_status,
                    }
                if started:
                    self._vision_stop_reason = "running"
            except Exception as exc:
                # 注入失败时立即释放外部 source，避免句柄泄漏或半初始化 worker
                # 在下一次 start/stop 中继续被复用。
                if worker is not None:
                    try:
                        worker.stop()
                    except Exception:
                        pass
                else:
                    try:
                        source.close()
                    except Exception:
                        pass
                self.vision_worker = None
                self._vision_source = None
                self._vision_stop_reason = "attach_failed"
                self.vision.set_capture_state(False, "attach_failed")
                return {
                    "attached": False,
                    "started": False,
                    "reason": f"{type(exc).__name__}: {exc}"[:500],
                    "worker": self._vision_worker_status(),
                }
        return {
            "attached": True,
            "started": bool(started),
            "worker": worker.status() if worker is not None else self._vision_worker_status(),
        }

    def vision_start(self) -> dict[str, Any]:
        """使用新来源启动采集。

        来源是资源所有权对象：停止 worker 会关闭其 DXcam、WinRT 或 MSS 句柄。
        重启时本方法总是分配新来源，不会尝试复用已经关闭的实例。
        """
        with self._lock:
            if not self.config.vision.enabled:
                self._vision_stop_reason = "disabled_in_config"
                return {
                    "accepted": False,
                    "started": False,
                    "running": False,
                    "reason": "vision is disabled in configuration",
                    "worker": self._vision_worker_status(),
                }
            if self.vision_worker is not None:
                current = self.vision_worker.status()
                if current.get("running"):
                    return {
                        "accepted": True,
                        "started": True,
                        "running": True,
                        "changed": False,
                        "reason": "already_running",
                        "worker": current,
                    }
                # 失败或过期的 worker 可能持有已关闭或不可用的来源，重建前先拆除。
                self._stop_vision_worker_locked(reason="restarting")
            try:
                source = self._fresh_vision_source()
            except Exception as exc:
                self._vision_stop_reason = "source_create_failed"
                return {
                    "accepted": False,
                    "started": False,
                    "running": False,
                    "reason": f"{type(exc).__name__}: {exc}"[:500],
                    "worker": self._vision_worker_status(),
                }
            if source is None:
                self._vision_stop_reason = "external_source_requires_attach"
                return {
                    "accepted": False,
                    "started": False,
                    "running": False,
                    "reason": "vision source is external; attach a fresh source before starting",
                    "worker": self._vision_worker_status(),
                }
            self._vision_source = source
            worker = self._new_vision_worker(source)
            self.vision_worker = worker
            if not self._started:
                self._vision_stop_reason = "prepared"
                return {
                    "accepted": True,
                    "started": False,
                    "running": False,
                    "changed": True,
                    "reason": "backend_not_started",
                    "worker": worker.status(),
                }
            try:
                started = worker.start()
            except Exception as exc:
                failure_status = worker.status()
                self._stop_vision_worker_locked(reason="start_failed")
                self._vision_stop_reason = "start_failed"
                return {
                    "accepted": False,
                    "started": False,
                    "running": False,
                    "changed": True,
                    "reason": f"{type(exc).__name__}: {exc}"[:500],
                    "worker": failure_status,
                }
            if not started:
                failure_status = worker.status()
                # 启动失败时可能已经打开采集句柄。现在关闭并丢弃它，让调用方重试
                # 时获得新来源，避免积累过期的操作系统资源。
                self._stop_vision_worker_locked(reason="start_failed")
                self._vision_stop_reason = "start_failed"
                return {
                    "accepted": False,
                    "started": False,
                    "running": False,
                    "changed": True,
                    "reason": failure_status.get("last_error") or "vision worker failed to start",
                    "worker": failure_status,
                }
            self._vision_stop_reason = "running"
            return {
                "accepted": True,
                "started": True,
                "running": True,
                "changed": True,
                "reason": "started",
                "worker": worker.status(),
            }

    def vision_stop(self, reason: Any = "manual_stop") -> dict[str, Any]:
        """停止采集并释放操作系统资源，但不停止后端。"""
        with self._lock:
            was_running = bool(self.vision_worker and self.vision_worker.status().get("running"))
            # 没有新鲜视觉来源时绝不能继续自主导航。解除授权还会在可能阻塞于
            # 采集/VLM 线程之前释放任何活动中的控制器叠加层。
            try:
                self.autonomy.disarm("vision_stopped")
            except Exception:
                pass
            self._stop_vision_worker_locked(reason=str(reason or "manual_stop"))
            return {
                "accepted": True,
                "stopped": True,
                "running": False,
                "changed": was_running,
                "reason": str(reason or "manual_stop"),
                "worker": self._vision_worker_status(),
            }

    # ---- W1 世界身份子系统（world_model） ----------------------------------

    def world_model_status(self) -> dict[str, Any]:
        """GET /worldmodel/status 的契约字段。永不抛异常。"""
        return self.world_model.status()

    def world_model_start(self) -> dict[str, Any]:
        """POST /worldmodel/start：请求立即返回，真正初始化在后台线程做。"""
        return self.world_model.start()

    def world_model_stop(self, reason: Any = "manual_stop") -> dict[str, Any]:
        """POST /worldmodel/stop。"""
        return self.world_model.stop(reason=reason)

    def world_model_set_world(
        self, world_key: Any, world_name: Any = None
    ) -> dict[str, Any]:
        """POST /worldmodel/world：手动设置当前世界标识。

        世界身份不依赖子系统运行：即使未 start() 甚至 disabled 也允许设置，
        因为「知道自己在哪个世界」是记忆分区的根，比子系统是否跑起来更底层。
        但建图（navmesh）运行中（含 stop 超时仍有存活线程）禁止切换到不同世界键，
        要求用户先手动停止后再切换；同世界键幂等提交（如仅补 world_name）仍允许。
        """
        with self._navmesh_world_lock:
            nav = self.navmesh
            life_lock = getattr(nav, "life_lock", None) if nav is not None else None
            guard = life_lock if (life_lock is not None and hasattr(life_lock, "__enter__")) else nullcontext()
            with guard:
                if nav is not None and nav.running:
                    return self.world_model.set_world_if_same_key(
                        world_key,
                        world_name,
                        reason="navmesh_running",
                        error="建图正在运行中，请先手动停止后再切换世界身份",
                    )
                return self.world_model.set_world(world_key, world_name)

    # ---- 动作时间轴（路线历史通道） ----------------------------------------

    def action_timeline_status(self) -> dict[str, Any]:
        """动作时间轴：是否启用 / 是否已锚定 / 已写多少行。"""
        timeline = self.action_timeline
        return timeline.status() if timeline is not None else {
            "enabled": False, "active": False,
        }

    def action_timeline_begin(self) -> dict[str, Any]:
        """让**录像侧**在真正开录时重新锚定时间基准。

        只允许在还没有任何动作行落盘前调用：一旦写过行，帧号已按旧锚点换算，
        再改锚点会让前后两段 ``frame_index`` 落在不同基准上。
        未启用时返回 ``{"ok": False, "reason": "disabled"}``，绝不静默成功——
        调用方必须能区分"锚成功了"和"这个通道根本没开"。
        """
        timeline = self.action_timeline
        if timeline is None:
            return {"ok": False, "reason": "disabled"}
        if timeline.written > 0:
            return {"ok": False, "reason": "already_recording",
                    "records": timeline.written}
        ok = timeline.begin()
        return {"ok": ok, **timeline.status()}

    def submit(
        self,
        kind: str,
        params: Mapping[str, Any] | None = None,
        *,
        preconditions: Any = None,
    ) -> dict[str, Any]:
        def finish(result: dict[str, Any]) -> dict[str, Any]:
            self.cognition.record_action(kind, result)
            return result

        scheduler = self.scheduler
        if scheduler is None:
            return finish({
                "accepted": False,
                "action_id": None,
                "state": "shutdown",
                "normalized_params": {},
                "reason": "backend scheduler is not initialized",
                "safety_state": "fault",
            })
        normalized = dict(params or {})
        if kind in _PALM_ACTIONS and "palm" in normalized:
            palm = normalized["palm"]
            if palm not in _PALM_ORIENTATIONS:
                state = scheduler.snapshot()
                return finish({
                    "accepted": False,
                    "action_id": None,
                    "state": state["state"],
                    "normalized_params": normalized,
                    "reason": (
                        f"palm must be one of "
                        f"{', '.join(sorted(_PALM_ORIENTATIONS))}; got {palm!r}"
                    ),
                    "safety_state": state["safety_state"],
                })
        embedded_preconditions = normalized.pop("_world_preconditions", None)
        precondition_alias_conflict = (
            preconditions is not None and embedded_preconditions is not None
        )
        if preconditions is None:
            preconditions = embedded_preconditions
        preconditions_declared = preconditions is not None
        if kind in _WORLD_GATE_BYPASS_ACTIONS:
            precondition_check = {
                "passed": True,
                "checked": 0,
                "preconditions": [],
                "failures": [],
                "bypassed": preconditions_declared,
                "bypass_reason": "safety_control_action" if preconditions_declared else None,
            }
        elif precondition_alias_conflict:
            precondition_check = {
                "passed": False,
                "checked": 0,
                "preconditions": [],
                "failures": [{
                    "index": None,
                    "code": "invalid_world_precondition",
                    "message": (
                        "preconditions must not be combined with "
                        "params._world_preconditions"
                    ),
                }],
            }
        else:
            precondition_check = self.cognition.check_preconditions(preconditions)
        if not precondition_check["passed"]:
            state = scheduler.snapshot()
            failures = precondition_check.get("failures") or []
            first = failures[0] if failures else {}
            detail = str(first.get("message") or "world preconditions are not satisfied")
            return finish({
                "accepted": False,
                "action_id": None,
                "state": state["state"],
                "normalized_params": normalized,
                "reason": f"world precondition failed: {detail}"[:500],
                "reason_code": "world_precondition_failed",
                "replan_required": True,
                "replan_reason": "world_precondition_failed",
                "precondition_check": precondition_check,
                "safety_state": state["safety_state"],
            })
        if kind in {"play_clip", "semantic_clip"} and "_clip" not in normalized:
            clip_name = str(normalized.get("clip_name") or "").strip()
            if not clip_name:
                return finish({
                    "accepted": False,
                    "action_id": None,
                    "state": scheduler.snapshot()["state"],
                    "normalized_params": normalized,
                    "reason": "clip_name is required",
                    "safety_state": scheduler.snapshot()["safety_state"],
                })
            try:
                normalized["_clip"] = self.clip_library.load(clip_name)
            except (KeyError, OSError, ValueError) as exc:
                state = scheduler.snapshot()
                return finish({
                    "accepted": False,
                    "action_id": None,
                    "state": state["state"],
                    "normalized_params": {
                        key: value for key, value in normalized.items() if key != "_clip"
                    },
                    "reason": str(exc),
                    "safety_state": state["safety_state"],
                })
        if kind in {"play_clip", "semantic_clip"}:
            clip = normalized.get("_clip")
            try:
                speed = float(normalized.get("speed", 1.0))
                loops = int(normalized.get("loop_count", 1))
                if not 0.25 <= speed <= 3.0 or not 1 <= loops <= 10:
                    raise ValueError("clip playback parameters are out of range")
                playback_seconds = 0.0 if clip.is_pose else (clip.duration_s / speed) * loops
            except (AttributeError, TypeError, ValueError, ZeroDivisionError, OverflowError):
                state = scheduler.snapshot()
                return finish({
                    "accepted": False,
                    "action_id": None,
                    "state": state["state"],
                    "normalized_params": {
                        key: value for key, value in normalized.items() if key != "_clip"
                    },
                    "reason": "invalid clip playback parameters",
                    "safety_state": state["safety_state"],
                })
            if not math.isfinite(playback_seconds) or playback_seconds > self.config.clip_max_duration_seconds:
                state = scheduler.snapshot()
                return finish({
                    "accepted": False,
                    "action_id": None,
                    "state": state["state"],
                    "normalized_params": {
                        key: value for key, value in normalized.items() if key != "_clip"
                    },
                    "reason": (
                        f"expanded clip playback must not exceed "
                        f"{self.config.clip_max_duration_seconds:g} seconds"
                    ),
                    "safety_state": state["safety_state"],
                })
        if kind == "turn" and not normalized.get("halt") and "speed_dps" not in normalized:
            raw_delta = normalized.get("delta_deg")
            if isinstance(raw_delta, (int, float)) and math.isfinite(float(raw_delta)):
                proceed, speed_dps = self._prepare_ardy_standing_turn(float(raw_delta))
                if not proceed:
                    state = scheduler.snapshot()
                    return finish({
                        "accepted": False,
                        "action_id": None,
                        "state": state["state"],
                        "normalized_params": normalized,
                        "reason": "turn cancelled by stop_movement during start anticipation",
                        "safety_state": state["safety_state"],
                    })
                if speed_dps is not None:
                    normalized["speed_dps"] = speed_dps
        result = scheduler.submit(kind, normalized)
        if kind == "turn" and result.get("accepted"):
            if self._turn_prewarm is not None:
                # 调度器 60 Hz 线程在 ~16 ms 内消费 turn；仅留 80 ms 交接窗即可由 heading["turning"] 接管。
                self._turn_prewarm = (self._turn_prewarm[0], time.monotonic() + 0.08)
            if self.ardy is not None:
                self.ardy.notify_context_changed()
        if preconditions_declared:
            result["precondition_check"] = precondition_check
        return finish(result)

    def _body_and_driver_snapshot(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """完整状态和身体自知都要检查驱动冲突，避免轻量查询漏掉撤销授权。"""
        scheduler = self.scheduler
        body = scheduler.snapshot() if scheduler else {
            "state": "shutdown",
            "safety_state": "fault",
            "output_enabled": False,
            "current_action": None,
            "queue_length": 0,
        }
        driver_log = self.driver_log.snapshot() if self.driver_log else {"enabled": False}
        self._apply_driver_sender_conflict(body, driver_log)
        return body, driver_log

    def snapshot(self, fields: list[str] | None = None) -> dict[str, Any]:
        if fields is not None:
            requested = [str(name).strip() for name in fields if str(name).strip()]
            if requested:
                unknown = sorted(set(requested) - set(self._SNAPSHOT_FIELD_ORDER))
                if unknown:
                    raise UnknownSnapshotField("unknown snapshot field(s): " + ", ".join(unknown))
                return self._partial_snapshot(requested)
        body, driver_log = self._body_and_driver_snapshot()
        # 只公开控制面板用到的运行参数，客户端无需携带或猜测服务的配置。
        body["runtime_config"] = self._runtime_config_summary()
        # 各子系统只采集一次：同一批快照既用于顶层返回，也供 cognition 复用，
        # 不再让 cognition 内部再拉一遍 scheduler/osc/vision 等。
        osc_snapshot = self.osc.snapshot() if self.osc else {"enabled": False}
        vmc_snapshot = self.vmc_idle.snapshot() if self.vmc_idle else {"enabled": False}
        world_snapshot = self.vision.snapshot()
        worker_snapshot = self._vision_worker_status()
        idle_relay = self._idle_source.snapshot() if self._idle_source else vmc_snapshot
        cognition_sources = self._cognition_source_summary(
            body=body,
            osc=osc_snapshot,
            driver=driver_log,
            vmc=vmc_snapshot,
            world=world_snapshot,
            worker=worker_snapshot,
        )
        return {
            "body": body,
            "vrchat_osc": osc_snapshot,
            "driver_log": driver_log,
            "action_timeline": self.action_timeline_status(),
            "idle_relay": idle_relay,
            "ardy": self.ardy_status(),
            "host_vmc": self.host_vmc.snapshot() if self.host_vmc else {"managed": False, "active": False},
            "world": world_snapshot,
            "vision_worker": worker_snapshot,
            "cognition": self.cognition.snapshot(source_status=cognition_sources),
            "autonomy": self.autonomy.snapshot(),
            "navigation": self.navigator.snapshot(),
            "turn_trace": self.turn_trace_snapshot(),
            "control_latency": self.control_metrics_snapshot(),
            # 双目后端 + LAS2 预热进度：总览页要显示「预热中」，不用另开 navmesh 页去查。
            "stereo_backend": self.navmesh.stereo_backend_status(),
            "backend": {
                "started": self._started,
                "dry_run": self.dry_run,
                "last_error": self._last_error,
                "pid": __import__("os").getpid(),
            },
        }

    def _partial_snapshot(self, requested: list[str]) -> dict[str, Any]:
        """按字段构建快照：只采集请求的 section；默认无字段仍走完整 snapshot。

        注意：不请求 body/driver_log 的部分快照不会执行 _apply_driver_sender_conflict()
        的发送端冲突检测（该副作用由完整快照或包含 body/driver_log 的请求触发）；
        需要这项安全检测的调用方应请求 body 或 driver_log，或走完整快照。
        """
        wanted = set(requested)
        cache: dict[str, Any] = {}
        if "body" in wanted or "driver_log" in wanted:
            body, driver_log = self._body_and_driver_snapshot()
            cache["body"] = body
            cache["driver_log"] = driver_log
        if "body" in wanted:
            cache["body"]["runtime_config"] = self._runtime_config_summary()
        if "vrchat_osc" in wanted:
            cache["vrchat_osc"] = self.osc.snapshot() if self.osc else {"enabled": False}
        if "action_timeline" in wanted:
            cache["action_timeline"] = self.action_timeline_status()
        if "idle_relay" in wanted:
            vmc_snapshot = self.vmc_idle.snapshot() if self.vmc_idle else {"enabled": False}
            cache["idle_relay"] = self._idle_source.snapshot() if self._idle_source else vmc_snapshot
        if "ardy" in wanted:
            cache["ardy"] = self.ardy_status()
        if "host_vmc" in wanted:
            cache["host_vmc"] = self.host_vmc.snapshot() if self.host_vmc else {"managed": False, "active": False}
        if "world" in wanted:
            cache["world"] = self.vision.snapshot()
        if "vision_worker" in wanted:
            cache["vision_worker"] = self._vision_worker_status()
        if "cognition" in wanted:
            cache["cognition"] = self.cognition.snapshot()
        if "autonomy" in wanted:
            cache["autonomy"] = self.autonomy.snapshot()
        if "navigation" in wanted:
            cache["navigation"] = self.navigator.snapshot()
        if "turn_trace" in wanted:
            cache["turn_trace"] = self.turn_trace_snapshot()
        if "control_latency" in wanted:
            cache["control_latency"] = self.control_metrics_snapshot()
        if "stereo_backend" in wanted:
            cache["stereo_backend"] = self.navmesh.stereo_backend_status()
        if "backend" in wanted:
            cache["backend"] = {
                "started": self._started,
                "dry_run": self.dry_run,
                "last_error": self._last_error,
                "pid": __import__("os").getpid(),
            }
        return {key: cache[key] for key in self._SNAPSHOT_FIELD_ORDER if key in wanted and key in cache}

    def record_control_dispatch(self, operation: str, started_at: float) -> float:
        """记录控制面请求在服务端的分发延迟。"""
        elapsed_ms = max(0.0, (time.perf_counter() - float(started_at)) * 1000.0)
        name = str(operation or "unknown")
        with self._control_metrics_lock:
            by_operation = self._control_metrics["by_operation"]
            record = by_operation.setdefault(name, {"count": 0, "last_latency_ms": None, "max_latency_ms": 0.0})
            record["count"] += 1
            record["last_latency_ms"] = round(elapsed_ms, 3)
            record["max_latency_ms"] = round(max(record["max_latency_ms"], elapsed_ms), 3)
            self._control_metrics["count"] += 1
            self._control_metrics["last_operation"] = name
            self._control_metrics["last_latency_ms"] = round(elapsed_ms, 3)
            self._control_metrics["max_latency_ms"] = round(
                max(self._control_metrics["max_latency_ms"], elapsed_ms),
                3,
            )
        return round(elapsed_ms, 3)

    def control_metrics_snapshot(self) -> dict[str, Any]:
        with self._control_metrics_lock:
            result = dict(self._control_metrics)
            result["by_operation"] = {
                name: dict(record)
                for name, record in self._control_metrics["by_operation"].items()
            }
            return result

    def awareness(self) -> dict[str, Any]:
        body, _ = self._body_and_driver_snapshot()
        # 原来的完整快照会在授权到期时释放输入，即使没有其他 UDP 发送者也要检查。
        self.autonomy.snapshot()
        awareness = dict(body.get("awareness") or {})
        awareness["vrchat_osc"] = self.osc.awareness() if self.osc else {"enabled": False}
        return awareness

    def world_delta(self, after_revision: Any = 0, *, wait_ms: Any = 250, limit: Any = 16,
                    compact: bool = False) -> dict[str, Any]:
        """长轮询世界存储，不进入身体控制路径。compact 为可选轻量模式（默认关）。"""
        if compact:
            result = self.vision.delta(after_revision, wait_ms=wait_ms, limit=limit, compact=True)
        else:
            result = self.vision.delta(after_revision, wait_ms=wait_ms, limit=limit)
        self.autonomy.update_world(result.get("world"))
        # 导航结果是离散内存状态，不进入视觉 revision 账本、不落盘。宿主可据此
        # 只在完成/受阻/丢失时通知主 LLM，而不用注入每个控制 tick。
        result["navigation"] = self.navigator.snapshot()
        return result

    def perception(self) -> dict[str, Any]:
        return {
            "world": self.vision.snapshot(),
            "navigation": self.navigator.snapshot(),
            "worker": self._vision_worker_status(),
            "opencv_threads": dict(getattr(self, "_opencv_threads", None) or {}),
        }

    def vision_frame(self, *, max_age_ms: Any = 3000, overlay: Any = False) -> dict[str, Any]:
        """返回最近一帧的 base64 JPEG，仅供 agent 理解画面使用。

        这条路径与 ``world_state`` 完全分离，也不经过 ``navigator``：帧不产生
        实体、不产生事件，更不能拿去满足 ``body_reach_and_grab`` 的
        ``preconditions``。由画面得出的一切结论都是低置信视觉猜测。

        ``overlay=True`` 叠加检测框用于对照「检测器看到的」与「画面里实际有的」。
        框来自世界快照，但叠框图本身仍然只是像素——它不因为画了框就变成观测。
        """
        try:
            limit_ms = int(max_age_ms)
        except (TypeError, ValueError, OverflowError):
            limit_ms = 3000
        # 下限 250 ms 而不是 0：``latest_frame`` 把 0 当作「不限龄」，于是把
        # 「我要最新的」写成 0 会拿到最旧的一张——正好反了。
        limit_ms = min(30000, max(250, limit_ms))
        result = dict(self.vision.latest_frame(max_age_ms=limit_ms, overlay=bool(overlay)))
        if overlay and result.get("available"):
            self._remember_target_refs(result)
        data = result.pop("data", None)
        if isinstance(data, bytes):
            import base64
            result["data_base64"] = base64.b64encode(data).decode("ascii")
        return result

    def main_llm_semantic_request(self, after_request_id: Any = None) -> dict[str, Any]:
        """取一次被动语义任务；JPEG 仍只来自运行时的内存单槽。"""
        normalized_after = str(after_request_id or "").replace("\x00", "").strip()[:128] or None
        result = dict(
            self.vision.main_llm_semantic_request(after_request_id=normalized_after)
        )
        if result.get("available"):
            request_id = str(result.get("request_id") or "")[:128]
            with self._lock:
                pending = self._pending_semantic_intent
                if (
                    isinstance(pending, Mapping)
                    and pending.get("route_planning") is True
                    and str(pending.get("request_id") or "") == request_id
                ):
                    result["route_planning"] = {
                        "action": "wander",
                        "text": str(pending.get("text") or "在附近随便逛逛")[:256],
                        "constraints": dict(pending.get("constraints") or {}),
                    }
        if result.get("reason") == "request_cancelled":
            cancelled_id = str(result.get("request_id") or "")[:128]
            with self._lock:
                pending = self._pending_semantic_intent
                if (
                    isinstance(pending, Mapping)
                    and str(pending.get("request_id") or "") == cancelled_id
                ):
                    route_planning = pending.get("route_planning") is True
                    result["pending_navigation"] = {
                        "accepted": False,
                        "completed": False,
                        "action": str(pending.get("action") or "")[:32],
                        "movement_started": False,
                        "reason_code": (
                            "wander_direction_expired"
                            if route_planning else "semantic_confirmation_expired"
                        ),
                        "reason": (
                            "route planning expired before the main LLM chose a wander direction"
                            if route_planning else
                            "semantic confirmation expired before the navigation target could be resolved"
                        ),
                        "instruction": (
                            "这次闲逛没有开始；必须如实告诉用户尚未移动，不能描述已经出发。"
                            if route_planning else
                            "这次导航没有开始；必须如实告诉用户尚未移动，不能描述正在接近。"
                            "语义任务超时通常说明目标不是人：本机视觉只追踪人形，"
                            "海报、屏幕、展台这类静态物体永远确认不了。用户要去的是这类"
                            "目标时改用 vrc_autonomy_goal(kind=\"wander\") 一段段走过去——"
                            "看画面估算方位填 constraints.turn_deg（正数左转、负数右转；"
                            "目标在画面右侧填负值，例如右前方填 -20），不提交 selector。"
                        ),
                    }
                    self._pending_semantic_intent = None
        data = result.pop("data", None)
        if isinstance(data, bytes):
            import base64
            result["data_base64"] = base64.b64encode(data).decode("ascii")
        return result

    def main_llm_semantic_commit(
        self,
        request_id: Any,
        frame_revision: Any,
        entities: Any,
    ) -> dict[str, Any]:
        normalized_request_id = str(request_id or "").replace("\x00", "").strip()[:128]
        with self._lock:
            pending = self._pending_semantic_intent
            if (
                isinstance(pending, Mapping)
                and pending.get("route_planning") is True
                and str(pending.get("request_id") or "") == normalized_request_id
            ):
                return {
                    "accepted": False,
                    "reason_code": "wander_goal_commit_required",
                    "reason": "this request requires a wander goal, not a semantic classification",
                    "movement_started": False,
                    "instruction": (
                        "查看配对画面后调用 vrc_wander_step，只提交 left、forward 或 right；"
                        "请求与 revision 由插件自动绑定，不要调用 vrc_semantic_commit。"
                    ),
                }
        result = self.vision.commit_main_llm_semantics(
            request_id,
            frame_revision,
            entities,
        )
        if not result.get("accepted"):
            return result

        normalized_request_id = str(result.get("request_id") or "")[:128]
        with self._lock:
            pending = self._pending_semantic_intent
            if (
                not isinstance(pending, Mapping)
                or str(pending.get("request_id") or "") != normalized_request_id
            ):
                return result
            pending = dict(pending)
            self._pending_semantic_intent = None

        action = str(pending.get("action") or "").strip().lower()
        selector = pending.get("selector") if isinstance(pending.get("selector"), Mapping) else {}
        bindings = [
            dict(item)
            for item in (result.get("bindings") or ())
            if isinstance(item, Mapping) and self._semantic_binding_matches(item, selector)
        ]
        if len(bindings) != 1:
            result["pending_navigation"] = {
                "accepted": False,
                "action": action,
                "movement_started": False,
                "reason_code": (
                    "semantic_target_not_found" if not bindings else "target_choice_required"
                ),
                "reason": (
                    "the paired frame contains no matching semantic target"
                    if not bindings else
                    "the paired frame contains multiple matching semantic targets"
                ),
                "candidates": bindings,
            }
            return result

        target_id = str(bindings[0].get("target_id") or "")[:96]
        world = self.vision.snapshot()
        self.autonomy.update_world(world)
        if not self.autonomy.snapshot().get("armed"):
            result["pending_navigation"] = {
                "accepted": False,
                "action": action,
                "movement_started": False,
                "reason_code": "manual_arm_required",
                "reason": "VRChat autonomy was disarmed before semantic confirmation completed",
            }
            return result
        if self._visible_entity_by_id(world, target_id) is None:
            result["pending_navigation"] = {
                "accepted": False,
                "action": action,
                "movement_started": False,
                "reason_code": "target_id_not_visible",
                "reason": "the classified target is no longer visible in the latest world snapshot",
            }
            return result

        status = world.get("status") if isinstance(world.get("status"), Mapping) else {}
        revision = int(status.get("revision", 0) or 0)
        goal_kind = "approach_observe" if action == "approach" else action
        resumed = self.autonomy_goal(
            pending.get("text") or f"{action} {bindings[0].get('label') or selector.get('semantic_type') or 'target'}",
            goal_kind,
            target_id,
            None,
            pending.get("constraints"),
            revision,
        )
        result["pending_navigation"] = {
            "action": action,
            "movement_started": bool(resumed.get("accepted")),
            "resolved_by": "main_llm_semantic_commit",
            "resolved_target_id": target_id,
            **resumed,
        }
        return result

    @staticmethod
    def _semantic_binding_matches(
        binding: Mapping[str, Any], selector: Mapping[str, Any],
    ) -> bool:
        """只允许主 LLM 明确分类且满足原选择器的候选自动续接。"""
        semantic_type = str(binding.get("semantic_type") or "").strip().lower()
        if semantic_type in {"", "poster", "screen", "mirror", "unknown"}:
            return False
        expected_type = str(selector.get("semantic_type") or "").strip().lower()
        if expected_type and semantic_type != expected_type:
            return False
        expected_label = str(selector.get("label") or "").strip().casefold()
        label = str(binding.get("label") or "")
        if expected_label and expected_label not in label.casefold():
            return False
        try:
            confidence = float(binding.get("confidence", 0.0) or 0.0)
            minimum = float(selector.get("min_confidence", 0.0) or 0.0)
        except (TypeError, ValueError, OverflowError):
            return False
        return math.isfinite(confidence) and confidence >= minimum

    def _navigator_send_axes(self, side: str, x: float, y: float, duration_ms: int) -> bool:
        """只发送主 AnyaDance 命令，绝不回退到 OSC。"""
        scheduler = self.scheduler
        if scheduler is None or self.config.input.primary != "anyadance":
            return False
        result = scheduler.submit(
            "input_axes",
            {"side": side, "x": x, "y": y, "duration_ms": duration_ms},
        )
        accepted = bool(result.get("accepted"))
        timeline = self.action_timeline
        if timeline is not None:
            # 记录"想发什么"(forward=y 前进 / strafe=x 横移) 与"本机是否真的发出"。
            # driver_ack 不由这里写：本机发送成功推不出驱动回执（见 ActionTimeline）。
            timeline.record_command(forward=y, strafe=x, sent=accepted)
        return accepted

    def _record_turn_submission(
        self, source: str, delta_deg: float, accepted: bool
    ) -> None:
        """记账一条 turn 提交：来源、请求增量、是否被调度器接受。"""
        with self._turn_trace_lock:
            self._turn_source_counts[source] = self._turn_source_counts.get(source, 0) + 1
            self._turn_trace.append(
                {
                    "t": round(time.monotonic(), 3),
                    "source": source,
                    "client": self._http_client_addr,
                    "delta_deg": round(float(delta_deg), 2),
                    "accepted": accepted,
                }
            )

    def turn_trace_snapshot(self) -> dict[str, Any]:
        with self._turn_trace_lock:
            return {
                "counts": dict(self._turn_source_counts),
                "recent": list(self._turn_trace),
            }

    def _navigator_send_turn(self, delta_deg: float) -> bool:
        """转向直接进调度器，不经 set_turn。

        set_turn 是摇杆语义（horizontal + duration_ms），duration 有 100ms 下限，
        换算过去等于最小 18°——而导航器的死区只有 8°，小幅修正会被整条拒掉。
        这里要的就是「转这么多度」，中间那层换算只会丢精度。
        """
        scheduler = self.scheduler
        if scheduler is None:
            return False
        # scheduler 的 delta_deg 是相对上一个 target 累加，上一段尚未结束时重发会
        # 超调。correction_deg 则由 scheduler 基于未归一化的当前实际 yaw 计算目标，
        # 既能连续重定向，也不会在 0/360° 边界误转一整圈。
        ardy = getattr(self, "ardy", None)
        ardy_active = bool(ardy is not None and callable(getattr(ardy, "is_active", None)) and ardy.is_active())
        has_move = bool(
            callable(getattr(self, "_has_active_locomotion_intent", None))
            and self._has_active_locomotion_intent()
        )
        turn_payload: dict[str, Any] = {"correction_deg": float(delta_deg)}
        wake_ardy_turn = False
        if ardy_active and not has_move and abs(float(delta_deg)) >= 1.5:
            # NavMesh 以 10 Hz 发小步 correction_deg；若不限速，scheduler 默认 360°/s 会在 25 ms 内
            # 抽搐转完、随后僵停 75 ms；这里按 10 Hz 步频留 5% 裕量平滑填满 100 ms 周期，
            # 并把 1:1 对应的真实角速度喂给 ARDY（与 scheduler 无 18° 压速的 correction_deg 转速严格一致）。
            inst_dps = abs(float(delta_deg)) * 10.0
            smooth_dps = round(max(30.0, min(72.0, inst_dps * 1.05)), 1)
            turn_payload["speed_dps"] = smooth_dps
            now_t = time.monotonic()
            prev_rate = float(getattr(self, "_nav_turn_rate_rps", 0.0) or 0.0)
            prev_at = float(getattr(self, "_nav_turn_last_mono", 0.0) or 0.0)
            new_rate = math.copysign(
                min(1.15, max(0.60, math.radians(inst_dps))),
                float(delta_deg),
            )
            wake_ardy_turn = (now_t - prev_at) > 0.25 or (prev_rate * new_rate) <= 0.0
            self._nav_turn_rate_rps = new_rate
            self._nav_turn_last_mono = now_t
            # 原地大角度转向起步同步闸门（与行走 awaiting_walk_start 对称）：
            # 若 ARDY 仍在播放静止 idle、尚未切入 turning，先立刻唤醒 ARDY 并暂缓向 scheduler 发送旋转，
            # 最多等待 0.85 s 宽限，避免在静止待机段里像雕塑一样在转盘上硬转完前 60-90°。
            if abs(float(delta_deg)) >= 3.0:
                sample_fn = getattr(ardy, "sample_root_velocity", None)
                if callable(sample_fn):
                    try:
                        atomic = getattr(ardy, "sample_motion", None)
                        turn_sample = atomic(lead_s=0., yaw_window_s=.105) if callable(atomic) else None
                        if turn_sample is not None:
                            ardy_regime, ardy_ok = turn_sample.regime, turn_sample.chunk_valid
                        else:
                            _, _, ardy_regime, ardy_ok = sample_fn(lead_s=0.0)
                    except Exception:
                        ardy_regime, ardy_ok = "turning", False
                    if ardy_ok and ardy_regime == "turning":
                        self._nav_turn_wait_since = 0.0
                        # 1:1 ARDY 偏航速度闭环反驱（与行走 vel_drive 对称）：
                        # 用 ARDY 本拍 [t, t+105ms] 真实根偏航增量精确驱动 BodyScheduler，
                        # 使支撑脚在世界系零滑动、双脚落稳换重心或拍手后自然放手起转期零地板空转；
                        # 停顿超 1.45 s 自动温和兜底防死锁。
                        yaw_delta_fn = getattr(ardy, "sample_root_yaw_delta", None)
                        if callable(yaw_delta_fn):
                            try:
                                if turn_sample is not None:
                                    dy_rad, dy_regime, dy_ok = turn_sample.yaw_delta_rad, ardy_regime, ardy_ok
                                else:
                                    dy_rad, dy_regime, dy_ok = yaw_delta_fn(window_s=0.105, lead_s=0.0)
                            except Exception:
                                dy_rad, dy_regime, dy_ok = 0.0, "idle", False
                            if dy_ok and dy_regime == "turning":
                                req_sign = 1.0 if float(delta_deg) > 0.0 else -1.0
                                same_dir_deg = math.degrees(dy_rad) * req_sign
                                if same_dir_deg >= 0.6:
                                    self._nav_turn_zero_omega_since = 0.0
                                    step_mag = min(11.5, same_dir_deg)
                                    turn_payload["correction_deg"] = req_sign * step_mag
                                    turn_payload["speed_dps"] = round(max(12.0, min(120.0, step_mag / 0.10)), 1)
                                else:
                                    zero_since = float(getattr(self, "_nav_turn_zero_omega_since", 0.0) or 0.0)
                                    if zero_since <= 0.0:
                                        zero_since = now_t
                                        self._nav_turn_zero_omega_since = zero_since
                                    if (now_t - zero_since) < 1.45:
                                        return True
                                    turn_payload["speed_dps"] = min(55.0, smooth_dps)
                    elif ardy_ok:
                        self._nav_turn_zero_omega_since = 0.0
                        wait_since = float(getattr(self, "_nav_turn_wait_since", 0.0) or 0.0)
                        if wake_ardy_turn or wait_since <= 0.0:
                            wait_since = now_t
                            self._nav_turn_wait_since = wait_since
                        if wake_ardy_turn:
                            notify_fn = getattr(ardy, "notify_context_changed", None)
                            if callable(notify_fn):
                                notify_fn()
                        if (now_t - wait_since) < 0.85:
                            return True
        elif ardy_active and has_move:
            chase_fn = getattr(ardy, "is_path_chase_active", None)
            if callable(chase_fn):
                try:
                    if bool(chase_fn()):
                        # 路径追目标模式：ARDY 正沿 NavMesh 真实弯道走，并通过帧同步 yaw_handoff_rad
                        # 1:1 驱动 BodyScheduler._yaw_rad，绝不再叠加开环 turn_rate 造成双倍转向拧脚。
                        return True
                except Exception:
                    pass
            if abs(float(delta_deg)) >= 1.5:
                # 行进中弯道转向：仅对 >=15°/s 的明显弯道喂轻柔角速度（上限 0.35 rad/s），
                # 既保留轻柔过弯感，又避免 49°/s 急弯路点与 Playspace 旋转叠加导致大外八拧脚并破坏直走步态保护。
                inst_dps = abs(float(delta_deg)) * 10.0
                self._nav_curve_yaw_rps = math.copysign(min(0.35, math.radians(inst_dps) * 0.55), float(delta_deg))
                self._nav_curve_last_mono = time.monotonic()
            if self._ardy_awaiting_walk_start():
                # 起步等待 ARDY 生成首段 walking 期间角色仍静止在原地，保留弯道角速度提示但暂缓向调度器发转盘旋转。
                return True
        result = scheduler.submit("turn", turn_payload)
        accepted = bool(result.get("accepted"))
        if accepted and wake_ardy_turn and ardy is not None:
            notify_fn = getattr(ardy, "notify_context_changed", None)
            if callable(notify_fn):
                notify_fn()
        recorder = getattr(self, "_record_turn_submission", None)
        if recorder is not None:
            recorder("navigator", delta_deg, accepted)
        timeline = self.action_timeline
        if timeline is not None:
            # turn_intent 记录的是**输入意图**（要求转多少度），不是实际转过的角度。
            timeline.record_turn(yaw_delta=delta_deg, sent=accepted)
        return accepted

    def _navigator_release_inputs(self, side: str = "all") -> None:
        scheduler = self.scheduler
        if scheduler is not None:
            scheduler.submit("input_release", {"side": side})

    def _navigator_motion_feedback(self) -> dict[str, Any]:
        """VRChat 内置 Velocity 参数，供导航器判断是否顶着墙推摇杆。

        OSC 桥没起来时返回 available=false：导航器会退回到没有卡墙判据的旧行为，
        而不是把「读不到」当成「速度为零」然后立刻停车。
        """
        osc = self.osc
        if osc is None:
            return {"available": False, "reason": "osc_unavailable"}
        feedback = osc.motion_feedback()
        timeline = self.action_timeline
        if timeline is not None and isinstance(feedback, dict):
            # 只有"确实取到了样本"才记速度；读不到时保持上一份，绝不把不可观测
            # 当成零速度写进路线历史。
            if feedback.get("available"):
                timeline.note_velocity(
                    feedback.get("velocity_x") or 0.0,
                    0.0,
                    feedback.get("velocity_z") or 0.0,
                )
        return feedback

    def _navigator_turn_state(self) -> dict[str, Any]:
        """给导航器返回虚拟 HMD 转向是否仍在执行或收尾。"""
        heading = self._scheduler_heading(self.scheduler)
        if not isinstance(heading, Mapping):
            return {"available": False, "turning": False}
        return {"available": True, **dict(heading)}

    def send_avatar_parameter(self, name: str, value: Any) -> tuple[bool, str | None]:
        if self.osc is None:
            return False, "VRChat OSC bridge is not initialized"
        return self.osc.send_parameter(name, value)

    def pulse_input(self, action: str, side: str, hold_ms: Any) -> tuple[bool, str | None]:
        try:
            normalized_hold = _osc_hold_ms(hold_ms, self.config.vrchat_osc.input_pulse_ms)
        except ValueError as exc:
            return False, str(exc)
        normalized_action = str(action or "").strip().lower()
        normalized_side = str(side or "").strip().lower()
        if normalized_action not in {"grab", "use", "drop"} or normalized_side not in {"left", "right"}:
            return False, "action/side must identify grab, use, or drop for left or right"

        if self.config.input.primary == "anyadance" and self.scheduler is not None:
            if normalized_action == "drop":
                result = self.scheduler.submit(
                    "input_button",
                    {"side": normalized_side, "button": "grip", "pressed": False},
                )
            else:
                result = self.scheduler.submit(
                    "input_button",
                    {
                        "side": normalized_side,
                        "button": "grip" if normalized_action == "grab" else "trigger",
                        "pressed": True,
                        "value": 1.0,
                        "hold_ms": normalized_hold,
                    },
                )
            if result.get("accepted") or not self.config.input.osc_fallback:
                return bool(result.get("accepted")), result.get("reason")

        if self.osc is None:
            return False, "AnyaDance controller input and VRChat OSC bridge are unavailable"
        return self.osc.pulse_input(normalized_action, normalized_side, normalized_hold)

    def pulse_jump(self, hold_ms: Any) -> tuple[bool, str | None]:
        """跳跃走 VRChat OSC ``/input/Jump``，不经 ``input.primary`` 路由。

        之前这里接的是虚拟 Index 的 A 键，但 VRChat 的跳跃绑定是否落在 A 上完全取决于
        用户的按键配置，实机无法确认——和 ``set_turn`` 里 ``/input/LookHorizontal``
        那个坑同类。``/input/Jump`` 是语义地址，跟按键绑定无关，是唯一可靠的跳跃手段。

        按下与释放之间必须有真实间隔：VRChat 只在按下沿触发起跳，同一拍内按下又释放
        会被丢掉。这里用 ``send_button`` 的整数 1/0 通道，急停时 ``_BUTTON_ADDRESSES``
        的统一释放兜底，按钮不会卡住。
        """
        if self.osc is None:
            return False, "VRChat OSC bridge is not initialized"
        try:
            normalized_hold = _osc_hold_ms(hold_ms, self.config.vrchat_osc.input_pulse_ms)
        except ValueError as exc:
            return False, str(exc)
        pressed, reason = self.osc.send_button("jump", True)
        if not pressed:
            return False, reason or "VRChat OSC jump press failed"
        scheduled = self.osc.schedule_button_release("jump", delay_s=normalized_hold / 1000.0)
        if not scheduled:
            # 排不上释放就地同步松开：宁可跳得短，也不能留着按住的跳跃键。
            self.osc.send_button("jump", False)
            return False, "VRChat OSC jump release could not be scheduled"
        return True, None

    def _should_anticipate_locomotion_start(
        self,
        vertical: float,
        horizontal: float,
        duration_ms: int,
    ) -> bool:
        """判断是否需要执行「静止起步 150 ms ARDY 步态预热」（档位 B）。

        触发条件全部严格受限于“从完全静止起走的第一下”：
          1. 预热开关开启（_locomotion_start_anticipation_ms > 0）；
          2. ARDY 在线且当前正处于平静待机（is_standing_idle() == True，已在走/转/表演中或离线直接 0 ms 透传）；
          3. 本次指令是有效位移（合轴幅值 >= 0.15 且持续 >= 300 ms，避免吞掉极短微调）；
          4. 当前没有任何活跃移动轴且实测水平速度 < 0.20 m/s（确保持续行走与 10 Hz NavMesh 续帧 0 ms 延迟）。
        """
        if self._locomotion_start_anticipation_ms <= 0:
            return False
        if self.ardy is None or not self.ardy.is_standing_idle():
            return False
        if math.hypot(vertical, horizontal) < 0.15 or duration_ms < 300:
            return False
        osc = self.osc
        if osc is not None:
            try:
                snap = osc.snapshot(include_parameters=False)
            except Exception:
                snap = None
            active_axes = snap.get("active_axes") if isinstance(snap, Mapping) else None
            if isinstance(active_axes, Mapping):
                for axis in ("move_vertical", "move_horizontal"):
                    rec = active_axes.get(axis)
                    if (
                        isinstance(rec, Mapping)
                        and float(rec.get("remaining_ms") or 0.0) > 0.0
                        and abs(float(rec.get("value") or 0.0)) >= 0.08
                    ):
                        return False
            try:
                fb = osc.motion_feedback(max_age_ms=350)
            except TypeError:
                fb = osc.motion_feedback()
            except Exception:
                fb = None
            if (
                isinstance(fb, Mapping)
                and fb.get("available")
                and float(fb.get("horizontal_speed_mps") or 0.0) >= 0.20
            ):
                return False
        return True

    def _anticipate_locomotion_start(self, vertical: float, horizontal: float, *, navigation: bool = False) -> bool:
        """在发送首个移动 OSC 包前提前唤醒 ARDY 生成真实第一步，最多等待 _locomotion_start_anticipation_ms。

        返回 True 表示正常完成预热可继续下发移动轴；返回 False 表示等待期间收到急停或导航取消，
        必须放弃下发以防“停后漏走”。若 ARDY 提前切出待机状态也会立即提前结束等待。
        """
        stop_gen = self._locomotion_stop_gen
        wait_cancel = getattr(self.navmesh, "wait_for_cancel", None) if navigation else None
        self._locomotion_stop_event.clear()
        self._last_locomotion_stop_mono = 0.0
        now = time.monotonic()
        # 写入短命前瞻意图（0.60 s 兜底过期），让 _ardy_motion_context() 在 t=0 ms 立刻上报真实目标移速。
        self._locomotion_prewarm = (
            vrc_axis_to_speed_mps(vertical, self._vrc_fwd_max_mps),
            vrc_axis_to_speed_mps(horizontal, self._vrc_right_max_mps),
            now + 0.60,
        )
        if self.ardy is not None:
            self.ardy.notify_context_changed()
        deadline = now + (self._locomotion_start_anticipation_ms / 1000.0)
        while True:
            if self._locomotion_stop_gen != stop_gen or (wait_cancel and wait_cancel(0)):
                self._locomotion_prewarm = None
                return False
            if self.ardy is not None and not self.ardy.is_standing_idle():
                # ARDY 已经提前完成切换并迈步，无需继续等满预热上限。
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return True
            timeout = min(0.025, remaining)
            if wait_cancel is None:
                self._locomotion_stop_event.wait(timeout)
            elif wait_cancel(timeout, self._locomotion_stop_event):
                self._locomotion_prewarm = None
                return False

    def _ardy_vel_drive_active(self) -> bool:
        """Return True iff ARDY 瞬时根速度闭环驱动 VRChat 线性摇杆的条件满足。"""
        if not self._ardy_vel_drive_enabled:
            return False
        bridge = self.ardy
        return (
            bridge is not None
            and bridge.is_active()
            and callable(getattr(bridge, "sample_root_velocity", None))
        )

    def _has_active_locomotion_intent(self, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        with self._vel_drive_lock:
            intent = self._locomotion_intent
            return intent is not None and (intent.awaiting_walk_start or t < intent.expires_at)

    def _clear_ardy_vel_drive_state(self, *, stop_osc: bool = False) -> None:
        """清空 ARDY 根速度闭环驱动意图与减速尾迹；急停路径在锁内串行化防止旧包覆盖归零。"""
        with self._vel_drive_lock:
            self._locomotion_stop_gen += 1
            if self._expression_generation is not None and self.ardy is not None:
                self.ardy.cancel_expression_travel(self._expression_generation)
            self._expression_generation = None
            self._locomotion_intent = None
            self._locomotion_decel_tail = None
            self._unified_nav_snapshot = None
            self._unified_in_hard_stop = False
            self._unified_last_regime_key = None
            self._stop_cal_pending = None
            ctrl = getattr(self, "_locomotion_controller", None)
            if ctrl is not None:
                ctrl.reset_goal_state()
            self._vel_drive_last_axes = (0.0, 0.0)
            self._vel_drive_last_ardy_vel = (0.0, 0.0)
            self._vel_drive_nonzero_since = 0.0
            if stop_osc and self.osc is not None:
                stop_axes = getattr(self.osc, "stop_axes", None)
                if callable(stop_axes):
                    stop_axes(("move_vertical", "move_horizontal"))
                else:
                    self.osc.stop_all_axes()
        self._vel_drive_wakeup.set()

    def _start_ardy_vel_drive_thread(self) -> None:
        with self._vel_drive_lock:
            if self._vel_drive_thread is not None and self._vel_drive_thread.is_alive():
                return
            self._vel_drive_stop.clear()
            self._vel_drive_wakeup.clear()
            self._vel_drive_thread = threading.Thread(
                target=self._run_ardy_vel_drive_loop,
                name="neko-ardy-vel-drive",
                daemon=True,
            )
            self._vel_drive_thread.start()

    def _stop_ardy_vel_drive_thread(self) -> None:
        self._clear_ardy_vel_drive_state(stop_osc=False)
        self._vel_drive_stop.set()
        self._vel_drive_wakeup.set()
        thread = self._vel_drive_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._vel_drive_thread = None

    def _run_ardy_vel_drive_loop(self) -> None:
        while not self._vel_drive_stop.is_set():
            try:
                active = self._step_ardy_vel_drive()
            except Exception:
                active = False
            if self._vel_drive_stop.is_set():
                break
            timeout = _ARDY_VEL_DRIVE_PERIOD_S if active else 0.08
            self._vel_drive_wakeup.wait(timeout=timeout)
            self._vel_drive_wakeup.clear()

    def _expression_velocity(self, generation: int) -> tuple[float, float, str | None]:
        """取表演溢出的根速度，地图检查在轴锁外完成，写轴前再核对代次。"""
        try:
            sample = self.ardy.sample_expression_velocity(generation)
            if sample is None:
                return 0.0, 0.0, "finished"
            fwd, right = sample
            speed = math.hypot(fwd, right)
            if not math.isfinite(speed):
                return 0.0, 0.0, "invalid_velocity"
            if speed < 0.10:
                return 0.0, 0.0, None
            scale = min(1.0, 1.6 / speed)
            fwd, right = fwd * scale, right * scale
            block = self.navmesh.expression_motion_block(fwd, right)
            if block:
                return 0.0, 0.0, block
            return fwd, right, None
        except Exception:
            return 0.0, 0.0, "expression_check_failed"

    def _sample_motion_feedback_perf(self, now_perf: float | None = None) -> MotionFeedbackSample:
        """读取 VRChat OSC 实测速度/触地反馈，并将时间戳在边界换算到 perf_counter 域。"""
        now_p = time.perf_counter() if now_perf is None else float(now_perf)
        osc = getattr(self, "osc", None)
        if osc is None:
            return MotionFeedbackSample(available=False, reason="osc_unavailable")
        try:
            fb = osc.motion_feedback(max_age_ms=350)
        except TypeError:
            try:
                fb = osc.motion_feedback()
            except Exception:
                return MotionFeedbackSample(available=False, reason="feedback_read_error")
        except Exception:
            return MotionFeedbackSample(available=False, reason="feedback_read_error")
        if not isinstance(fb, Mapping):
            return MotionFeedbackSample(available=False, reason="feedback_invalid")

        avail = bool(fb.get("available"))
        h_spd = fb.get("horizontal_speed_mps")
        v_spd = fb.get("vertical_speed_mps")
        vx = fb.get("velocity_x")
        vz = fb.get("velocity_z")
        grounded = fb.get("grounded") if isinstance(fb.get("grounded"), bool) else None
        h_spd_f = float(h_spd) if isinstance(h_spd, (int, float)) and math.isfinite(float(h_spd)) else None
        if avail and h_spd_f is not None and h_spd_f < 0.08:
            val_age_ms = fb.get("value_age_ms")
            age_s = (
                max(0.0, float(val_age_ms) / 1000.0)
                if isinstance(val_age_ms, (int, float)) and math.isfinite(float(val_age_ms))
                else 0.0
            )
            self._last_explicit_zero_vel_perf = now_p - age_s
        elif not avail and fb.get("reason") == "velocity_feedback_quiet":
            # 若变化驱动的 OSC 已静默，检查 motion_history 最后一条样本是否为显式零速，
            # 并将 monotonic 时间戳在边界换算为 perf_counter（不跨时钟直接相减）。
            hist_fn = getattr(osc, "motion_history", None)
            if callable(hist_fn):
                try:
                    hist = hist_fn(limit=8)
                except Exception:
                    hist = ()
                if hist:
                    last_item = hist[-1]
                    if isinstance(last_item, Mapping):
                        lvx = float(last_item.get("velocity_x") or 0.0)
                        lvz = float(last_item.get("velocity_z") or 0.0)
                        if math.hypot(lvx, lvz) < 0.08:
                            ts_osc = last_item.get("timestamp")
                            if isinstance(ts_osc, (int, float)) and math.isfinite(float(ts_osc)):
                                # VrchatOscBridge._clock 默认 time.perf_counter（测试中可注入假钟），
                                # 用同一时钟源求年龄后再换算到 perf_counter，杜绝跨时钟域相减。
                                osc_clock = getattr(osc, "_clock", None)
                                osc_now = float(osc_clock()) if callable(osc_clock) else time.perf_counter()
                                osc_age = max(0.0, osc_now - float(ts_osc))
                                est_zero_p = now_p - osc_age
                                if (
                                    self._last_explicit_zero_vel_perf is None
                                    or est_zero_p > self._last_explicit_zero_vel_perf
                                ):
                                    self._last_explicit_zero_vel_perf = est_zero_p

        return MotionFeedbackSample(
            available=avail,
            reason=str(fb.get("reason")) if fb.get("reason") is not None else None,
            horizontal_feedback_confirmed=bool(fb.get("horizontal_feedback_confirmed", False)),
            horizontal_speed_mps=h_spd_f,
            vertical_speed_mps=float(v_spd) if isinstance(v_spd, (int, float)) and math.isfinite(float(v_spd)) else None,
            velocity_x=float(vx) if isinstance(vx, (int, float)) and math.isfinite(float(vx)) else None,
            velocity_z=float(vz) if isinstance(vz, (int, float)) and math.isfinite(float(vz)) else None,
            grounded=grounded,
            last_explicit_zero_vel_at_s=self._last_explicit_zero_vel_perf,
        )

    def _navmesh_motion_feedback_and_axes_zero(self) -> tuple[MotionFeedbackSample, bool]:
        """供 OnlineNavigator 两阶段到达确认读取实测速度反馈与当前摇杆是否归零。"""
        fb = self._sample_motion_feedback_perf()
        with self._vel_drive_lock:
            ax_v, ax_h = self._vel_drive_last_axes
            axes_zero = (
                abs(ax_v) <= 1e-4
                and abs(ax_h) <= 1e-4
                and self._locomotion_intent is None
                and self._locomotion_decel_tail is None
            )
        return fb, axes_zero

    def _sample_ardy_motion_proposal(
        self,
        *,
        lead_s: float = _ARDY_VEL_DRIVE_LEAD_S,
        turn_horizon_s: float = 0.60,
    ) -> ArdyMotionSample:
        bridge = getattr(self, "ardy", None)
        if bridge is None:
            return ArdyMotionSample(active=False)
        # 只有没有安装或明确关闭 ARDY 才允许直接使用导航速度。推理延迟、播放过期和
        # 采样失败时仍由 ARDY 持有动作来源，不能在没有配套步态时突然推到巡航速度。
        try:
            sample = getattr(bridge, "sample_motion", None)
            if callable(sample):
                return sample(lead_s=lead_s, turn_horizon_s=turn_horizon_s)
            # 兼容仅实现旧版分项采样接口的外部动作源。
            if not bridge.is_active():
                enabled = getattr(bridge, "is_enabled", None)
                if callable(enabled) and not enabled():
                    return ArdyMotionSample(active=False)
                return ArdyMotionSample(active=True, regime="unavailable", chunk_valid=False)
            vf, vr, regime, ok = bridge.sample_root_velocity(lead_s=lead_s)
            if not ok or not (math.isfinite(vf) and math.isfinite(vr)):
                return ArdyMotionSample(active=True, regime=str(regime or "stale"), chunk_valid=False)
        except Exception:
            return ArdyMotionSample(active=True, regime="sample_error", chunk_valid=False)
        yaw_delta = 0.0
        yaw_fn = getattr(bridge, "sample_root_yaw_delta", None)
        if callable(yaw_fn):
            try:
                yd, _yr, yok = yaw_fn(window_s=0.10, lead_s=0.0)
                if yok:
                    yaw_delta = float(yd)
            except Exception:
                yaw_delta = 0.0
        upcoming_yaw = 0.0
        has_gen_turn = False
        up_fn = getattr(bridge, "sample_upcoming_turn_yaw", None)
        if callable(up_fn):
            try:
                upcoming_yaw, has_gen_turn = up_fn(horizon_s=max(0.05, float(turn_horizon_s)))
            except Exception:
                upcoming_yaw, has_gen_turn = 0.0, False
        path_chase = False
        pc_fn = getattr(bridge, "is_path_chase_active", None)
        if callable(pc_fn):
            try:
                path_chase = bool(pc_fn())
            except Exception:
                path_chase = False
        goal_app = False
        ga_fn = getattr(bridge, "is_goal_approach_active", None)
        if callable(ga_fn):
            try:
                goal_app = bool(ga_fn())
            except Exception:
                goal_app = False
        braking_or_walk = False
        bw_fn = getattr(bridge, "is_braking_or_walking", None)
        if callable(bw_fn):
            try:
                braking_or_walk = bool(bw_fn())
            except Exception:
                braking_or_walk = False
        chunk_goal_id = 0
        chunk_path_id = 0
        chunk_valid = True
        meta_fn = getattr(bridge, "active_chunk_meta", None)
        if callable(meta_fn):
            try:
                meta = meta_fn()
                if isinstance(meta, Mapping):
                    chunk_goal_id = int(meta.get("goal_id") or 0)
                    chunk_path_id = int(meta.get("path_id") or 0)
                    chunk_valid = bool(meta.get("valid", True))
            except Exception:
                chunk_valid = False
        try:
            idle_fn = getattr(bridge, "is_standing_idle", None)
            awaiting_start = bool(callable(idle_fn) and idle_fn())
        except Exception:
            return ArdyMotionSample(active=True, regime="sample_error", chunk_valid=False)
        return ArdyMotionSample(
            active=True,
            regime=str(regime or "idle"),
            v_fwd_mps=float(vf),
            v_right_mps=float(vr),
            yaw_delta_rad=yaw_delta,
            upcoming_yaw_rad=float(upcoming_yaw),
            has_generated_turn_chunk=bool(has_gen_turn),
            path_chase_active=path_chase,
            goal_approach_active=goal_app,
            is_braking_or_walking=braking_or_walk,
            chunk_goal_id=chunk_goal_id,
            chunk_path_id=chunk_path_id,
            chunk_valid=chunk_valid,
            awaiting_walk_start=awaiting_start,
        )

    def _scheduler_heading(self, scheduler: Any) -> Mapping[str, Any] | None:
        """读取已发布朝向视图；优先轻量 heading_snapshot，旧测试桩回退 snapshot。"""
        if scheduler is None:
            return None
        try:
            fast = getattr(scheduler, "heading_snapshot", None)
            if callable(fast):
                heading = fast()
            else:
                snap = scheduler.snapshot()
                heading = snap.get("heading") if isinstance(snap, Mapping) else None
        except Exception:
            return None
        return heading if isinstance(heading, Mapping) else None

    def _sample_scheduler_heading(self) -> SchedulerHeadingSample:
        heading = self._scheduler_heading(getattr(self, "scheduler", None))
        if not isinstance(heading, Mapping):
            return SchedulerHeadingSample(available=False)
        return SchedulerHeadingSample(
            available=True,
            yaw_deg=float(heading.get("yaw_deg") or 0.0),
            target_yaw_deg=float(heading.get("target_yaw_deg") or 0.0),
            turning=bool(heading.get("turning", False)),
            turn_speed_dps=float(heading.get("turn_speed_dps") or 0.0),
        )

    def _release_unified_navigation_locked(self) -> bool:
        """在速度锁内交还控制权。撤销旧轴和在途转向，收势只交给身体，不再创建推杆尾段。"""
        if getattr(self, "_unified_nav_snapshot", None) is None:
            return False
        self._clear_ardy_vel_drive_state(stop_osc=True)
        self._last_locomotion_stop_mono = time.monotonic()
        if self.scheduler is not None:
            self.scheduler.submit("turn", {"halt": True})
        self._notify_ardy_walk_stopped(clear_style=True, axes_zeroed=True)
        return True

    def _ardy_world_scale(self) -> float:
        """读取当前导航会话动态标定的 world_scale（VRChat 世界米 / SteamVR 追踪米）。"""
        nav = getattr(self, "navmesh", None)
        nav_cfg = getattr(nav, "cfg", None) if nav is not None else None
        ws = getattr(nav_cfg, "world_scale", None)
        if ws is None:
            ws = getattr(getattr(self.config, "navmesh", None), "world_scale", None)
        try:
            val = float(ws) if ws is not None else 1.0
        except (TypeError, ValueError):
            return 1.0
        return val if (math.isfinite(val) and val > 0.0) else 1.0

    def _on_navmesh_control_snapshot(self, nav_snap: NavLocomotionSnapshot | None) -> bool:
        """OnlineNavigator 10 Hz 单回调入口：影子模式只记录，统一模式原子接管普通 goto / goto_relative 与 explore。"""
        ctrl = getattr(self, "_locomotion_controller", None)
        if ctrl is None:
            return False
        with self._vel_drive_lock:
            if nav_snap is None or not nav_snap.is_unified_nav():
                self._release_unified_navigation_locked()
                return False
            ctrl.set_vrc_max_speeds(self._vrc_fwd_max_mps, self._vrc_right_max_mps)
            mode = ctrl.mode
            rem_horizon = ctrl.turn_monitor.remaining_stall_budget_s(nav_snap.snapshot_at_s)
        if mode == "legacy":
            with self._vel_drive_lock:
                self._unified_nav_snapshot = None
                self._unified_last_regime_key = None
            return False

        if mode == "shadow":
            ardy_sample = self._sample_ardy_motion_proposal(turn_horizon_s=rem_horizon)
            fb = self._sample_motion_feedback_perf(nav_snap.snapshot_at_s)
            sched = self._sample_scheduler_heading()
            with self._vel_drive_lock:
                if ctrl.mode != "shadow":
                    return False
                decision = ctrl.step(nav_snap, ardy_sample, fb, sched, now_s=nav_snap.snapshot_at_s)
                leg_axes = self._vel_drive_last_axes
                ctrl.record_shadow_comparison(
                    decision,
                    ardy=ardy_sample,
                    nav=nav_snap,
                    legacy_axes=leg_axes,
                    legacy_turn_deg=math.degrees(nav_snap.avoid_turn_rate_rps) * 0.10,
                )
            return False

        # mode == "unified": 接管普通 goto / goto_relative；交接时先清空旧分支状态，严禁两处同写一轴。
        warm_retarget = False
        with self._vel_drive_lock:
            if ctrl.mode != "unified":
                return False
            prev_snap = self._unified_nav_snapshot
            handover = prev_snap is None or prev_snap.goal_id != nav_snap.goal_id
            if handover:
                rem_new = nav_snap.effective_remaining_m()
                can_warm_nav = bool(
                    prev_snap is not None
                    and prev_snap.is_unified_nav()
                    and prev_snap.goal_id > 0
                    and prev_snap.goal_id != nav_snap.goal_id
                    and nav_snap.state == "following"
                    and nav_snap.can_translate()
                    and not nav_snap.near_obstacle
                    and not nav_snap.steep_drop
                    and not nav_snap.in_goal_tol
                    and nav_snap.path_waypoints_usable
                    and rem_new is not None
                    and rem_new > 0.85
                    and nav_snap.lookahead_err_rad is not None
                    and abs(float(nav_snap.lookahead_err_rad)) <= math.radians(75.0)
                    and float(nav_snap.clearance_m[0]) >= 0.95
                )
                if can_warm_nav and self.ardy is not None:
                    try:
                        meta = self.ardy.active_chunk_meta()
                        chase_on = bool(meta["path_chase"] if "path_chase" in meta else self.ardy.is_path_chase_active())
                        warm_retarget = bool(
                            chase_on
                            and meta.get("valid")
                            and meta.get("regime") == "walking"
                            and int(meta.get("goal_id") or 0) == int(prev_snap.goal_id)
                        )
                    except Exception:
                        warm_retarget = False
                if warm_retarget:
                    assert prev_snap is not None
                    ctrl.begin_warm_goal_handover(
                        from_goal_id=int(prev_snap.goal_id),
                        to_goal_id=int(nav_snap.goal_id),
                        now_s=float(nav_snap.snapshot_at_s),
                        max_s=1.05,
                    )
                else:
                    self._release_unified_navigation_locked()
                self._locomotion_intent = None
                self._locomotion_decel_tail = None
                self._expression_generation = None
                self._locomotion_prewarm = None
                self._last_locomotion_stop_mono = 0.0
                self._unified_in_hard_stop = False
            in_turn_now = bool(
                nav_snap.recovery_turn_rate_rps()
                or nav_snap.turning_in_place
                or nav_snap.state == "turning"
                or ctrl.turn_monitor.active
            )
            regime_key = (
                int(nav_snap.goal_id),
                str(nav_snap.state),
                in_turn_now,
                bool(nav_snap.short_step_allowed),
            )
            regime_changed = (regime_key != self._unified_last_regime_key)
            self._unified_last_regime_key = regime_key
            self._unified_nav_snapshot = nav_snap
            in_hard_stop_snap = bool(self._unified_in_hard_stop)
        if self._started and (self._vel_drive_thread is None or not self._vel_drive_thread.is_alive()):
            self._start_ardy_vel_drive_thread()
        if self.ardy is not None:
            if warm_retarget:
                # 同向热切目标：不刹脚不发 stopped，直接唤醒 ARDY 从当前步态分叉弯向新目标。
                self.ardy.notify_context_changed()
            elif handover:
                resume_fn = getattr(self.ardy, "notify_locomotion_resumed", None)
                if callable(resume_fn):
                    resume_fn()
                else:
                    self.ardy.notify_context_changed()
            elif regime_changed or (in_hard_stop_snap and nav_snap.state != "following"):
                # 同一目标内状态切换（wait_map <-> turning <-> following <-> arriving / short_step），
                # 或 10 Hz 新快照确认非 following（turning / stopped）时立即解除 50 Hz 近障延后并唤醒 ARDY。
                clear_defer = nav_snap.state != "following"
                try:
                    self.ardy.notify_context_changed(clear_defer_idle=clear_defer)
                except TypeError:
                    self.ardy.notify_context_changed()
        # 若 50 Hz 后台线程未启动（如离线回放/单元测试），当场同步推进一拍保证确定性。
        if self._vel_drive_thread is None or not self._vel_drive_thread.is_alive():
            self._step_unified_locomotion(now_perf=nav_snap.snapshot_at_s)
        else:
            self._vel_drive_wakeup.set()
        return True

    def _step_unified_locomotion(self, now_perf: float | None = None) -> bool:
        """在 50 Hz 速度线程内执行一拍统一导航运动控制，单一来源写入平移轴与偏航。"""
        now_p = time.perf_counter() if now_perf is None else float(now_perf)
        ctrl = getattr(self, "_locomotion_controller", None)
        if ctrl is None:
            return False
        with self._vel_drive_lock:
            if ctrl.mode != "unified":
                return False
            cached = self._unified_nav_snapshot
            if cached is None:
                return False
            stop_gen = self._locomotion_stop_gen
            rem_horizon = ctrl.turn_monitor.remaining_stall_budget_s(now_p)

        ardy_sample = self._sample_ardy_motion_proposal(turn_horizon_s=rem_horizon)
        fb_sample = self._sample_motion_feedback_perf(now_p)
        sched_sample = self._sample_scheduler_heading()

        # 最后再读一次轻量安全快照，覆盖采样期间发生的取消、近障或目标替换。
        # 缓存只用于核对归属，绝不在导航已撤销授权时用它继续驱动旧目标。
        nav_obj = getattr(self, "navmesh", None)
        try:
            live_snap = nav_obj.locomotion_snapshot() if nav_obj is not None else None
        except Exception as exc:  # noqa: BLE001
            # 读取故障要触发急停，保留同一目标的风格和停稳期限，不能用缓存继续行动。
            self._navmesh_safety_fault = f"locomotion_snapshot_error:{type(exc).__name__}"
            live_snap = replace(cached, safety_read_error=self._navmesh_safety_fault, translation_allowed=False)
        else:
            if (self._navmesh_safety_fault or "").startswith("locomotion_snapshot_error:"):
                self._navmesh_safety_fault = None
        if now_perf is None:
            now_p = time.perf_counter()
        osc = self.osc
        now_m = time.monotonic()
        with self._vel_drive_lock:
            # 急停竞态保护：若采样期间收到 stop_movement / rollback / 清目标，立刻放弃本拍写入！
            if (
                stop_gen != self._locomotion_stop_gen
                or self._unified_nav_snapshot is not cached
                or ctrl.mode != "unified"
            ):
                return False
            if (
                live_snap is None or not live_snap.running or not live_snap.is_unified_nav()
                or live_snap.goal_id != cached.goal_id
            ):
                self._release_unified_navigation_locked()
                return False
            ctrl.set_vrc_max_speeds(self._vrc_fwd_max_mps, self._vrc_right_max_mps)
            prev_dec = ctrl._last_decision
            prev_clamped_zero = ctrl.translation_clamped_zero
            decision = ctrl.step(live_snap, ardy_sample, fb_sample, sched_sample, now_s=now_p)
            cur_clamped_zero = ctrl.translation_clamped_zero
            wake_ardy_turn_exit = bool(
                prev_dec is not None
                and prev_dec.phase in ("turning_in_place", "recovery_turn")
                and decision.phase == "hold_stop"
                and "ardy_not_ready:turning" in decision.reasons
            )
            last_axes = self._vel_drive_last_axes
            if osc is not None:
                if decision.axis_vertical != 0.0 or decision.axis_horizontal != 0.0:
                    set_axes = getattr(osc, "set_axes", None)
                    ttl = max(0.08, float(decision.axis_ttl_s or _ARDY_VEL_DRIVE_AXIS_TTL_S))
                    if callable(set_axes):
                        set_axes(
                            {"move_vertical": decision.axis_vertical, "move_horizontal": decision.axis_horizontal},
                            ttl,
                        )
                    else:
                        osc.set_axis("move_vertical", decision.axis_vertical, ttl)
                        osc.set_axis("move_horizontal", decision.axis_horizontal, ttl)
                    if self._vel_drive_nonzero_since <= 0.0:
                        self._vel_drive_nonzero_since = now_m
                    self._vel_drive_last_axes = (decision.axis_vertical, decision.axis_horizontal)
                    self._vel_drive_last_ardy_vel = (decision.approved_v_fwd_mps, decision.approved_v_right_mps)
                    self._stop_cal_pending = None
                else:
                    if last_axes != (0.0, 0.0):
                        stop_axes = getattr(osc, "stop_axes", None)
                        if callable(stop_axes):
                            stop_axes(("move_vertical", "move_horizontal"))
                        else:
                            osc.stop_all_axes()
                        self._last_locomotion_stop_mono = now_m
                        if abs(last_axes[0]) > 0.08 or abs(last_axes[1]) > 0.08:
                            cal_axis = "forward" if abs(last_axes[0]) >= abs(last_axes[1]) else "lateral"
                            init_buf: list[tuple[float, float]] = []
                            if fb_sample.available:
                                v0_c = (
                                    abs(float(fb_sample.velocity_z))
                                    if (cal_axis == "forward" and fb_sample.velocity_z is not None)
                                    else (
                                        abs(float(fb_sample.velocity_x))
                                        if (cal_axis == "lateral" and fb_sample.velocity_x is not None)
                                        else (
                                            abs(float(fb_sample.horizontal_speed_mps))
                                            if fb_sample.horizontal_speed_mps is not None
                                            else None
                                        )
                                    )
                                )
                                if v0_c is not None:
                                    init_buf.append((now_p, v0_c))
                            self._stop_cal_pending = (cal_axis, now_p, init_buf)
                    self._vel_drive_last_axes = (0.0, 0.0)
                    self._vel_drive_last_ardy_vel = (0.0, 0.0)
                    self._vel_drive_nonzero_since = 0.0

            # 在线静默收集停车速度轨迹供 StopModelCalibrator 持续标定 L / a
            if self._stop_cal_pending is not None and fb_sample.available:
                cal_axis, stop_t, samples_buf = self._stop_cal_pending
                spd_c: float | None = None
                if cal_axis == "forward" and fb_sample.velocity_z is not None:
                    spd_c = abs(float(fb_sample.velocity_z))
                elif cal_axis == "lateral" and fb_sample.velocity_x is not None:
                    spd_c = abs(float(fb_sample.velocity_x))
                elif fb_sample.horizontal_speed_mps is not None:
                    spd_c = abs(float(fb_sample.horizontal_speed_mps))
                if spd_c is not None:
                    samples_buf.append((now_p, spd_c))
                    if spd_c < 0.08 or (now_p - stop_t) >= 1.2:
                        if len(samples_buf) >= 3:
                            ctrl.calibrator.calibrate_from_trace(
                                axis=cal_axis,  # type: ignore[arg-type]
                                stop_cmd_at_s=stop_t,
                                samples=samples_buf,
                            )
                        self._stop_cal_pending = None

            fire_hard_stop = bool(decision.hard_stop and not self._unified_in_hard_stop)
            self._unified_in_hard_stop = bool(decision.hard_stop)
            turn_corr = float(decision.turn_correction_deg)
            accepted_t: bool | None = None
            # 平移、转向与交接共用同一把锁。排队后才允许新控制器发令，避免迟到的旧 halt 覆盖新转身。
            scheduler = self.scheduler
            if scheduler is not None:
                if decision.halt_turn:
                    scheduler.submit("turn", {"halt": True})
                elif abs(turn_corr) >= 0.5:
                    payload: dict[str, Any] = {"correction_deg": turn_corr}
                    if decision.turn_speed_dps is not None:
                        payload["speed_dps"] = float(decision.turn_speed_dps)
                    accepted_t = bool(scheduler.submit("turn", payload).get("accepted"))

            # 行走切入原地转向或避障脱困转向时，立刻撤销旧 walking 段的 path_chase 偏航过户，
            # 防止旧弯道段继续叠加偏航与 recovery_turn 双重甩头。
            if (
                decision.phase in ("turning_in_place", "recovery_turn")
                and ardy_sample.active
                and ardy_sample.regime == "walking"
                and self.ardy is not None
            ):
                takeover_fn = getattr(self.ardy, "notify_turn_takeover", None)
                if callable(takeover_fn):
                    takeover_fn()

            # 急停只在上升沿触发。临时避让保留步态风格，目标结束才清除；
            # 若正在原地转向/避障脱困转向，保留在途 turning 推理不被 _turn_generation 误杀。
            if fire_hard_stop and self.ardy is not None:
                hard_fn = getattr(self.ardy, "notify_hard_stop", None)
                if callable(hard_fn):
                    keep_turning = decision.phase in ("recovery_turn", "turning_in_place")
                    # 50 Hz 近障叠加抢跑在 10 Hz 导航转向快照前时，摇杆和腿部制动仍 0 ms 立即生效，
                    # 仅将 ARDY 投机生成 prompt_hard_stop idle 延后 140 ms（等 1 个 10 Hz 导航拍确认是否进转向）。
                    defer_idle_s = (
                        0.14
                        if (
                            not keep_turning
                            and decision.phase == "veto_stop"
                            and live_snap.is_unified_nav()
                            and live_snap.near_obstacle
                            and live_snap.state == "following"
                            and not live_snap.steep_drop
                            and not live_snap.falling
                            and not live_snap.pose_stale
                            and not live_snap.stereo_stale
                        )
                        else 0.0
                    )
                    try:
                        if defer_idle_s > 0.0:
                            hard_fn(clear_style=False, keep_turning=keep_turning, defer_idle_s=defer_idle_s)
                        else:
                            hard_fn(clear_style=False, keep_turning=keep_turning)
                    except TypeError:
                        try:
                            hard_fn(clear_style=False, keep_turning=keep_turning)
                        except TypeError:
                            try:
                                hard_fn(clear_style=False)
                            except TypeError:
                                hard_fn()
            elif (
                decision.phase == "arriving"
                and (prev_dec is None or prev_dec.phase != "arriving")
                and ardy_sample.active
                and ardy_sample.regime == "walking"
                and math.hypot(ardy_sample.v_fwd_mps, ardy_sample.v_right_mps) > 0.35
                and self.ardy is not None
            ):
                # 刚踏入终点容差并把 VRChat 摇杆归零时，若 ARDY 仍在 >0.35 m/s 迈大步，
                # 立刻启动原地柔和收脚并提前生成站定段，避免在 0.4 s 停稳确认期原地空踏 1–1.5 步。
                self._notify_ardy_walk_stopped(clear_style=False, axes_zeroed=True)
            elif (
                cur_clamped_zero
                and not prev_clamped_zero
                and ardy_sample.active
                and ardy_sample.regime == "walking"
                and decision.phase not in ("turning_in_place", "recovery_turn")
                and self.ardy is not None
            ):
                # 50 Hz 控制器因停距/净空/等图持续将平移摇杆压成 0 时，原地刹住旧 walking 段的双腿，
                # 保留同目标步态风格（clear_style=False），杜绝“干走路不前进”。
                self._notify_ardy_walk_stopped(clear_style=False, axes_zeroed=True)
            elif (
                prev_clamped_zero
                and not cur_clamped_zero
                and decision.phase in ("cruise", "approach", "short_step")
                and self.ardy is not None
            ):
                # 临时停滞解除时立即恢复原步态，避免与 ARDY 刹停状态互相干等。
                resume_fn = getattr(self.ardy, "notify_locomotion_resumed", None)
                if callable(resume_fn):
                    try:
                        resume_fn(goal_id=int(live_snap.goal_id))
                    except TypeError:
                        resume_fn()
            elif (
                decision.phase == "hold_stop"
                and "ardy_not_ready:idle" in decision.reasons
                and live_snap.state == "following"
                and live_snap.can_translate()
                and not live_snap.near_obstacle
                and not live_snap.steep_drop
                and (
                    live_snap.lookahead_err_rad is None
                    or abs(float(live_snap.lookahead_err_rad)) <= math.radians(40.0)
                )
                and self.ardy is not None
            ):
                # 同目标瞬态避障/刷新接管（1-2 拍 recovery_turn）解除后立即尝试 0 ms 恢复原 walking 段，
                # 杜绝原段被不可逆锁死在 ardy_not_ready:idle 罚站 1+ 秒。
                resume_fn = getattr(self.ardy, "notify_locomotion_resumed", None)
                if callable(resume_fn):
                    try:
                        resume_fn(goal_id=int(live_snap.goal_id))
                    except TypeError:
                        resume_fn()
            if decision.arrival_confirmed or decision.arrival_unconfirmed or decision.turn_no_progress:
                self._unified_nav_snapshot = None
                self._unified_in_hard_stop = False
                self._unified_last_regime_key = None
                ctrl.reset_goal_state()
                self._notify_ardy_walk_stopped(clear_style=True, axes_zeroed=True)

        if wake_ardy_turn_exit and self.ardy is not None:
            # 50 Hz 转向监护刚刚退出原地转向进入 ardy_not_ready:turning 等待时，立即唤醒 ARDY 生成 walking 段，
            # 不多等最多 100 ms 的生产者休眠或下一次 10 Hz 快照推送。
            self.ardy.notify_context_changed()
        if accepted_t is not None:
            self._record_turn_submission("locomotion_unified", turn_corr, accepted_t)
            if self.action_timeline is not None:
                self.action_timeline.record_turn(yaw_delta=turn_corr, sent=accepted_t)
        # 导航回调可能获取导航锁，留在速度锁外执行，并由导航按目标编号复核。
        if decision.arrival_confirmed:
            if nav_obj is not None and callable(getattr(nav_obj, "confirm_goal_arrived", None)):
                try:
                    nav_obj.confirm_goal_arrived(
                        decision.goal_id,
                        first_tol_to_settled_m=decision.first_tol_to_settled_m,
                        first_tol_odometry_m=decision.first_tol_odometry_m,
                        first_tol_map_correction_m=decision.first_tol_map_correction_m,
                    )
                except TypeError:
                    nav_obj.confirm_goal_arrived(
                        decision.goal_id,
                        first_tol_to_settled_m=decision.first_tol_to_settled_m,
                    )
            return False
        if decision.arrival_unconfirmed:
            if nav_obj is not None and callable(getattr(nav_obj, "abort_goal_unconfirmed", None)):
                nav_obj.abort_goal_unconfirmed(
                    decision.goal_id,
                    decision.arrival_unconfirmed_reason or "settle_timeout",
                )
            return False
        if decision.turn_no_progress:
            if nav_obj is not None and callable(getattr(nav_obj, "report_turn_no_progress", None)):
                nav_obj.report_turn_no_progress(decision.goal_id, decision.turn_diagnostic)
            return False
        if decision.left_goal_tolerance:
            if nav_obj is not None and callable(getattr(nav_obj, "request_short_path_revalidation", None)):
                nav_obj.request_short_path_revalidation(decision.goal_id)
        return True

    def _step_ardy_vel_drive(self, now: float | None = None) -> bool:
        """执行一拍（50 Hz）ARDY 瞬时根速度 -> VRChat 线性摇杆闭环换算。

        设计要点：
        1. 静止起走时保持摇杆 0.0 直到 ARDY 真正切入 walking（上限 0.55 s 兜底），彻底消灭起步滞后滑行；
        2. 提前 60 ms（_ARDY_VEL_DRIVE_LEAD_S）采样 ARDY 缩放后的根速度，抵消 VRChat 3 帧物理响应滞后；
        3. 仅在指令方向且同号门控内输出并限幅（<= 1.15× 目标速），防止行走骨盆左右摆动串扰横移轴；
        4. 按实测死区 0.10 + 线性斜率反解摇杆值，发 120 ms 短 TTL 死人保护包，急停时在锁内立刻硬清零。
        """
        ctrl = getattr(self, "_locomotion_controller", None)
        if (
            ctrl is not None
            and ctrl.mode == "unified"
            and getattr(self, "_unified_nav_snapshot", None) is not None
        ):
            return self._step_unified_locomotion()

        t = time.monotonic() if now is None else float(now)
        bridge = self.ardy
        osc = self.osc
        generation = self._expression_generation
        travel = self._expression_velocity(generation) if generation is not None else None
        with self._vel_drive_lock:
            intent = self._locomotion_intent
            decel = self._locomotion_decel_tail
            if generation != self._expression_generation:
                travel = None
            if intent is not None or decel is not None:
                self._expression_generation = None
                travel = None
            if travel is not None and travel[2]:
                if travel[2] != "finished" and bridge is not None:
                    bridge.cancel_expression_travel(generation, obstacle=travel[2] in {
                        "corridor_blocked", "front_obstacle", "front_drop", "start_not_free", "no_exit",
                    })
                self._expression_generation = None
                self._expression_block = travel[2]
                self._last_locomotion_stop_mono = t
                travel = None
            last_axes = self._vel_drive_last_axes
            last_vel = self._vel_drive_last_ardy_vel
            if travel is None and intent is None and decel is None and last_axes == (0.0, 0.0):
                return False
            if osc is None:
                self._locomotion_intent = None
                self._locomotion_decel_tail = None
                self._vel_drive_last_axes = (0.0, 0.0)
                self._vel_drive_last_ardy_vel = (0.0, 0.0)
                self._vel_drive_nonzero_since = 0.0
                return False

            sample_lead_s = _ARDY_VEL_DRIVE_BRAKE_LEAD_S if (intent is None and decel is not None) else _ARDY_VEL_DRIVE_LEAD_S
            sample = None
            if self._ardy_vel_drive_enabled and callable(getattr(bridge, "sample_motion", None)):
                # 输出线程可能错过整段姿态保留窗。即使已经 stale，也不能把旧指令转成开环推杆。
                sample = self._sample_ardy_motion_proposal(lead_s=sample_lead_s)
            drive_active = sample.active if sample is not None else self._ardy_vel_drive_active()
            if not drive_active or bridge is None:
                rem = (intent.expires_at - t) if (intent is not None and not intent.awaiting_walk_start) else (
                    intent.duration_s if intent is not None else 0.0
                )
                self._locomotion_intent = None
                self._locomotion_decel_tail = None
                self._vel_drive_last_axes = (0.0, 0.0)
                self._vel_drive_last_ardy_vel = (0.0, 0.0)
                self._vel_drive_nonzero_since = 0.0
                set_axes = getattr(osc, "set_axes", None)
                # 下线移交也要遵守导航急停，不能把上一拍的旧意图直接续发给 OSC。
                if intent is not None and intent.navigation and self._navmesh_near_obstacle_stop():
                    intent = None
                if intent is not None and rem > 0.05 and callable(set_axes):
                    set_axes({"move_vertical": intent.vertical, "move_horizontal": intent.horizontal}, rem)
                elif last_axes != (0.0, 0.0):
                    stop_axes = getattr(osc, "stop_axes", None)
                    if callable(stop_axes):
                        stop_axes(("move_vertical", "move_horizontal"))
                    else:
                        osc.stop_all_axes()
                return False

            if sample is None:
                sample = self._sample_ardy_motion_proposal(lead_s=sample_lead_s)
            v_fwd, v_right, regime = sample.v_fwd_mps, sample.v_right_mps, sample.regime
            path_chase_active = sample.path_chase_active
            goal_approach_active = sample.goal_approach_active
            # 移步表演在锁外已按代次和地图授权单独采样，不能用导航前瞻覆盖它。
            ardy_ok = sample.active and (sample.chunk_valid or (
                travel is not None and sample.regime == "exhausted"
            ))
            if not ardy_ok:
                self._locomotion_intent = None
                self._locomotion_decel_tail = None
                if last_axes != (0.0, 0.0):
                    stop_axes = getattr(osc, "stop_axes", None)
                    if callable(stop_axes):
                        stop_axes(("move_vertical", "move_horizontal"))
                    else:
                        osc.stop_all_axes()
                self._vel_drive_last_axes = (0.0, 0.0)
                self._vel_drive_last_ardy_vel = (0.0, 0.0)
                self._vel_drive_nonzero_since = 0.0
                return False

            out_v_fwd, out_v_right = travel[:2] if travel is not None else (0.0, 0.0)

            if intent is not None:
                if regime == "walking":
                    if intent.awaiting_walk_start:
                        intent.awaiting_walk_start = False
                        intent.expires_at = t + intent.duration_s
                    intent.entered_walking = True
                elif intent.awaiting_walk_start and (t - intent.created_at) >= _ARDY_VEL_DRIVE_START_GRACE_S:
                    intent.awaiting_walk_start = False
                    intent.expires_at = t + intent.duration_s

                if intent.awaiting_walk_start:
                    # ARDY 仍在生成起步首段，保持摇杆 0.0 等待真正迈脚，0 ms 滑步。
                    out_v_fwd = 0.0
                    out_v_right = 0.0
                elif t >= intent.expires_at:
                    # 定时走位自然到期，切入有界减速尾迹跟 ARDY 收脚落地。
                    if intent.entered_walking and (abs(last_vel[0]) > 0.12 or abs(last_vel[1]) > 0.12):
                        tgt_f_exp = abs(vrc_axis_to_speed_mps(intent.vertical, self._vrc_fwd_max_mps))
                        tgt_r_exp = abs(vrc_axis_to_speed_mps(intent.horizontal, self._vrc_right_max_mps))
                        decel_budget: float | None = None
                        if intent.navigation:
                            decel_budget = self._navmesh_remaining_stop_budget()
                        decel = _DecelTail(
                            started_at=t,
                            navigation=intent.navigation,
                            path_chase=path_chase_active,
                            sign_fwd=(1.0 if intent.vertical > 0.0 else (-1.0 if intent.vertical < 0.0 else 0.0)),
                            sign_right=(1.0 if intent.horizontal > 0.0 else (-1.0 if intent.horizontal < 0.0 else 0.0)),
                            max_fwd_mps=max(abs(last_vel[0]), intent.peak_fwd_mps, tgt_f_exp * 1.28),
                            max_right_mps=max(abs(last_vel[1]), intent.peak_right_mps, tgt_r_exp * 1.28, 1.40 if path_chase_active else 0.0),
                            remaining_budget_m=decel_budget,
                            last_step_t=t,
                        )
                        self._locomotion_decel_tail = decel
                    self._locomotion_intent = None
                    intent = None
                    self._last_locomotion_stop_mono = t
                    self._notify_ardy_walk_stopped()
                else:
                    tgt_fwd = vrc_axis_to_speed_mps(intent.vertical, self._vrc_fwd_max_mps)
                    tgt_right = vrc_axis_to_speed_mps(intent.horizontal, self._vrc_right_max_mps)
                    if not intent.entered_walking and regime != "walking":
                        # 超过起步宽限仍未进入 walking（例如表演提示占住 ARDY）：限速温和前移防死锁，绝不爆冲 4 m/s 滑步。
                        out_v_fwd = math.copysign(min(abs(tgt_fwd), _ARDY_VEL_DRIVE_FALLBACK_MAX_MPS), tgt_fwd) if tgt_fwd != 0.0 else 0.0
                        out_v_right = math.copysign(min(abs(tgt_right), _ARDY_VEL_DRIVE_FALLBACK_MAX_MPS), tgt_right) if tgt_right != 0.0 else 0.0
                    elif regime in ("turning", "expressive"):
                        out_v_fwd = 0.0
                        out_v_right = 0.0
                    elif regime == "idle" and intent.entered_walking:
                        # 若上层发了极小残余摇杆（<0.25 m/s）已把 ARDY 送入自然刹停段，不得用极小 tgt_fwd
                        # 把正在收脚的 ARDY 根速度夹死在原地搓脚；按入刹前巡航上限 1:1 跟随，并在落脚阈值干脆归零。
                        still_braking = sample.is_braking_or_walking
                        sub_walk_cmd = math.hypot(tgt_fwd, tgt_right) < 0.25
                        if still_braking or not sub_walk_cmd:
                            cap_f = max(abs(tgt_fwd) * 1.28, intent.peak_fwd_mps) if still_braking else abs(tgt_fwd) * 1.28
                            cap_r = max(abs(tgt_right) * 1.28, intent.peak_right_mps) if still_braking else abs(tgt_right) * 1.28
                            if abs(intent.vertical) >= 0.05 and (v_fwd * intent.vertical > 0.0):
                                out_v_fwd = math.copysign(min(abs(v_fwd), cap_f), intent.vertical)
                            if abs(intent.horizontal) >= 0.05 and (v_right * intent.horizontal > 0.0):
                                out_v_right = math.copysign(min(abs(v_right), cap_r), intent.horizontal)
                            if sub_walk_cmd and math.hypot(out_v_fwd, out_v_right) < _ARDY_VEL_DRIVE_BRAKE_CUTOFF_MPS:
                                out_v_fwd = 0.0
                                out_v_right = 0.0
                    else:
                        if path_chase_active:
                            cap_f = max(abs(tgt_fwd) * 1.35, 1.80)
                            if abs(intent.vertical) >= 0.05 and (v_fwd * intent.vertical > 0.0):
                                out_v_fwd = math.copysign(min(abs(v_fwd), cap_f), intent.vertical)
                            if abs(intent.horizontal) >= 0.05 and (v_right * intent.horizontal > 0.0):
                                out_v_right = math.copysign(min(abs(v_right), abs(tgt_right) * 1.28), intent.horizontal)
                            elif abs(v_right) >= 0.16:
                                # 过弯迈步/斜向起步的真实局部侧向速度 1:1 同步到横移轴，消除弯道脚底侧滑；
                                # 直走段因 _straight_walk_path 严格 v_right==0，绝不抖动横移轴。
                                out_v_right = math.copysign(min(abs(v_right), 1.40), v_right)
                            if goal_approach_active and math.hypot(out_v_fwd, out_v_right) < _ARDY_VEL_DRIVE_BRAKE_CUTOFF_MPS:
                                out_v_fwd = 0.0
                                out_v_right = 0.0
                        else:
                            if abs(intent.vertical) >= 0.05 and (v_fwd * intent.vertical > 0.0):
                                out_v_fwd = math.copysign(
                                    min(abs(v_fwd), abs(tgt_fwd) * 1.28),
                                    intent.vertical,
                                )
                            if abs(intent.horizontal) >= 0.05 and (v_right * intent.horizontal > 0.0):
                                out_v_right = math.copysign(
                                    min(abs(v_right), abs(tgt_right) * 1.28),
                                    intent.horizontal,
                                )
                        if regime == "walking":
                            intent.peak_fwd_mps = max(intent.peak_fwd_mps, abs(out_v_fwd), abs(tgt_fwd) * 1.28)
                            intent.peak_right_mps = max(intent.peak_right_mps, abs(out_v_right), abs(tgt_right) * 1.28)
                    # P0 安全与停距限幅（旧版/影子模式同样生效）：导航安全失效/近障即停，按停距限制含侧移的总速度。
                    if intent.navigation:
                        if self._navmesh_near_obstacle_stop():
                            out_v_fwd = 0.0
                            out_v_right = 0.0
                            self._locomotion_intent = None
                            intent = None
                        else:
                            nav_budget = self._navmesh_remaining_stop_budget()
                            if nav_budget is not None:
                                sm = self._locomotion_controller.stop_model
                                v_cap = max_safe_speed_for_distance(
                                    nav_budget,
                                    max(sm.latency_fwd_s, sm.latency_lat_s),
                                    min(sm.decel_fwd_mps2, sm.decel_lat_mps2),
                                    sm.safety_margin_m,
                                )
                                tot_v = math.hypot(out_v_fwd, out_v_right)
                                if tot_v > v_cap + 1e-4:
                                    sc = 0.0 if tot_v <= 1e-6 else max(0.0, v_cap / tot_v)
                                    out_v_fwd *= sc
                                    out_v_right *= sc

            if intent is None and decel is not None:
                dt_decel = t - decel.started_at
                near_obs = self._navmesh_near_obstacle_stop()
                turning_requested = bool(
                    (t - float(getattr(self, "_nav_turn_last_mono", 0.0) or 0.0)) <= 0.25
                    and abs(float(getattr(self, "_nav_turn_rate_rps", 0.0) or 0.0)) >= 0.30
                )
                if near_obs or dt_decel >= _ARDY_VEL_DRIVE_DECEL_TAIL_MAX_S or regime not in ("walking", "idle"):
                    self._locomotion_decel_tail = None
                    decel = None
                else:
                    # 仅在进入刹车/静止段（regime == "idle"）后收紧单调上限防止再加速；
                    # GPU 仍在生成刹车段的最初 ~0.35 s（regime == "walking"）保留起步巡航上限，
                    # 避免单步双脚支撑波谷把最后一迈的收脚步速度永久砍半造成脚滑；
                    # 但若正在走切转（turning_requested）或非 goal_approach 段超 0.35 s 仍未切进 idle 刹停段，
                    # 立即按时间平滑收速归零，彻底杜绝停步/拐弯后继续满速飞出 1.3–2.0 m！
                    in_braking_idle = (regime == "idle")
                    walk_wait_scale = 1.0
                    if not in_braking_idle:
                        if turning_requested:
                            walk_wait_scale = max(0.0, 1.0 - dt_decel / 0.25)
                        elif not goal_approach_active and dt_decel > 0.35:
                            walk_wait_scale = max(0.0, 1.0 - (dt_decel - 0.35) / 0.28)
                            decel.late_ramped = True
                    elif decel.late_ramped and not goal_approach_active and dt_decel > 0.35:
                        # 刹车段迟于 0.35 s 才切入 idle 时沿同一衰减包络平稳收零，严禁反弹加速过冲。
                        walk_wait_scale = max(0.0, 1.0 - (dt_decel - 0.35) / 0.28)
                    if walk_wait_scale <= 1e-4:
                        out_v_fwd = 0.0
                        out_v_right = 0.0
                        self._locomotion_decel_tail = None
                        decel = None
                    else:
                        if decel.sign_fwd != 0.0 and (v_fwd * decel.sign_fwd > 0.0):
                            mag = min(abs(v_fwd), decel.max_fwd_mps)
                            if in_braking_idle and not decel.late_ramped:
                                decel.max_fwd_mps = mag
                            out_mag = mag * walk_wait_scale
                            if decel.last_out_fwd_mps > 0.0 and (in_braking_idle or decel.late_ramped):
                                out_mag = min(out_mag, decel.last_out_fwd_mps)
                            decel.last_out_fwd_mps = out_mag
                            out_v_fwd = math.copysign(out_mag, decel.sign_fwd)
                        elif in_braking_idle:
                            decel.max_fwd_mps = 0.0
                            decel.last_out_fwd_mps = 0.0
                        if turning_requested and not in_braking_idle:
                            out_v_right = 0.0
                        elif decel.sign_right != 0.0 and (v_right * decel.sign_right > 0.0):
                            mag = min(abs(v_right), decel.max_right_mps)
                            if in_braking_idle and not decel.late_ramped:
                                decel.max_right_mps = mag
                            out_mag_r = mag * walk_wait_scale
                            if decel.last_out_right_mps > 0.0 and (in_braking_idle or decel.late_ramped):
                                out_mag_r = min(out_mag_r, decel.last_out_right_mps)
                            decel.last_out_right_mps = out_mag_r
                            out_v_right = math.copysign(out_mag_r, decel.sign_right)
                        elif decel.path_chase and abs(v_right) >= 0.16:
                            mag = min(abs(v_right), decel.max_right_mps)
                            if in_braking_idle and not decel.late_ramped:
                                decel.max_right_mps = mag
                            out_mag_r = mag * walk_wait_scale
                            if decel.last_out_right_mps > 0.0 and (in_braking_idle or decel.late_ramped):
                                out_mag_r = min(out_mag_r, decel.last_out_right_mps)
                            decel.last_out_right_mps = out_mag_r
                            out_v_right = math.copysign(out_mag_r, v_right)
                        elif in_braking_idle:
                            decel.max_right_mps = 0.0
                            decel.last_out_right_mps = 0.0

                        spd = math.hypot(out_v_fwd, out_v_right)
                        # P0: 旧减速尾段同样受剩余停距预算约束（含侧移总位移），杜绝到达后再推 0.74 s 越界。
                        if decel.remaining_budget_m is not None:
                            dt_tail = (
                                max(0.0, min(0.10, t - decel.last_step_t))
                                if decel.last_step_t > 0.0
                                else _ARDY_VEL_DRIVE_PERIOD_S
                            )
                            decel.last_step_t = t
                            rem_b = max(0.0, decel.remaining_budget_m - decel.consumed_m)
                            sm_t = self._locomotion_controller.stop_model
                            v_b_cap = min(
                                max_safe_speed_for_distance(
                                    rem_b,
                                    max(sm_t.latency_fwd_s, sm_t.latency_lat_s),
                                    min(sm_t.decel_fwd_mps2, sm_t.decel_lat_mps2),
                                    sm_t.safety_margin_m,
                                ),
                                rem_b / max(dt_tail, _ARDY_VEL_DRIVE_PERIOD_S),
                            )
                            if rem_b <= 0.01 or v_b_cap <= 0.04:
                                out_v_fwd = 0.0
                                out_v_right = 0.0
                                spd = 0.0
                            elif spd > v_b_cap + 1e-4:
                                sc_b = max(0.0, v_b_cap / spd)
                                out_v_fwd *= sc_b
                                out_v_right *= sc_b
                                spd = math.hypot(out_v_fwd, out_v_right)
                            decel.consumed_m += spd * dt_tail
                        still_braking = sample.is_braking_or_walking
                        # 达到落脚阈值（< 0.20 m/s）或 ARDY 已切回平静站立时立刻松杆归零（不再多等 60 ms 发 0.12 非零杆推滑行）。
                        if (in_braking_idle and not still_braking and spd < 0.22) or spd < _ARDY_VEL_DRIVE_BRAKE_CUTOFF_MPS:
                            out_v_fwd = 0.0
                            out_v_right = 0.0
                            self._locomotion_decel_tail = None
                            decel = None
                        else:
                            decel.low_vel_since = 0.0

            # 长收脚可能超过最初的反馈屏蔽窗口。以最后一次松杆为准，隔离迟到的速度回传。
            if intent is None and decel is None and travel is None and last_axes != (0.0, 0.0):
                self._last_locomotion_stop_mono = t
            ax_v = vrc_speed_mps_to_axis(out_v_fwd, self._vrc_fwd_max_mps)
            ax_h = vrc_speed_mps_to_axis(out_v_right, self._vrc_right_max_mps)
            set_axes = getattr(osc, "set_axes", None)
            if ax_v != 0.0 or ax_h != 0.0:
                if callable(set_axes):
                    set_axes({"move_vertical": ax_v, "move_horizontal": ax_h}, _ARDY_VEL_DRIVE_AXIS_TTL_S)
                else:
                    osc.set_axis("move_vertical", ax_v, _ARDY_VEL_DRIVE_AXIS_TTL_S)
                    osc.set_axis("move_horizontal", ax_h, _ARDY_VEL_DRIVE_AXIS_TTL_S)
                if self._vel_drive_nonzero_since <= 0.0:
                    self._vel_drive_nonzero_since = t
                self._vel_drive_last_axes = (ax_v, ax_h)
                self._vel_drive_last_ardy_vel = (out_v_fwd, out_v_right)
            else:
                if last_axes != (0.0, 0.0):
                    stop_axes = getattr(osc, "stop_axes", None)
                    if callable(stop_axes):
                        stop_axes(("move_vertical", "move_horizontal"))
                    else:
                        osc.stop_all_axes()
                self._vel_drive_last_axes = (0.0, 0.0)
                self._vel_drive_last_ardy_vel = (0.0, 0.0)
                self._vel_drive_nonzero_since = 0.0

            keep_running = bool(
                self._locomotion_intent is not None
                or self._locomotion_decel_tail is not None
                # 表演起步和换脚间隙也要按 50 Hz 采样，不能降到 80 ms 才发现短步。
                or self._expression_generation is not None
                or self._vel_drive_last_axes != (0.0, 0.0)
            )

        return keep_running

    def _notify_ardy_walk_stopped(self, *, clear_style: bool = False, axes_zeroed: bool = False) -> None:
        """在移动意图撤销时同步作废旧步态，避免下一条起步请求被迟到的停车通知误清。"""
        bridge = self.ardy
        if bridge is not None:
            notify = getattr(bridge, "notify_locomotion_stopped", None)
            if callable(notify):
                try:
                    notify(clear_style=clear_style, axes_zeroed=axes_zeroed)
                except TypeError:
                    try:
                        notify(clear_style=clear_style)
                    except TypeError:
                        notify()
            else:
                bridge.notify_context_changed()

    def set_locomotion(
        self, vertical: Any, horizontal: Any, duration_ms: Any, *, navigation: bool = False,
    ) -> tuple[bool, str | None]:
        """走位固定走 VRChat OSC，不经过 ``input.primary`` 路由。

        移动是游戏输入，不是骨骼姿态。VMC 那条路把摇杆值写成 avatar 的手臂
        pose，看起来像在推摇杆，VRChat 却收不到 ``/input/Move*``——人不动，
        而调用方拿到的是 ``accepted: true``。VMC 只负责待机动作。

        当 ARDY 在线且启用根速度闭环反驱时，这里立即登记上层移动意图并返回（< 1 ms 非阻塞），
        由 50 Hz 跟随环把 ARDY 瞬时根速度实时反解为 VRChat 线性摇杆值，实现 0 起步滑步与 1:1 锁脚。
        """
        try:
            normalized_vertical = _osc_axis_value(vertical, "vertical")
            normalized_horizontal = _osc_axis_value(horizontal, "horizontal")
            normalized_duration = _osc_duration_ms(duration_ms, 1000)
        except ValueError as exc:
            return False, str(exc)
        if self.osc is None:
            return False, "VRChat OSC bridge is unavailable"
        duration_s = normalized_duration / 1000.0
        def record(sent: bool) -> None:
            if self.action_timeline is not None:
                # 路线执行和手动 OSC 都统一进入动作时间轴；失败也要留痕。
                self.action_timeline.record_command(
                    forward=normalized_vertical, strafe=normalized_horizontal, sent=sent
                )

        if self._ardy_vel_drive_active():
            if not navigation:
                # 手动走位接管：先清除统一导航接管状态，严禁两处同写一轴。
                with self._vel_drive_lock:
                    if self._unified_nav_snapshot is not None:
                        self._unified_nav_snapshot = None
                        self._locomotion_controller.reset_goal_state()
            if abs(normalized_vertical) <= 0.05 and abs(normalized_horizontal) <= 0.05:
                ok_s, err_s = self.soft_stop_locomotion()
                record(ok_s)
                return ok_s, err_s
            now = time.monotonic()
            with self._vel_drive_lock:
                prev = self._locomotion_intent
                had_active = prev is not None and (prev.awaiting_walk_start or now < prev.expires_at)
                same_dir = (
                    had_active
                    and prev is not None
                    and (normalized_vertical == 0.0 or prev.vertical * normalized_vertical > 0.0)
                    and (normalized_horizontal == 0.0 or prev.horizontal * normalized_horizontal > 0.0)
                )
                if not had_active:
                    ardy_stab = None
                    if self.ardy is not None:
                        try:
                            ardy_stab = str(self.ardy.snapshot().get("stabilize_mode") or "")
                        except Exception:
                            ardy_stab = None
                    awaiting_start = bool(
                        self.ardy is not None
                        and (self.ardy.is_standing_idle() or ardy_stab == "turning")
                    )
                    entered_walking = not awaiting_start
                    created_at = now
                    started_at = now
                else:
                    awaiting_start = bool(prev.awaiting_walk_start) if prev is not None else False
                    entered_walking = bool(prev.entered_walking) if prev is not None else False
                    created_at = prev.created_at if prev is not None else now
                    started_at = prev.started_at if (prev is not None and same_dir) else now
                self._expression_generation = None
                prev_peak_f = prev.peak_fwd_mps if (prev is not None and same_dir) else 0.0
                prev_peak_r = prev.peak_right_mps if (prev is not None and same_dir) else 0.0
                self._locomotion_intent = _LocomotionIntent(
                    navigation=navigation,
                    vertical=normalized_vertical,
                    horizontal=normalized_horizontal,
                    duration_s=duration_s,
                    duration_ms=float(normalized_duration),
                    created_at=created_at,
                    started_at=started_at,
                    expires_at=now + duration_s,
                    awaiting_walk_start=awaiting_start,
                    entered_walking=entered_walking,
                    peak_fwd_mps=prev_peak_f,
                    peak_right_mps=prev_peak_r,
                )
                self._locomotion_decel_tail = None
                self._locomotion_prewarm = None
                self._last_locomotion_stop_mono = 0.0
                self._locomotion_cmd_duration_ms = float(normalized_duration)
                if self._locomotion_cmd_started_mono <= 0.0 or not same_dir:
                    self._locomotion_cmd_started_mono = now
            if self._started and (self._vel_drive_thread is None or not self._vel_drive_thread.is_alive()):
                self._start_ardy_vel_drive_thread()
            if self.ardy is not None:
                resume_fn = getattr(self.ardy, "notify_locomotion_resumed", None)
                if callable(resume_fn):
                    resume_fn()
                else:
                    self.ardy.notify_context_changed()
            self._vel_drive_wakeup.set()
            record(True)
            return True, None

        # 回退路径（ARDY 未启用/离线）：沿用标准直发 OSC 路径。
        stop_gen = self._locomotion_stop_gen
        if self._should_anticipate_locomotion_start(
            normalized_vertical, normalized_horizontal, normalized_duration
        ):
            if not self._anticipate_locomotion_start(normalized_vertical, normalized_horizontal, navigation=navigation):
                return False, "locomotion cancelled during start anticipation"
        # 起步预热期间可能收到新的近障或陡降帧。仅限制导航推杆，手动操作和归零不受影响。
        if navigation and (normalized_vertical or normalized_horizontal):
            blocked, reason, _ = self._navmesh_safety_check()
            if blocked:
                self.stop_movement()
                record(False)
                return False, reason
        # 急停可能恰好落在预热结束与首包之间。与 stop_all_axes 共用锁，在写轴前核对代号。
        with self._vel_drive_lock:
            if stop_gen != self._locomotion_stop_gen:
                self._locomotion_prewarm = None
                record(False)
                return False, "locomotion cancelled before OSC"
            set_axes = getattr(self.osc, "set_axes", None)
            if callable(set_axes):
                result = set_axes(
                    {
                        "move_vertical": normalized_vertical,
                        "move_horizontal": normalized_horizontal,
                    },
                    duration_s,
                )
                record(bool(result[0]))
                if result[0]:
                    self._locomotion_prewarm = None
                    if abs(normalized_vertical) > 0.05 or abs(normalized_horizontal) > 0.05:
                        if self._locomotion_cmd_started_mono <= 0.0:
                            self._locomotion_cmd_started_mono = time.monotonic()
                        self._last_locomotion_stop_mono = 0.0
                        self._locomotion_cmd_duration_ms = float(normalized_duration)
                    else:
                        self._locomotion_cmd_started_mono = 0.0
                        self._locomotion_cmd_duration_ms = 0.0
                    if self.ardy is not None:
                        self.ardy.notify_context_changed()
                else:
                    self._locomotion_prewarm = None
                return result
            vertical_result = self.osc.set_axis("move_vertical", normalized_vertical, duration_s)
            if not vertical_result[0]:
                rollback = getattr(self.osc, "stop_axes", None)
                if callable(rollback):
                    rollback(("move_vertical", "move_horizontal"))
                else:
                    self.osc.stop_all_axes()
                record(False)
                return False, vertical_result[1] or "VRChat OSC locomotion send failed"
            horizontal_result = self.osc.set_axis("move_horizontal", normalized_horizontal, duration_s)
            if horizontal_result[0]:
                record(True)
                return True, None
            # 部分移动命令不安全：释放两个移动轴，避免调用方收到看似成功的半条命令。
            rollback = getattr(self.osc, "stop_axes", None)
            if callable(rollback):
                rollback(("move_vertical", "move_horizontal"))
            else:
                self.osc.stop_all_axes()
            record(False)
            return False, horizontal_result[1] or "VRChat OSC locomotion send failed"

    def _prepare_ardy_standing_turn(self, delta_deg: float) -> tuple[bool, float | None]:
        """ARDY 在线时的原地转身脚步同步：限速到真人步频（~95°/s）并对静止首次转身做 150 ms 预热。

        - 若 ARDY 未启用/离线、转角 < 25°（微小转向直接由平滑待机完成更自然）或当前正在行走中
          （例如导航边走边转向），直接返回 ``(True, None)``，0 ms 延迟、沿用默认高速转向；
        - 若 ARDY 处于平静待机且原地转身 >= 25°，先写入 _turn_prewarm 并唤醒 ARDY 生成真实
          迈步转身帧（最多等 150 ms，可被 stop_movement 立即取消），再以 ~95°/s 平滑加减速旋转。
        """
        if self.ardy is None or not self.ardy.is_active():
            return True, None
        if abs(delta_deg) < 25.0:
            return True, None
        # 行走中叠加转向（如 NavMesh 边走边避障）不限速、不预热。
        if self._has_active_locomotion_intent():
            return True, None
        osc = self.osc
        if osc is not None:
            try:
                snap = osc.snapshot(include_parameters=False)
            except Exception:
                snap = None
            active_axes = snap.get("active_axes") if isinstance(snap, Mapping) else None
            if isinstance(active_axes, Mapping):
                for axis in ("move_vertical", "move_horizontal"):
                    rec = active_axes.get(axis)
                    if (
                        isinstance(rec, Mapping)
                        and float(rec.get("remaining_ms") or 0.0) > 0.0
                        and abs(float(rec.get("value") or 0.0)) >= 0.08
                    ):
                        return True, None
        with self._vel_drive_lock:
            self._locomotion_decel_tail = None

        # 若同轮内联 [m: ...]（如 turn around）抢先几毫秒到达，再由 body_turn 启动真实转向，
        # 立即清掉显式动作词，避免 ARDY 局部旋转与调度器朝向旋转叠加成双倍“转过头”。
        try:
            if self.ardy.snapshot().get("explicit_prompt"):
                self.ardy.clear_prompt()
                self._record_ardy_prompt_event(
                    source="body_turn",
                    raw_prompt=None,
                    prompt=None,
                    accepted=True,
                    reason="cleared_for_turn",
                )
        except Exception:
            pass

        speed_dps = float(self._ardy_standing_turn_speed_dps)
        yaw_rate_rps = math.copysign(min(2.0, max(1.5, math.radians(speed_dps))), delta_deg)
        now = time.monotonic()
        self._turn_prewarm = (yaw_rate_rps, now + 0.45)
        self.ardy.notify_context_changed()

        if self._locomotion_start_anticipation_ms > 0 and self.ardy.is_standing_idle():
            stop_gen = self._locomotion_stop_gen
            self._locomotion_stop_event.clear()
            turn_wait_ms = min(260, self._locomotion_start_anticipation_ms)
            deadline = now + (turn_wait_ms / 1000.0)
            while True:
                if self._locomotion_stop_gen != stop_gen:
                    self._turn_prewarm = None
                    return False, None
                if not self.ardy.is_standing_idle():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._locomotion_stop_event.wait(timeout=min(0.025, remaining))
        return True, speed_dps

    def set_turn(
        self,
        horizontal: Any,
        duration_ms: Any,
        source: str = "set_turn",
    ) -> tuple[bool, str | None]:
        """转向走 AnyaDance，直接转虚拟 HMD，不经 VRChat 的输入层。

        VR 模式下 ``/input/LookHorizontal`` 是死路：VRChat 只在桌面模式把它当连续
        转向，实测发再干净的边沿镜头也不动，但 OSC 照样回 ``accepted: true``。
        完全虚拟模式下虚拟 HMD 就是相机，转它才是唯一可靠的转向手段，而且实测移动
        方向跟着头走——转向 + 前进因此能组成完整的二维导航。

        这里**不**回落到 OSC。已知在本机配置下那条路径不产生任何效果，回落只会把
        「没转」重新包装成成功，正是之前查了很久的那个坑。
        """
        try:
            normalized_horizontal = _osc_axis_value(horizontal, "horizontal")
            normalized_duration = _osc_duration_ms(duration_ms, 500)
        except ValueError as exc:
            return False, str(exc)
        if self.scheduler is None:
            return False, "AnyaDance scheduler is not initialized"
        delta_deg = normalized_horizontal * TURN_SPEED_DPS * (normalized_duration / 1000.0)
        proceed, speed_dps = self._prepare_ardy_standing_turn(delta_deg)
        if not proceed:
            return False, "turn cancelled by stop_movement during start anticipation"
        turn_params: dict[str, Any] = {"delta_deg": delta_deg}
        if speed_dps is not None:
            turn_params["speed_dps"] = speed_dps
        result = self.scheduler.submit("turn", turn_params)
        if result.get("accepted") and self._turn_prewarm is not None:
            # 调度器 60 Hz 线程在 ~16 ms 内生效；交接窗收短到 80 ms，转完立刻停脚不拖尾。
            self._turn_prewarm = (self._turn_prewarm[0], time.monotonic() + 0.08)
        elif not result.get("accepted"):
            self._turn_prewarm = None
        recorder = getattr(self, "_record_turn_submission", None)
        if recorder is not None:
            recorder(source, delta_deg, bool(result.get("accepted")))
        if self.action_timeline is not None:
            self.action_timeline.record_turn(yaw_delta=delta_deg, sent=bool(result.get("accepted")))
        if result.get("accepted") and self.ardy is not None:
            self.ardy.notify_context_changed()
        return bool(result.get("accepted")), result.get("reason")

    def _navmesh_remaining_stop_budget(self) -> float | None:
        """从最新 NavMesh 快照取得当前导航目标的可用停距预算（世界米）；无导航目标时返回 None。"""
        nav = getattr(self, "navmesh", None)
        if nav is None or not getattr(nav, "running", False):
            return None
        snap_fn = getattr(nav, "locomotion_snapshot", None)
        if not callable(snap_fn):
            return None
        try:
            snap = snap_fn()
        except Exception:
            return None
        if snap is None or not isinstance(snap, NavLocomotionSnapshot):
            return None
        if not snap.is_unified_nav():
            return None
        sm = self._locomotion_controller.stop_model
        budgets: list[float] = []
        if snap.in_goal_tol or snap.state in ("arriving", "arrived"):
            budgets.append(sm.goal_overshoot_cap_m)
        else:
            rem = snap.effective_remaining_m()
            if rem is not None:
                budgets.append(max(0.0, rem + sm.goal_overshoot_cap_m))
        dc = float(snap.clearance_m[0]) if snap.clearance_m else 9.9
        if math.isfinite(dc) and dc < 1.60:
            budgets.append(max(0.0, dc - 0.70))
        return min(budgets) if budgets else None

    def _navmesh_safety_check(self) -> tuple[bool, str | None, dict[str, Any] | None]:
        """读取 NavMesh 轻量安全快照（50 Hz 无重锁），读取失败或过期按 fail-closed 禁推并保留故障原因。"""
        nav = getattr(self, "navmesh", None)
        if nav is None or not getattr(nav, "running", False):
            self._navmesh_safety_fault = None
            return False, None, None
        snap_fn = getattr(nav, "motion_safety_snapshot", None)
        if callable(snap_fn):
            try:
                snap = snap_fn()
            except Exception as exc:  # noqa: BLE001
                fault = f"motion_safety_snapshot_error:{type(exc).__name__}"
                self._navmesh_safety_fault = fault
                return True, fault, None
            if not isinstance(snap, Mapping):
                fault = "motion_safety_snapshot_invalid"
                self._navmesh_safety_fault = fault
                return True, fault, None
            now_c = snap.get("clock_s")
            valid_u = snap.get("valid_until_s")
            if isinstance(now_c, (int, float)) and isinstance(valid_u, (int, float)) and float(now_c) > float(valid_u):
                fault = "motion_safety_snapshot_expired"
                self._navmesh_safety_fault = fault
                return True, fault, dict(snap)
            self._navmesh_safety_fault = None
            if snap.get("near_obstacle") or snap.get("steep_drop") or snap.get("falling"):
                return True, str(snap.get("stop_reason") or "near_obstacle"), dict(snap)
            if snap.get("pose_stale") or snap.get("stereo_stale"):
                return True, str(snap.get("stop_reason") or "sensor_stale"), dict(snap)
            if snap.get("narrow_front"):
                return True, "narrow_front", dict(snap)
            clr = snap.get("clearance_m")
            if isinstance(clr, (list, tuple)) and len(clr) >= 1:
                try:
                    if float(clr[0]) < 0.65:
                        return True, "narrow_front", dict(snap)
                except (TypeError, ValueError):
                    pass
            if snap.get("translation_allowed") is False:
                return True, str(snap.get("stop_reason") or "translation_blocked"), dict(snap)
            return False, None, dict(snap)

        # 兼容未实现 motion_safety_snapshot 的轻量测试桩：严格无参调用 status()（修复 include_grid=False 误传参 Bug），
        # 读取失败按 fail-closed 禁推并保留故障原因。
        try:
            st = nav.status()
        except Exception as exc:  # noqa: BLE001
            fault = f"nav_status_error:{type(exc).__name__}"
            self._navmesh_safety_fault = fault
            return True, fault, None
        if not isinstance(st, Mapping):
            fault = "nav_status_invalid"
            self._navmesh_safety_fault = fault
            return True, fault, None
        self._navmesh_safety_fault = None
        if st.get("falling"):
            return True, "falling", dict(st)
        near_obs = st.get("near_obstacle")
        if isinstance(near_obs, Mapping) and near_obs.get("stop"):
            return True, "near_obstacle", dict(st)
        last_step = st.get("last_step")
        if isinstance(last_step, Mapping):
            if last_step.get("drop_stop"):
                return True, "steep_drop", dict(st)
            clr = last_step.get("clearance_m")
            if isinstance(clr, (list, tuple)) and len(clr) >= 1:
                try:
                    if float(clr[0]) < 0.65:
                        return True, "narrow_front", dict(st)
                except (TypeError, ValueError):
                    pass
        return False, None, dict(st)

    def _navmesh_near_obstacle_stop(self) -> bool:
        """检查 NavMesh 当前是否触发近障/陡降/过期/读失败急停，用于软停减速尾迹与导航推杆安全兜底。"""
        stop, _reason, _snap = self._navmesh_safety_check()
        return bool(stop)

    def soft_stop_locomotion(self) -> tuple[bool, str | None]:
        """正常到达/收尾时的防脚滑软停：立刻切换 ARDY 到收脚步，并用有界减速尾迹 1:1 跟随根速度落地。

        安全守卫：若 ARDY 未启用、未在行走、当前速度极低或 NavMesh 前方近障，自动降级为 0 ms 硬急停。
        """
        with self._vel_drive_lock:
            if self._release_unified_navigation_locked():
                return True, None
        if self._expression_generation is not None or not self._ardy_vel_drive_active() or self._navmesh_near_obstacle_stop():
            return self.stop_movement()

        now = time.monotonic()
        entered_soft = False
        cancelled_pending_only = False
        with self._vel_drive_lock:
            intent = self._locomotion_intent
            if intent is None and self._locomotion_decel_tail is not None:
                # 幂等保护：例如 navmesh_cancel(soft=True) 刚启动减速尾迹，外层再调 soft_stop_locomotion 绝不误清尾迹。
                return True, None
            last_vel = self._vel_drive_last_ardy_vel
            last_axes = self._vel_drive_last_axes
            was_walking = bool(
                (intent is not None and intent.entered_walking)
                or (abs(last_vel[0]) > 0.14 or abs(last_vel[1]) > 0.14)
                or (abs(last_axes[0]) > 0.14 or abs(last_axes[1]) > 0.14)
            )
            if was_walking:
                # 取当前意图方向或末次真实速度方向，构建防加速减速尾迹跟随 ARDY 收脚步。
                sign_f = 0.0
                sign_r = 0.0
                if intent is not None:
                    sign_f = 1.0 if intent.vertical > 0.05 else (-1.0 if intent.vertical < -0.05 else 0.0)
                    sign_r = 1.0 if intent.horizontal > 0.05 else (-1.0 if intent.horizontal < -0.05 else 0.0)
                if sign_f == 0.0 and abs(last_vel[0]) > 0.12:
                    sign_f = 1.0 if last_vel[0] > 0.0 else -1.0
                if sign_r == 0.0 and abs(last_vel[1]) > 0.12:
                    sign_r = 1.0 if last_vel[1] > 0.0 else -1.0
                init_f = abs(last_vel[0])
                init_r = abs(last_vel[1])
                if intent is not None and sign_f != 0.0:
                    tgt_f = abs(vrc_axis_to_speed_mps(intent.vertical, self._vrc_fwd_max_mps))
                    init_f = max(init_f, intent.peak_fwd_mps, tgt_f * 1.28)
                if intent is not None and sign_r != 0.0:
                    tgt_r = abs(vrc_axis_to_speed_mps(intent.horizontal, self._vrc_right_max_mps))
                    init_r = max(init_r, intent.peak_right_mps, tgt_r * 1.28)
                if sign_f != 0.0 or sign_r != 0.0:
                    bridge_cur = self.ardy
                    chase_fn = getattr(bridge_cur, "is_path_chase_active", None)
                    in_chase = False
                    if callable(chase_fn):
                        try:
                            in_chase = bool(chase_fn())
                        except Exception:
                            in_chase = False
                    decel_budget = self._navmesh_remaining_stop_budget() if (intent and intent.navigation) else None
                    self._locomotion_decel_tail = _DecelTail(
                        started_at=now,
                        navigation=bool(intent and intent.navigation),
                        path_chase=in_chase,
                        sign_fwd=sign_f,
                        sign_right=sign_r,
                        max_fwd_mps=max(0.25, init_f),
                        max_right_mps=max(0.25, init_r, 1.40 if in_chase else 0.0),
                        remaining_budget_m=decel_budget,
                        last_step_t=now,
                    )
                    self._locomotion_intent = None
                    self._notify_ardy_walk_stopped()
                    entered_soft = True
            elif abs(last_axes[0]) <= 1e-4 and abs(last_axes[1]) <= 1e-4:
                # 尚未真正推杆起步（例如 awaiting_walk_start 期间切回转向）或已完全停稳：
                # 仅撤销挂起意图并作废在途行走生成，绝不降级成 stop_movement() 误发 notify_hard_stop() 打断转身/停稳站姿。
                if intent is not None:
                    self._locomotion_intent = None
                    self._notify_ardy_walk_stopped()
                cancelled_pending_only = True

        if cancelled_pending_only:
            self._locomotion_prewarm = None
            self._locomotion_cmd_started_mono = 0.0
            self._locomotion_cmd_duration_ms = 0.0
            self._nav_curve_yaw_rps = 0.0
            self._nav_curve_last_mono = 0.0
            self._vel_drive_wakeup.set()
            return True, None

        if not entered_soft:
            return self.stop_movement()

        self._locomotion_prewarm = None
        self._locomotion_cmd_started_mono = 0.0
        self._locomotion_cmd_duration_ms = 0.0
        self._turn_prewarm = None
        self._nav_turn_rate_rps = 0.0
        self._nav_turn_last_mono = 0.0
        self._nav_turn_wait_since = 0.0
        self._nav_turn_zero_omega_since = 0.0
        self._nav_curve_yaw_rps = 0.0
        self._nav_curve_last_mono = 0.0
        self._last_locomotion_stop_mono = now
        if self.scheduler is not None:
            self.scheduler.submit("turn", {"halt": True})
        self._vel_drive_wakeup.set()
        return True, None

    def stop_movement(self) -> tuple[bool, str | None]:
        """释放移动轴。OSC 存在时，它的结果决定成败。

        走位与转向现在只经由 OSC，因此只有 ``stop_all_axes`` 能真正让人停下。
        VMC 覆盖层照常清掉（它持有待机动作的轴），但它成功不能掩盖 OSC 失败：
        那会把"还在走"报成已停住，而调用方不会重试。
        """
        # 立刻作废任何正在进行的起步/转身预热与根速度闭环驱动（含减速尾迹），保证急停永远是 0 ms 最高优先级。
        self._clear_ardy_vel_drive_state(stop_osc=False)
        self._locomotion_prewarm = None
        self._locomotion_cmd_started_mono = 0.0
        self._locomotion_cmd_duration_ms = 0.0
        self._turn_prewarm = None
        self._nav_turn_rate_rps = 0.0
        self._nav_turn_last_mono = 0.0
        self._nav_turn_wait_since = 0.0
        self._nav_turn_zero_omega_since = 0.0
        self._nav_curve_yaw_rps = 0.0
        self._nav_curve_last_mono = 0.0
        self._locomotion_stop_event.set()
        wake = getattr(self.navmesh, "wake_prewarm", None)
        if wake is not None:
            wake()
        direct_reason: str | None = None
        if self.config.input.primary == "anyadance" and self.scheduler is not None:
            result = self.scheduler.submit("input_release", {"side": "all"})
            direct_reason = result.get("reason")
            direct_ok = bool(result.get("accepted"))
        else:
            direct_ok = False
        if self.scheduler is not None:
            # 转向不在 OSC 轴里，stop_all_axes 碰不到它。不停就会继续转到目标角度。
            self.scheduler.submit("turn", {"halt": True})
        if self.osc is not None:
            with self._vel_drive_lock:
                osc_ok, osc_reason = self.osc.stop_all_axes()
            if osc_ok:
                self._last_locomotion_stop_mono = time.monotonic()
                if self.ardy is not None:
                    hard_fn = getattr(self.ardy, "notify_hard_stop", None)
                    if callable(hard_fn):
                        try:
                            hard_fn(clear_style=True)
                        except TypeError:
                            hard_fn()
                    else:
                        self.ardy.notify_context_changed()
                return True, None
            return False, osc_reason or "VRChat OSC movement release failed"
        if direct_ok:
            self._last_locomotion_stop_mono = time.monotonic()
            if self.ardy is not None:
                hard_fn = getattr(self.ardy, "notify_hard_stop", None)
                if callable(hard_fn):
                    try:
                        hard_fn(clear_style=True)
                    except TypeError:
                        hard_fn()
                else:
                    self.ardy.notify_context_changed()
            return True, None
        return False, direct_reason or "movement release failed"

    def set_controller_axes(self, side: Any, x: Any, y: Any, duration_ms: Any) -> tuple[bool, str | None]:
        normalized_side = str(side or "").strip().lower()
        if normalized_side not in {"left", "right"}:
            return False, "side must be left or right"
        try:
            normalized_x = _osc_axis_value(x, "x")
            normalized_y = _osc_axis_value(y, "y")
            normalized_duration = _osc_duration_ms(
                duration_ms,
                1000,
                name="duration_ms",
            )
        except ValueError as exc:
            return False, str(exc)
        if self.config.input.primary == "anyadance" and self.scheduler is not None:
            result = self.scheduler.submit(
                "input_axes",
                {
                    "side": normalized_side,
                    "x": normalized_x,
                    "y": normalized_y,
                    "duration_ms": min(normalized_duration, self.config.input.max_hold_ms),
                },
            )
            if result.get("accepted") or not self.config.input.osc_fallback:
                return bool(result.get("accepted")), result.get("reason")
        if not self.config.input.osc_fallback or self.osc is None:
            return False, "AnyaDance scheduler is not initialized"
        if normalized_side == "left":
            return self.set_locomotion(normalized_y, normalized_x, normalized_duration)
        return self.set_turn(normalized_x, normalized_duration, source="axes:right_fallback")

    def set_controller_button(
        self,
        side: Any,
        button: Any,
        pressed: Any,
        hold_ms: Any,
        value: Any = 1.0,
    ) -> tuple[bool, str | None]:
        normalized_side = str(side or "").strip().lower()
        normalized_button = str(button or "").strip().lower()
        if normalized_side not in {"left", "right"}:
            return False, "side must be left or right"
        if normalized_button not in {"trigger", "grip", "menu", "a", "b"}:
            return False, "unsupported controller button"
        if not isinstance(pressed, bool):
            return False, "pressed must be a boolean"
        try:
            normalized_value = _controller_value(value, "value")
            normalized_hold = _controller_hold_ms(
                hold_ms,
                self.config.vrchat_osc.input_pulse_ms,
                self.config.input.max_hold_ms,
            )
        except ValueError as exc:
            return False, str(exc)
        if self.config.input.primary == "anyadance" and self.scheduler is not None:
            result = self.scheduler.submit(
                "input_button",
                {
                    "side": normalized_side,
                    "button": normalized_button,
                    "pressed": pressed,
                    "value": normalized_value if pressed else 0.0,
                    "hold_ms": min(normalized_hold, self.config.input.max_hold_ms),
                },
            )
            if result.get("accepted") or not self.config.input.osc_fallback:
                return bool(result.get("accepted")), result.get("reason")
        if not self.config.input.osc_fallback or self.osc is None:
            return False, "AnyaDance scheduler is not initialized"
        osc_action = {"grip": "grab", "trigger": "use"}.get(normalized_button)
        if osc_action is None:
            return False, "VRChat OSC fallback does not expose this Index button"
        return self.osc.pulse_input(
            osc_action if pressed else "drop",
            normalized_side,
            min(normalized_hold, _OSC_HOLD_MAX_MS),
        )

    def release_controller_inputs(self, side: Any = "all") -> tuple[bool, str | None]:
        normalized_side = str(side or "all").strip().lower()
        if normalized_side not in {"left", "right", "all"}:
            return False, "side must be left, right, or all"
        direct_ok = False
        # 立刻作废任何正在进行的 150 ms 静止起步/转身预热，保证急停永远是 0 ms 最高优先级。
        self._clear_ardy_vel_drive_state(stop_osc=False)
        self._locomotion_prewarm = None
        self._locomotion_cmd_started_mono = 0.0
        self._locomotion_cmd_duration_ms = 0.0
        self._turn_prewarm = None
        self._nav_turn_rate_rps = 0.0
        self._nav_turn_last_mono = 0.0
        self._nav_turn_wait_since = 0.0
        self._nav_turn_zero_omega_since = 0.0
        self._nav_curve_yaw_rps = 0.0
        self._nav_curve_last_mono = 0.0
        self._locomotion_stop_event.set()
        wake = getattr(self.navmesh, "wake_prewarm", None)
        if wake is not None:
            wake()
        direct_reason: str | None = None
        if self.scheduler is not None:
            result = self.scheduler.submit("input_release", {"side": normalized_side})
            direct_ok = bool(result.get("accepted"))
            direct_reason = result.get("reason")
        if direct_ok or not self.config.input.osc_fallback:
            return direct_ok, direct_reason
        if self.osc is not None:
            osc_ok, osc_reason = self.osc.stop_all_axes()
            return osc_ok, osc_reason
        return False, direct_reason or "AnyaDance scheduler is not initialized"

    def send_osc_batch(self, commands: Any) -> dict[str, Any]:
        """应用一批有界的低延迟 OSC 命令。

        批次内轴命令采用最新值优先。如果某条命令失败且此前已经修改过轴，
        则在返回错误前释放所有移动轴。
        """
        if not isinstance(commands, list) or not commands:
            return {"accepted": False, "results": [], "reason": "commands must be a non-empty array"}
        if len(commands) > 8:
            return {"accepted": False, "results": [], "reason": "commands must contain at most 8 items"}
        results: list[dict[str, Any]] = []
        axis_touched = False
        for index, command in enumerate(commands):
            if not isinstance(command, Mapping):
                reason = f"commands[{index}] must be an object"
                if axis_touched:
                    self.stop_movement()
                return {"accepted": False, "results": results, "reason": reason}
            kind = str(command.get("kind") or "").strip().lower()
            if kind == "locomotion":
                result = self.set_locomotion(
                    command.get("vertical", 0),
                    command.get("horizontal", 0),
                    command.get("duration_ms", 1000),
                )
                axis_touched = True
            elif kind == "turn":
                result = self.set_turn(
                    command.get("horizontal"),
                    command.get("duration_ms", 500),
                    source="batch:turn",
                )
                axis_touched = True
            elif kind == "stop_movement":
                result = self.stop_movement()
                axis_touched = True
            elif kind == "parameter":
                result = self.send_avatar_parameter(command.get("name", ""), command.get("value"))
            elif kind == "input":
                result = self.pulse_input(
                    command.get("action", ""),
                    command.get("side", ""),
                    command.get("hold_ms", 100),
                )
            elif kind == "chatbox":
                result = self.send_chatbox(
                    command.get("text", ""),
                    command.get("immediate", True),
                )
            else:
                result = (False, f"unknown batch command kind: {kind or '<empty>'}")
            accepted, reason = result
            results.append({"index": index, "kind": kind, "accepted": accepted, "reason": reason})
            if not accepted:
                if axis_touched:
                    self.stop_movement()
                return {
                    "accepted": False,
                    "results": results,
                    "failed_index": index,
                    "reason": reason or "batch command failed",
                }
        return {"accepted": True, "results": results, "reason": None}

    def send_chatbox(self, text: Any, immediate: Any) -> tuple[bool, str | None]:
        if not isinstance(text, str):
            return False, "text must be a string"
        if not isinstance(immediate, bool):
            return False, "immediate must be a boolean"
        message = text.replace("\x00", "").strip()
        if not message or len(message) > 144:
            return False, "text must be between 1 and 144 characters"
        if self.osc is None:
            return False, "VRChat OSC bridge is not initialized"
        return self.osc.send_chatbox(message, immediate=immediate)

    def cancel_inputs(self) -> None:
        if self.osc:
            self.osc.cancel_scheduled_inputs(release=True)

    def list_clips(self) -> dict[str, Any]:
        """目录清单走 catalog()：只 stat 文件、复用已缓存的摘要，不解析任何片。

        这条路径唯一的消费者是每秒刷新一次的调试面板（``/clips/list`` ←
        ``RemoteClipLibrary.catalog()``）。``ClipLibrary.list()`` 会 ``load()``
        目录里的每一个片，而常驻缓存只有 2 个槽位，于是每次刷新都把整个目录
        重新解析一遍——20 个 10 秒片实测 2.5 s，面板刷新间隔才 1 s。

        返回结构与 ``list()`` 完全一致；差别只在没被解析过的片的
        ``duration_s``/``frame_count`` 为 null 且 ``indexed=false``，面板已经按
        「待首次解析」渲染这种状态。

        代价说明：损坏的片在第一次被解析之前会落在 ``clips``（``indexed=false``）
        而不是 ``invalid_clips``——判断 JSON 坏没坏必须读文件，而不读文件正是这里
        提速的全部来源。一旦有任何路径 ``load()`` 过它，错误会进摘要缓存，之后
        每次 catalog() 都照常报进 ``invalid_clips``。把它显示成「还没解析」而不是
        「有效」，是诚实的降级；为此每秒重读整个目录不值得。
        """
        return self.clip_library.catalog()

    def _ardy_motion_context(self) -> MotionContext:
        """汇总实时 OSC 速度、指令前瞻与调度器转向状态，驱动 ARDY 步态与分层 HMD 稳像。"""
        v_fwd = 0.0
        v_right = 0.0
        yaw_rate = 0.0
        cmd_fwd = 0.0
        cmd_right = 0.0
        cmd_yaw = 0.0
        has_cmd_move = False
        walk_pre_stopping = False
        intent_active = False
        unified_turning = False
        turn_remaining_deg: float | None = None
        sent_mv_axis = 0.0
        sent_mh_axis = 0.0
        vel_drive_pushing_s = 0.0
        now_mono = time.monotonic()

        # 0) ARDY 根速度闭环驱动期间，优先从上层 _locomotion_intent 或统一导航快照读取期望速度。
        with self._vel_drive_lock:
            intent = self._locomotion_intent
            unified_snap = (
                self._unified_nav_snapshot
                if (
                    getattr(self, "_locomotion_controller", None) is not None
                    and self._locomotion_controller.mode == "unified"
                )
                else None
            )
            expression_active = self._expression_generation is not None
            # 已到期但尚未被驱动线程回收的意图，也仍然拥有上一拍的摇杆输出。
            motion = intent or self._locomotion_decel_tail
            drive_owns_axes = motion is not None or expression_active or unified_snap is not None
            sent_mv_axis, sent_mh_axis = self._vel_drive_last_axes
            if self._vel_drive_nonzero_since > 0.0:
                vel_drive_pushing_s = max(0.0, now_mono - self._vel_drive_nonzero_since)
            if unified_snap is not None and unified_snap.is_unified_nav():
                now_p = time.perf_counter()
                if not unified_snap.is_expired(now_p):
                    ctrl_turning = bool(self._locomotion_controller.turn_monitor.active)
                    recovery_yaw = unified_snap.recovery_turn_rate_rps()
                    if unified_snap.in_goal_tol or unified_snap.state in (
                        "arriving", "arrived", "frontier_reached", "explore_done",
                    ):
                        has_cmd_move = False
                        cmd_fwd = 0.0
                        cmd_right = 0.0
                    elif recovery_yaw or unified_snap.turning_in_place or unified_snap.state == "turning" or ctrl_turning:
                        has_cmd_move = False
                        cmd_fwd = 0.0
                        cmd_right = 0.0
                        unified_turning = True
                        if (
                            unified_snap.lookahead_err_rad is not None
                            and math.isfinite(unified_snap.lookahead_err_rad)
                            and (
                                not recovery_yaw
                                or (
                                    unified_snap.reason == "local_obstacle_turn"
                                    and (float(unified_snap.lookahead_err_rad) * float(recovery_yaw)) > 0.0
                                )
                            )
                        ):
                            turn_remaining_deg = abs(math.degrees(float(unified_snap.lookahead_err_rad)))
                        if recovery_yaw:
                            cmd_yaw = recovery_yaw
                        elif abs(unified_snap.requested_turn_rate_rps) >= 0.30:
                            cmd_yaw = float(unified_snap.requested_turn_rate_rps)
                        elif (
                            unified_snap.lookahead_err_rad is not None
                            and abs(unified_snap.lookahead_err_rad) > math.radians(22.0)
                        ):
                            cmd_yaw = math.copysign(1.0, float(unified_snap.lookahead_err_rad))
                    elif (
                        unified_snap.can_translate()
                        and not self._locomotion_controller.translation_clamped_zero
                        and (
                            unified_snap.path_waypoints_usable
                            or unified_snap.short_step_allowed
                            or (unified_snap.effective_remaining_m() is None or unified_snap.effective_remaining_m() > 0.65)
                        )
                    ):
                        intent_active = True
                        rec_spd = (
                            self._locomotion_controller._last_decision.recommended_cruise_speed_mps
                            if self._locomotion_controller._last_decision is not None
                            else None
                        )
                        des_spd = float(unified_snap.desired_speed_mps)
                        if rec_spd is not None and rec_spd > 0.25:
                            des_spd = min(des_spd, float(rec_spd))
                        # 只要统一导航授权平移（can_translate=True），就确保给 ARDY 喂 >=0.45 m/s 的起步步速，
                        # 防止 avoid_slow 将 desired_speed_mps 压至 <0.25 m/s 导致 ARDY 持续生成 idle、
                        # 控制器死等 awaiting_walk_start；实际摇杆位移仍受 LocomotionController 净空/停距严格限幅。
                        des_spd = max(0.45, des_spd)
                        cmd_fwd = max(0.0, des_spd)
                        has_cmd_move = cmd_fwd > 0.02
            elif intent is not None and (intent.awaiting_walk_start or now_mono < intent.expires_at):
                intent_active = True
                intent_rem_ms = (
                    intent.duration_ms
                    if intent.awaiting_walk_start
                    else max(0.0, (intent.expires_at - now_mono) * 1000.0)
                )
                walk_pre_stopping = (
                    (not intent.awaiting_walk_start)
                    and intent.duration_ms >= 700.0
                    and 0.0 < intent_rem_ms <= self._ardy_walk_pre_stop_lead_ms
                )
                if not walk_pre_stopping:
                    cmd_fwd = vrc_axis_to_speed_mps(intent.vertical, self._vrc_fwd_max_mps)
                    cmd_right = vrc_axis_to_speed_mps(intent.horizontal, self._vrc_right_max_mps)
                    has_cmd_move = (abs(cmd_fwd) > 0.02 or abs(cmd_right) > 0.02)

        osc = self.osc
        if osc is not None:
            # 1) 0 ms 指令前瞻：未走根速度意图通道时（或读取 look_horizontal），从 OSC 活跃轴获取目标移速。
            try:
                osc_snap = osc.snapshot(include_parameters=False)
            except Exception:
                osc_snap = None
            active_axes = osc_snap.get("active_axes") if isinstance(osc_snap, Mapping) else None
            max_move_rem_ms = 0.0
            raw_mv_val = sent_mv_axis if intent_active else 0.0
            raw_mh_val = sent_mh_axis if intent_active else 0.0
            if isinstance(active_axes, Mapping):
                mv = active_axes.get("move_vertical")
                mh = active_axes.get("move_horizontal")
                lh = active_axes.get("look_horizontal")
                # 仅直发模式从摇杆推断移动。减速时依旧推杆，但不能由此生成新的走路动作。
                if not drive_owns_axes:
                    if isinstance(mv, Mapping):
                        mv_rem = float(mv.get("remaining_ms") or 0.0)
                        val = float(mv.get("value") or 0.0)
                        if mv_rem > 0.0 and abs(val) >= 0.08:
                            raw_mv_val = val
                            cmd_fwd = vrc_axis_to_speed_mps(val, self._vrc_fwd_max_mps)
                            has_cmd_move = True
                            max_move_rem_ms = max(max_move_rem_ms, mv_rem)
                    if isinstance(mh, Mapping):
                        mh_rem = float(mh.get("remaining_ms") or 0.0)
                        val = float(mh.get("value") or 0.0)
                        if mh_rem > 0.0 and abs(val) >= 0.08:
                            raw_mh_val = val
                            cmd_right = vrc_axis_to_speed_mps(val, self._vrc_right_max_mps)
                            has_cmd_move = True
                            max_move_rem_ms = max(max_move_rem_ms, mh_rem)
                if isinstance(lh, Mapping) and float(lh.get("remaining_ms") or 0.0) > 0.0:
                    val = float(lh.get("value") or 0.0)
                    if abs(val) >= 0.08:
                        cmd_yaw = -val * 1.5

            # 非意图直发模式下的定时行走预停提前量（duration_ms >= 700 且剩余 <= 320 ms）。
            if not intent_active:
                walk_pre_stopping = (
                    has_cmd_move
                    and self._locomotion_cmd_duration_ms >= 700.0
                    and 0.0 < max_move_rem_ms <= self._ardy_walk_pre_stop_lead_ms
                )
                if walk_pre_stopping:
                    cmd_fwd = 0.0
                    cmd_right = 0.0
                    has_cmd_move = False

            # 静止起步预热前瞻（非根速度闭环兜底路径使用）。
            prewarm = self._locomotion_prewarm
            if not has_cmd_move and not walk_pre_stopping and prewarm is not None:
                pre_fwd, pre_right, pre_exp = prewarm
                if now_mono < pre_exp:
                    cmd_fwd = pre_fwd
                    cmd_right = pre_right
                    has_cmd_move = True
                else:
                    self._locomotion_prewarm = None

            # 2) 收紧到 350 ms 的实测 OSC 速度反馈（避免停止后沿用 2 秒过期速度原地踏步）；
            #    显式调用 stop_movement 后 450 ms 内、定时行走预停窗内、或软停减速尾迹运行期间忽略残留速度，
            #    防止软停尾迹推杆产生的 VRChat VelocityZ 反向喂回 ARDY 导致停不下来。
            recently_stopped = (
                not has_cmd_move
                and (
                    walk_pre_stopping
                    or drive_owns_axes
                    or (
                        self._last_locomotion_stop_mono > 0.0
                        and (now_mono - self._last_locomotion_stop_mono) < 0.45
                    )
                )
            )
            fb = None
            if not recently_stopped:
                try:
                    fb = osc.motion_feedback(max_age_ms=350)
                except TypeError:
                    try:
                        fb = osc.motion_feedback()
                    except Exception:
                        fb = None
                except Exception:
                    fb = None
            fb_available = bool(isinstance(fb, Mapping) and fb.get("available"))
            if fb_available:
                vz = fb.get("velocity_z")
                vx = fb.get("velocity_x")
                if isinstance(vz, (int, float)) and math.isfinite(float(vz)):
                    v_fwd = float(vz)
                if isinstance(vx, (int, float)) and math.isfinite(float(vx)):
                    v_right = float(vx)
                # 注意：绝不把 VRChat OSC 回传的 AngularY 喂给 yaw_rate！
                # 实测 FBT 模式下 VRChat 的 AngularY 单位为度/秒且会回声 ARDY 自身骨盆/头部微摆
                # （站立静止时就能飙到 -24.0），直接当 rad/s 喂入会导致无故锁进 turning 并触发 6 rad/s 甩臂。
                # PC-VR 虚拟 HMD 模式下所有真实转向均由 cmd_yaw / _turn_prewarm / scheduler.heading 权威驱动。

                # 仅在连续推杆 >= 0.40 s 且速度进入平稳巡航平台（非起步加速坡、非撞墙卡死）时，
                # 按实测死区 0.10 反推满轴世界移速并慢速 EMA 校准，自动适配任意世界移速。
                if has_cmd_move:
                    if self._locomotion_cmd_started_mono <= 0.0:
                        self._locomotion_cmd_started_mono = now_mono
                else:
                    self._locomotion_cmd_started_mono = 0.0
                cal_elapsed = (
                    vel_drive_pushing_s
                    if intent_active
                    else (
                        (now_mono - self._locomotion_cmd_started_mono)
                        if self._locomotion_cmd_started_mono > 0.0
                        else 0.0
                    )
                )
                if (
                    cal_elapsed >= 0.40
                    and abs(raw_mv_val) >= 0.30
                    and abs(v_fwd) >= 0.60
                    and (raw_mv_val * v_fwd > 0.0)
                    and abs(v_fwd - self._prev_osc_vfwd) < 0.20
                ):
                    eff_v = (abs(raw_mv_val) - _VRC_AXIS_DEADZONE) / (1.0 - _VRC_AXIS_DEADZONE)
                    est_max_fwd = max(1.5, min(8.0, abs(v_fwd) / max(0.05, eff_v)))
                    self._vrc_fwd_max_mps = 0.92 * self._vrc_fwd_max_mps + 0.08 * est_max_fwd
                    if not intent_active:
                        cmd_fwd = vrc_axis_to_speed_mps(raw_mv_val, self._vrc_fwd_max_mps)
                if (
                    cal_elapsed >= 0.40
                    and abs(raw_mh_val) >= 0.30
                    and abs(v_right) >= 0.50
                    and (raw_mh_val * v_right > 0.0)
                    and abs(v_right - self._prev_osc_vright) < 0.20
                ):
                    eff_h = (abs(raw_mh_val) - _VRC_AXIS_DEADZONE) / (1.0 - _VRC_AXIS_DEADZONE)
                    est_max_right = max(1.2, min(6.0, abs(v_right) / max(0.05, eff_h)))
                    self._vrc_right_max_mps = 0.92 * self._vrc_right_max_mps + 0.08 * est_max_right
                    if not intent_active:
                        cmd_right = vrc_axis_to_speed_mps(raw_mh_val, self._vrc_right_max_mps)
                self._prev_osc_vfwd = v_fwd
                self._prev_osc_vright = v_right

            # 期望移速前瞻：
            # - 根速度闭环驱动期间直接喂上层 _locomotion_intent 期望速度（撞墙持续 >= 0.45 s 且实测 < 0.12 m/s 除外）；
            # - 直发 OSC 模式下在起步前未收到首包或处于前 150 ms 加速坡时用校准巡航速兜底。
            cmd_speed = math.hypot(cmd_fwd, cmd_right)
            meas_speed = math.hypot(v_fwd, v_right)
            wall_blocked = bool(
                intent_active
                and fb_available
                and vel_drive_pushing_s >= 0.45
                and (abs(sent_mv_axis) >= 0.25 or abs(sent_mh_axis) >= 0.25)
                and meas_speed < 0.12
            )
            if has_cmd_move and not wall_blocked:
                if intent_active or meas_speed < 0.25 or (cmd_speed >= 0.60 and meas_speed < cmd_speed * 0.55):
                    v_fwd = cmd_fwd
                    v_right = cmd_right
            if abs(yaw_rate) < 0.05 and abs(cmd_yaw) >= 0.08:
                yaw_rate = cmd_yaw
        else:
            if has_cmd_move:
                v_fwd = cmd_fwd
                v_right = cmd_right
            if abs(yaw_rate) < 0.05 and abs(cmd_yaw) >= 0.08:
                yaw_rate = cmd_yaw

        turn_prewarm_active = False
        t_pre = self._turn_prewarm
        if t_pre is not None:
            if time.monotonic() < t_pre[1]:
                turn_prewarm_active = True
                if abs(yaw_rate) < 0.05:
                    yaw_rate = t_pre[0]
            else:
                self._turn_prewarm = None

        nav_turn_active = bool(unified_turning)
        if (
            not nav_turn_active
            and not has_cmd_move
            and abs(yaw_rate) < 0.05
            and (now_mono - float(getattr(self, "_nav_turn_last_mono", 0.0) or 0.0)) <= 0.25
            and abs(float(getattr(self, "_nav_turn_rate_rps", 0.0) or 0.0)) >= 0.30
        ):
            yaw_rate = float(self._nav_turn_rate_rps)
            nav_turn_active = True
        elif (
            has_cmd_move
            and abs(yaw_rate) < 0.05
            and (now_mono - float(getattr(self, "_nav_curve_last_mono", 0.0) or 0.0)) <= 0.22
            and abs(float(getattr(self, "_nav_curve_yaw_rps", 0.0) or 0.0)) >= 0.12
        ):
            yaw_rate = float(self._nav_curve_yaw_rps)

        heading = self._scheduler_heading(self.scheduler)
        if isinstance(heading, Mapping) and heading.get("turning"):
            cur_deg = float(heading.get("yaw_deg") or 0.0)
            tgt_deg = float(heading.get("target_yaw_deg") or 0.0)
            diff = ((tgt_deg - cur_deg + 180.0) % 360.0) - 180.0
            turn_spd_dps = float(heading.get("turn_speed_dps") or self._ardy_standing_turn_speed_dps)
            # 原地转身预停提前量：接近目标角进入末段平滑减速区（95°/s 时约剩 22.8°，对应 ~0.38 s 减速收尾）时，
            # 提前把 yaw_rate 归零（同时屏蔽残留 AngularY 反馈），让 ARDY 提前算出收势 idle 段并在停转瞬间落地。
            pre_stop_deg = min(24.0, max(10.0, turn_spd_dps * self._ardy_turn_pre_stop_lead_s))
            if not has_cmd_move and not turn_prewarm_active and not nav_turn_active and abs(diff) <= pre_stop_deg:
                yaw_rate = 0.0
            elif not has_cmd_move and abs(yaw_rate) < 0.05 and abs(diff) > 3.0:
                # 仅原地转身时兜底读取调度器转速；直走期间绝不把上一段转身的残余角速度漏进 walking 步态。
                yaw_rate = math.copysign(min(1.65, max(0.80, math.radians(turn_spd_dps))), diff)
        speed = math.hypot(v_fwd, v_right)
        if speed >= 0.25:
            nav_mode = "walking"
        elif abs(yaw_rate) >= 0.30:
            nav_mode = "turning"
        else:
            nav_mode = "idle"
        mood_tag = ""
        exec_obj = getattr(self, "executive", None)
        drives_obj = getattr(exec_obj, "drives", None) if exec_obj is not None else None
        if drives_obj is not None:
            try:
                mood_tag = str(drives_obj.snapshot().get("mood") or "")
            except Exception:
                mood_tag = ""
        is_nav_motion = bool((motion and motion.navigation) or (unified_snap is not None and unified_snap.is_unified_nav()))
        path_target: dict[str, Any] | None = None
        if is_nav_motion and nav_mode == "walking":
            nav_obj = getattr(self, "navmesh", None)
            pt_fn = getattr(nav_obj, "ardy_path_target", None) if nav_obj is not None else None
            if callable(pt_fn):
                try:
                    path_target = pt_fn(cruise_speed_mps=max(0.75, speed))
                except Exception:
                    path_target = None
            eff_nav_snap = unified_snap
            if eff_nav_snap is None and nav_obj is not None:
                snap_fn = getattr(nav_obj, "locomotion_snapshot", None)
                if callable(snap_fn):
                    try:
                        cand_snap = snap_fn()
                        if cand_snap is not None and cand_snap.is_unified_nav() and not cand_snap.is_expired(time.perf_counter()):
                            eff_nav_snap = cand_snap
                    except Exception:
                        eff_nav_snap = None
            if path_target is None and eff_nav_snap is not None:
                dist_s = (
                    eff_nav_snap.direct_goal_dist_m
                    if eff_nav_snap.direct_goal_dist_m is not None
                    else eff_nav_snap.effective_remaining_m()
                )
                in_short_zone = bool(
                    dist_s is not None
                    and eff_nav_snap.goal_tol_m < dist_s <= 0.65
                    and not eff_nav_snap.path_waypoints_usable
                )
                if eff_nav_snap.short_step_allowed and eff_nav_snap.goal_local is not None:
                    # 0.325 m 避障后安全短步：构建受终点停距约束的短步目标，禁止退回无终点巡航！
                    rem_s = float(dist_s if dist_s is not None else math.hypot(*eff_nav_snap.goal_local))
                    path_target = {
                        "goal_id": int(eff_nav_snap.goal_id),
                        "path_id": int(eff_nav_snap.path_id),
                        "points_local": ((0.0, 0.0), eff_nav_snap.goal_local),
                        "goal_local": eff_nav_snap.goal_local,
                        "goal_xy_m": eff_nav_snap.goal_xy_m,
                        "remaining_m": rem_s,
                        "reaches_goal": True,
                        "lookahead_err_rad": float(eff_nav_snap.lookahead_err_rad or 0.0),
                        "turning_in_place": False,
                        "cruise_speed_mps": min(0.85, max(0.45, speed)),
                        "clearance_m": eff_nav_snap.clearance_m,
                        "avoid_bias_ema": eff_nav_snap.avoid_bias_ema,
                        "short_step": True,
                    }
                elif in_short_zone and eff_nav_snap.path_waypoints_block_reason in ("avoid_bias_high", "local_avoid_override"):
                    # 未通过短路径校验时保持原地静止，严禁在旧版/影子模式下退回无终点巡航步态
                    nav_mode = "idle"
                    v_fwd = 0.0
                    v_right = 0.0
            if path_target is not None and unified_snap is not None:
                with self._vel_drive_lock:
                    vel_sc, yaw_sc = self._locomotion_controller.approved_branch_scales()
                path_target = dict(path_target)
                path_target["approved_vel_scale"] = vel_sc
                path_target["approved_yaw_scale"] = yaw_sc
        elif (
            is_nav_motion
            and nav_mode == "turning"
            and unified_snap is not None
            and not unified_snap.near_obstacle
            and not unified_snap.steep_drop
            and not unified_snap.in_goal_tol
            and len(unified_snap.points_local) >= 2
            and (unified_snap.effective_remaining_m() or 0.0) >= 0.35
        ):
            # 原地转向快对正时提供前方局部路径给 ARDY 做转完起走投机预取（0 ms 接起步）。
            path_target = {
                "goal_id": int(unified_snap.goal_id),
                "path_id": int(unified_snap.path_id),
                "points_local": tuple(unified_snap.points_local),
                "goal_local": unified_snap.goal_local,
                "goal_xy_m": unified_snap.goal_xy_m,
                "remaining_m": float(unified_snap.effective_remaining_m() or 0.0),
                "reaches_goal": bool(unified_snap.goal_local is not None),
                "lookahead_err_rad": float(unified_snap.lookahead_err_rad or 0.0),
                "turning_in_place": True,
                "cruise_speed_mps": max(0.75, float(unified_snap.desired_speed_mps or 1.2)),
                "clearance_m": unified_snap.clearance_m,
                "avoid_bias_ema": float(unified_snap.avoid_bias_ema),
            }
        recenter_xz = (0.0, 0.0)
        recenter_pivot = (0.0, 0.0)
        diag_fn = getattr(self.scheduler, "offset_diagnostics", None)
        if callable(diag_fn):
            try:
                diag = diag_fn()
                r = diag.get("recenter_local_xz") if isinstance(diag, Mapping) else None
                p = diag.get("pivot_local_xz") if isinstance(diag, Mapping) else None
                if isinstance(r, (list, tuple)) and len(r) >= 2:
                    recenter_xz = (float(r[0]), float(r[1]))
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    recenter_pivot = (float(p[0]), float(p[1]))
            except Exception:
                pass
        return MotionContext(
            v_fwd_mps=v_fwd,
            v_right_mps=v_right,
            yaw_rate_rps=yaw_rate,
            nav_mode=nav_mode,
            mood=mood_tag,
            navigation=is_nav_motion,
            path_target=path_target,
            recenter_offset_local_xz=recenter_xz,
            recenter_pivot_local_xz=recenter_pivot,
            turn_remaining_deg=(turn_remaining_deg if nav_mode == "turning" else None),
        )

    def _record_ardy_prompt_event(
        self,
        *,
        source: str,
        raw_prompt: str | None,
        prompt: str | None,
        accepted: bool,
        reason: str | None = None,
        duration_s: float | None = None,
        replace_recent_api: bool = False,
    ) -> None:
        lock = getattr(self, "_ardy_prompt_history_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._ardy_prompt_history_lock = lock
        history = getattr(self, "_ardy_prompt_history", None)
        if history is None:
            history = deque(maxlen=12)
            self._ardy_prompt_history = history
        now_unix = round(time.time(), 3)
        entry = {
            "at_unix": now_unix,
            "source": str(source or "api"),
            "raw_prompt": raw_prompt,
            "prompt": prompt,
            "accepted": bool(accepted),
            "reason": reason or ("ok" if accepted else "rejected"),
            "duration_s": round(float(duration_s), 2) if isinstance(duration_s, (int, float)) else None,
        }
        with lock:
            if (
                replace_recent_api
                and history
                and history[-1].get("source") == "api"
                and history[-1].get("prompt") == prompt
                and abs(now_unix - float(history[-1].get("at_unix") or 0.0)) <= 0.5
            ):
                history[-1] = entry
            else:
                history.append(entry)
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.info(
                "ARDY prompt [%s] accepted=%s raw=%r effective=%r reason=%s",
                entry["source"],
                entry["accepted"],
                raw_prompt,
                prompt,
                entry["reason"],
            )

    def _ardy_recent_prompts_snapshot(self) -> list[dict[str, Any]]:
        lock = getattr(self, "_ardy_prompt_history_lock", None)
        history = getattr(self, "_ardy_prompt_history", None)
        if history is None:
            return []
        if lock is None:
            return list(history)
        with lock:
            return list(history)

    def ardy_status(self) -> dict[str, Any]:
        bridge = self.ardy
        if bridge is None:
            return {
                "enabled": False,
                "state": "disabled",
                "service_url": self.config.ardy.service_url,
                "service_ready": False,
                "recent_prompts": self._ardy_recent_prompts_snapshot(),
            }
        snap = bridge.snapshot()
        snap["recent_prompts"] = self._ardy_recent_prompts_snapshot()
        with self._vel_drive_lock:
            intent = self._locomotion_intent
            snap["vel_drive"] = {
                "enabled": bool(self._ardy_vel_drive_enabled),
                "active": bool(self._ardy_vel_drive_active()),
                "intent_active": intent is not None,
                "expression_active": self._expression_generation is not None,
                "expression_block": self._expression_block,
                "awaiting_walk_start": bool(intent.awaiting_walk_start) if intent is not None else False,
                "decel_tail_active": self._locomotion_decel_tail is not None,
                "lead_ms": int(round(_ARDY_VEL_DRIVE_LEAD_S * 1000.0)),
                "last_ardy_v_fwd_mps": round(float(self._vel_drive_last_ardy_vel[0]), 3),
                "last_ardy_v_right_mps": round(float(self._vel_drive_last_ardy_vel[1]), 3),
                "last_axis_vertical": round(float(self._vel_drive_last_axes[0]), 4),
                "last_axis_horizontal": round(float(self._vel_drive_last_axes[1]), 4),
                "vrc_fwd_max_mps": round(float(self._vrc_fwd_max_mps), 3),
                "vrc_right_max_mps": round(float(self._vrc_right_max_mps), 3),
            }
        return snap

    def ardy_set_enabled(self, enabled: bool) -> dict[str, Any]:
        bridge = self.ardy
        if bridge is None:
            return {"ok": False, "reason": "ardy_not_initialized", "ardy": self.ardy_status()}
        if enabled:
            bridge.start()
            if self._started:
                self._start_ardy_vel_drive_thread()
        else:
            self._clear_ardy_vel_drive_state(stop_osc=True)
        bridge.set_enabled(bool(enabled))
        return {"ok": True, "ardy": self.ardy_status()}

    def ardy_set_living_idle(self, enabled: bool) -> dict[str, Any]:
        bridge = self.ardy
        if bridge is None:
            return {"ok": False, "reason": "ardy_not_initialized", "ardy": self.ardy_status()}
        bridge.set_living_idle(bool(enabled))
        return {"ok": True, "ardy": self.ardy_status()}

    def _release_expression_axes_locked(self) -> None:
        """只撤销表演占用的轴，不能影响独立导航和减速尾段。"""
        self._expression_block = None
        if self._expression_generation is None:
            return
        self._expression_generation = None
        if self._locomotion_intent is not None or self._locomotion_decel_tail is not None:
            return
        if self._vel_drive_last_axes != (0.0, 0.0) and self.osc is not None:
            self.osc.stop_axes(("move_vertical", "move_horizontal"))
        self._vel_drive_last_axes = (0.0, 0.0)
        self._vel_drive_last_ardy_vel = (0.0, 0.0)
        self._vel_drive_nonzero_since = 0.0

    def ardy_set_prompt(
        self,
        prompt: str | None,
        *,
        duration_s: float = 4.0,
        immediate: bool = True,
    ) -> dict[str, Any]:
        bridge = self.ardy
        if bridge is None:
            self._record_ardy_prompt_event(
                source="api",
                raw_prompt=prompt,
                prompt=prompt,
                accepted=False,
                reason="ardy_not_initialized",
                duration_s=duration_s,
            )
            return {"ok": False, "accepted": False, "reason": "ardy_not_initialized"}
        if prompt is None or not str(prompt).strip():
            with self._vel_drive_lock:
                self._release_expression_axes_locked()
                res = bridge.clear_prompt()
            self._record_ardy_prompt_event(
                source="api",
                raw_prompt=None,
                prompt=None,
                accepted=True,
                reason="cleared",
            )
            return {"ok": True, **res}
        clean_prompt = str(prompt).strip()
        try:
            # 仅给已武装、空闲时新接收的显式动作授权，随机待机和旧队列不能借用。
            stop_gen = self._locomotion_stop_gen
            allow = (isinstance(bridge, ArdyMotionBridge)
                     and self._ardy_vel_drive_active() and self._navmesh_drive_block() is None
                     and self.navmesh.running and self.navmesh.drive_enabled
                     and self._locomotion_intent is None and self._locomotion_decel_tail is None)
            with self._vel_drive_lock:
                allow = allow and stop_gen == self._locomotion_stop_gen
                res = bridge.set_prompt(clean_prompt, duration_s=float(duration_s), immediate=bool(immediate),
                                        **({"allow_travel": True} if allow else {}))
                if stop_gen == self._locomotion_stop_gen and res.get("accepted"):
                    self._release_expression_axes_locked()
                    self._expression_generation = res.get("travel_generation") if allow else None
                    self._vel_drive_wakeup.set()
        except ValueError as exc:
            self._record_ardy_prompt_event(
                source="api",
                raw_prompt=clean_prompt,
                prompt=clean_prompt,
                accepted=False,
                reason=str(exc),
                duration_s=duration_s,
            )
            return {"ok": False, "accepted": False, "reason": str(exc)}
        self._record_ardy_prompt_event(
            source="api",
            raw_prompt=clean_prompt,
            prompt=res.get("prompt") or clean_prompt,
            accepted=bool(res.get("accepted", True)),
            reason=res.get("reason") or "ok",
            duration_s=res.get("duration_s", duration_s),
        )
        return {"ok": True, **res}

    def ardy_reset(self) -> dict[str, Any]:
        bridge = self.ardy
        if bridge is None:
            return {"ok": False, "reason": "ardy_not_initialized"}
        with self._vel_drive_lock:
            self._release_expression_axes_locked()
            return {"ok": True, **bridge.reset()}

    def semantic_express(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """在后端选择 VMD，然后提交生成的动作；若提供英文 motion_prompt 且 ARDY 在线则优先交由 ARDY 生成。"""
        raw_motion_prompt = str(params.get("motion_prompt") or "").strip()
        motion_prompt = raw_motion_prompt
        is_inline_tag = str(params.get("source") or "").strip().lower() == "inline_motion_tag"
        if is_inline_tag:
            with self._vel_drive_lock:
                locomotion_busy = (
                    self._locomotion_intent is not None
                    or self._locomotion_decel_tail is not None
                )
            if not locomotion_busy:
                try:
                    ctx = self._ardy_motion_context()
                    if ctx.nav_mode in ("walking", "turning"):
                        locomotion_busy = True
                except Exception:
                    pass
            if locomotion_busy:
                self._record_ardy_prompt_event(
                    source="inline_motion_tag",
                    raw_prompt=raw_motion_prompt,
                    prompt=None,
                    accepted=False,
                    reason="yielded_to_locomotion",
                )
                return {
                    "accepted": False,
                    "source": "inline_motion_tag",
                    "reason": "yielded_to_locomotion",
                    "motion_prompt": raw_motion_prompt,
                }
            sanitized, skip_reason = sanitize_inline_motion_prompt(raw_motion_prompt)
            if sanitized is None:
                self._record_ardy_prompt_event(
                    source="inline_motion_tag",
                    raw_prompt=raw_motion_prompt,
                    prompt=None,
                    accepted=False,
                    reason=skip_reason or "facial_only_prompt",
                )
                return {
                    "accepted": False,
                    "source": "inline_motion_tag",
                    "reason": skip_reason or "facial_only_prompt",
                    "motion_prompt": raw_motion_prompt,
                }
            motion_prompt = sanitized
        if motion_prompt:
            bridge = self.ardy
            if bridge is not None:
                snap = bridge.snapshot()
                if snap.get("enabled") and snap.get("service_ready"):
                    dur_s_raw = params.get("duration_s")
                    dur_ms = params.get("duration_ms")
                    if isinstance(dur_s_raw, (int, float)) and not isinstance(dur_s_raw, bool) and dur_s_raw > 0:
                        dur_s = float(dur_s_raw)
                    elif isinstance(dur_ms, (int, float)) and not isinstance(dur_ms, bool) and dur_ms > 0:
                        dur_s = float(dur_ms) / 1000.0
                    else:
                        dur_s = 4.0
                    res = self.ardy_set_prompt(motion_prompt, duration_s=dur_s, immediate=True)
                    if res.get("accepted"):
                        self._record_ardy_prompt_event(
                            source="inline_motion_tag" if is_inline_tag else "semantic_express",
                            raw_prompt=raw_motion_prompt,
                            prompt=motion_prompt,
                            accepted=True,
                            reason="ok",
                            duration_s=res.get("duration_s", dur_s),
                            replace_recent_api=True,
                        )
                        return {
                            "accepted": True,
                            "source": "ardy",
                            "intent": str(params.get("intent") or "").strip() or "custom",
                            "motion_prompt": motion_prompt,
                            "raw_motion_prompt": raw_motion_prompt,
                            "duration_s": res.get("duration_s"),
                            "ardy": res.get("ardy"),
                        }
        if is_inline_tag:
            # 内联说话伴随动作标签仅在 ARDY 在线且静止时驱动，不回退到生硬的 VMD 片段打断待机。
            self._record_ardy_prompt_event(
                source="inline_motion_tag",
                raw_prompt=raw_motion_prompt,
                prompt=motion_prompt,
                accepted=False,
                reason="ardy_unavailable",
            )
            return {
                "accepted": False,
                "source": "inline_motion_tag",
                "reason": "ardy_unavailable",
                "motion_prompt": raw_motion_prompt,
            }
        # 只 strip 不 lower：EXPRESSION_PROFILES 的键全是小写，lower 对行为路径没有
        # 增益，却可能改变 VMD 目录里按原样登记的 intent 名的匹配结果。
        intent = str(params.get("intent") or "").strip()
        side = str(params.get("side") or "auto")
        intensity = params.get("intensity")
        duration_ms = params.get("duration_ms")
        # 将左右交替状态和动作选择器放在同一处；插件无需复制后端策略或动作状态。
        alternate_side = str(
            params.get("alternate_side")
            or ("left" if self._expression_side_count % 2 else "right")
        )
        selection_index = self._motion_intent_counts.get(intent, 0)
        if self.config.behavior.prefer_vmd_expressions:
            metadata = self.clip_library.select_for_intent(
                intent,
                side=side,
                intensity=float(intensity) if intensity is not None else None,
                sequence_index=selection_index,
            )
            if metadata is not None:
                try:
                    clip = self.clip_library.load(metadata["name"])
                    speed = float(metadata["recommended_speed"])
                    if duration_ms is not None and not clip.is_pose:
                        speed = min(3.0, max(0.25, clip.duration_s / (float(duration_ms) / 1000.0)))
                    result = self.submit("semantic_clip", {
                        "clip_name": clip.name,
                        "speed": speed,
                        "loop_count": int(metadata["loop_count"]),
                        "transition_ms": int(metadata["transition_ms"]),
                        "anchor": True,
                        "restore_after": bool(metadata["restore_after"]),
                        "semantic_intent": intent,
                        "motion_source": str(metadata["source_kind"]),
                        "motion_label": str(metadata["label"]),
                        "source_name": str(metadata["source_name"]),
                        "requested_intensity": intensity,
                        "requested_duration_ms": duration_ms,
                        "_clip": clip,
                    })
                except (KeyError, OSError, ValueError):
                    result = None
                if result is not None:
                    if result.get("accepted"):
                        self._motion_intent_counts[intent] = selection_index + 1
                        if side == "auto":
                            self._expression_side_count += 1
                    return result

        resolved = resolve_expression(
            intent,
            side=side,
            intensity=float(intensity) if intensity is not None else None,
            duration_ms=int(duration_ms) if duration_ms is not None else None,
            alternate_side=alternate_side,
        )
        result = self.submit("express", resolved)
        if result.get("accepted") and side == "auto":
            self._expression_side_count += 1
        return result

    def _on_vision_observation(
        self,
        observation: VisionObservation,
        _result: Mapping[str, Any],
    ) -> None:
        def confidence(item: Any) -> float:
            raw = item.get("confidence") if isinstance(item, Mapping) else getattr(item, "confidence", 0.0)
            try:
                numeric = float(raw)
            except (TypeError, ValueError, OverflowError):
                return 0.0
            return min(1.0, max(0.0, numeric)) if math.isfinite(numeric) else 0.0

        normalized_entities = [
            item for item in (_result.get("entities") or ()) if isinstance(item, Mapping)
        ]
        normalized_events = [
            item for item in (_result.get("events") or ()) if isinstance(item, Mapping)
        ]
        candidates = [confidence(item) for item in normalized_entities]
        candidates.extend(confidence(item) for item in normalized_events)
        self.cognition.observe(
            observation.source,
            "world_observation",
            {
                "entity_count": len(normalized_entities),
                "event_count": len(normalized_events),
                "available": bool(_result.get("available")),
            },
            confidence=max(candidates, default=0.0),
            observed_at=observation.observed_at,
            frame_id=observation.frame_id,
        )
        self.autonomy.update_world(self.vision.autonomy_snapshot())
        if self.config.vision.semantic_backend == "main_llm":
            autonomy = self.autonomy.snapshot()
            goal = autonomy.get("goal") if isinstance(autonomy.get("goal"), Mapping) else {}
            selector = goal.get("selector") if isinstance(goal.get("selector"), Mapping) else None
            if selector is not None:
                if self._semantic_selector_is_satisfied(selector, normalized_entities):
                    # 结果已在当前本地帧重新绑定，尚未被宿主消费的旧任务没有价值。
                    self.vision.clear_main_llm_semantic_request()
                else:
                    # 本地 detector 每帧都可到这里，但运行时有 pending 单槽与最小间隔；
                    # 因而这里只表达“仍未解决”，不会按帧生成主 LLM 图片。
                    self.vision.request_main_llm_semantics(
                        selector,
                        reason="autonomy_selector_unresolved",
                    )

    @staticmethod
    def _semantic_selector_is_satisfied(
        selector: Mapping[str, Any],
        entities: list[Mapping[str, Any]],
    ) -> bool:
        expected_type = str(selector.get("semantic_type") or "").strip().lower()
        expected_label = str(selector.get("label") or "").strip().casefold()
        try:
            minimum = float(selector.get("min_confidence", 0.0) or 0.0)
        except (TypeError, ValueError, OverflowError):
            minimum = 0.0
        for entity in entities:
            attributes = entity.get("attributes") if isinstance(entity.get("attributes"), Mapping) else {}
            if not bool(attributes.get("semantic_verified")):
                continue
            semantic_type = str(attributes.get("semantic_type") or "").strip().lower()
            label = str(entity.get("label") or "").casefold()
            try:
                confidence = float(entity.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError, OverflowError):
                confidence = 0.0
            if expected_type and semantic_type != expected_type:
                continue
            if expected_label and expected_label not in label:
                continue
            if confidence < minimum:
                continue
            return True
        return False

    def ingest_world(
        self,
        observation: Mapping[str, Any],
        *,
        ack_only: bool = False,
    ) -> dict[str, Any]:
        result = self.vision.ingest(observation)
        self.autonomy.update_world(result)
        if not ack_only:
            return result
        changes = result.get("changes") if isinstance(result.get("changes"), Mapping) else {}
        return {
            "accepted": True,
            "source": str(observation.get("source") or "vision"),
            "frame_id": str(observation.get("frame_id")) if observation.get("frame_id") is not None else None,
            "available": bool(result.get("available")),
            "entity_count": len(result.get("entities") or ()),
            "event_count": len(result.get("events") or ()),
            "observation_count": (result.get("status") or {}).get("observation_count", 0),
            "revision": (result.get("status") or {}).get("revision", 0),
            # WorldStateStore 已用 max_removals 限制此列表；传输层不要再使用更小
            # 的切片，否则原本原子的确认结果将无法对账。
            "removed_entity_ids": list(changes.get("removed_entity_ids") or ()),
            "removed_entity_count": int(changes.get("removed_entity_count", 0) or 0),
        }

    def plan(self, goal: Mapping[str, Any] | None) -> dict[str, Any]:
        return self.cognition.plan(goal)

    def cognition_feedback(self, feedback: Mapping[str, Any] | None) -> dict[str, Any]:
        return self.cognition.feedback(feedback)

    # ── 共享黑板与中层行动大脑接口 ──────────────────────────────────────

    def blackboard_snapshot(self) -> dict[str, Any]:
        return self.blackboard.snapshot()

    def executive_status(self) -> dict[str, Any]:
        return self.executive.status()

    def executive_submit_goal(
        self,
        intent: Any,
        *,
        priority: Any = "normal",
        source: Any = "neko",
        context_hint: Any = "",
        max_steps: Any = None,
        recall_query: Any = "",
        recall_target: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        parsed_steps: int | None = None
        if max_steps is not None and str(max_steps).strip() != "":
            try:
                parsed_steps = int(max_steps)
            except (TypeError, ValueError):
                parsed_steps = None
        return self.executive.submit_goal(
            str(intent or ""),
            priority=str(priority or "normal"),
            source=str(source or "neko"),
            context_hint=str(context_hint or ""),
            max_steps=parsed_steps,
            recall_query=str(recall_query or ""),
            recall_target=recall_target if isinstance(recall_target, Mapping) else None,
        )

    def executive_episodes(
        self,
        *,
        world_id: Any = None,
        query: Any = "",
        limit: Any = 20,
    ) -> dict[str, Any]:
        try:
            lim = max(1, min(64, int(limit)))
        except (TypeError, ValueError):
            lim = 20
        wid = None if world_id is None or not str(world_id).strip() else str(world_id).strip()
        return self.executive.episodes_snapshot(world_id=wid, query=str(query or ""), limit=lim)

    def executive_record_episode(
        self,
        summary_zh: Any,
        *,
        kind: Any = "user_note",
        place_label: Any = "",
        actors: Any = (),
        salience: Any = 0.72,
    ) -> dict[str, Any]:
        actor_list = [str(a) for a in actors] if isinstance(actors, (list, tuple)) else []
        try:
            sal = float(salience)
        except (TypeError, ValueError):
            sal = 0.72
        return self.executive.record_external_episode(
            str(summary_zh or ""),
            kind=str(kind or "user_note"),
            place_label=str(place_label or ""),
            actors=actor_list,
            salience=sal,
        )

    def executive_recall(
        self,
        *,
        query: Any = None,
        entity_id: Any = None,
        frontier_id: Any = None,
        zone_id: Any = None,
        x: Any = None,
        y: Any = None,
        kf_id: Any = None,
        radius_m: Any = 8.0,
        limit: Any = 2,
        include_history: bool = True,
    ) -> dict[str, Any]:
        res = self.executive.recall_views(
            query=query,
            entity_id=entity_id,
            frontier_id=frontier_id,
            zone_id=zone_id,
            x=x,
            y=y,
            kf_id=kf_id,
            radius_m=radius_m,
            limit=limit,
            include_history=include_history,
        )
        # HTTP 返回剥离大段 base64，只保留缩略图 URL 与元数据。
        clean_items = [{k: v for k, v in it.items() if k != "b64"} for it in (res.get("items") or [])]
        return {**res, "items": clean_items}

    def executive_stop(self, reason: Any = "user_stop") -> dict[str, Any]:
        return self.executive.stop_goal(str(reason or "user_stop"))

    def executive_update_config(self, updates: Mapping[str, Any] | None) -> dict[str, Any]:
        return self.executive.update_config(updates)

    def executive_set_speech_state(
        self,
        *,
        user_speaking: Any = None,
        avatar_speaking: Any = None,
    ) -> dict[str, Any]:
        return self.blackboard.set_speech_state(
            user_speaking=None if user_speaking is None else bool(user_speaking),
            avatar_speaking=None if avatar_speaking is None else bool(avatar_speaking),
        )


__all__ = ["BackendService"]
