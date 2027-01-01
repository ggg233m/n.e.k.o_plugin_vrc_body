"""AnyaDance 身体输出的单所有者实时调度器。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import copy
import gc
import itertools
import math
import queue
import socket
import threading
import time
import uuid
from typing import Any, Callable, Dict, Mapping, Optional, Protocol

from .behavior import BehaviorStateMachine, expression_admission
from .config import BodyConfig
from .model import (
    CONTROLLER_IDS,
    ControllerInputOverlay,
    FrameState,
    neutral_frame,
    neutralize_inputs,
)
from .nya import NyaClip, sample_clip
from .motion import (
    GESTURE_DURATIONS,
    apply_hand_pose,
    arm_pose_target,
    gesture_frame,
    interpolate_frame,
    move_hand_target,
    quat_multiply,
    reach_target,
    smoothstep,
)
from .protocol import encode_frame, encode_head_frame, validate_frame
from .stage_profile import StageProfiler
from .expression_motion import (
    EXPRESSION_GESTURES,
    ExpressionOverlay,
    apply_expression_overlay,
    sample_expression,
)


# 身体输出关闭、朝向非零时 HMD 部分帧的重发周期（秒）。别的发送端覆盖后最多偏这么久。
HEAD_HEARTBEAT_S = 0.5


class DatagramTransport(Protocol):
    def send(self, payload: bytes, address: tuple[str, int]) -> None: ...
    def close(self) -> None: ...
    @property
    def local_port(self) -> int | None: ...


class IdleFrameSource(Protocol):
    def latest_frame(self) -> FrameState | None: ...
    def snapshot(self) -> Dict[str, Any]: ...


class UdpTransport:
    def __init__(self) -> None:
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)

    def send(self, payload: bytes, address: tuple[str, int]) -> None:
        self._socket.sendto(payload, address)

    @property
    def local_port(self) -> int | None:
        """Source port the kernel bound on first send, for sender attribution."""
        try:
            return int(self._socket.getsockname()[1]) or None
        except OSError:
            return None

    def close(self) -> None:
        self._socket.close()


@dataclass(frozen=True)
class BodyCommand:
    kind: str
    action_id: str
    params: Dict[str, Any]


@dataclass(frozen=True, slots=True)
class _ControlState:
    """submit/拒绝路径需要的发布态标量；与 _snapshot 同锁同拍替换。"""

    state: str = "disabled"
    safety_state: str = "normal"
    behavior_base_mode: str = ""


@dataclass(order=True)
class PrioritizedCommand:
    priority: int
    sequence: int
    command: BodyCommand = field(compare=False)


@dataclass
class ActiveMotion:
    action_id: str
    name: str
    started_at: float
    duration_s: float
    sampler: Callable[[float], FrameState]
    completion: str
    normalized_params: Dict[str, Any]


class CommandRejected(ValueError):
    """A normalized command cannot be run without faulting the scheduler."""


@dataclass
class SequenceSegment:
    offset_s: float
    duration_s: float
    sampler: Callable[[float], FrameState]
    end_frame: FrameState


class _SchedulerTiming:
    """仅观察调度时序。跳过槽位时记录上拍工作和两次调度之间的回收，不推断因果。"""

    def __init__(self) -> None:
        self.stages = StageProfiler(capacity=240)
        self.thread_id: int | None = None
        self.gc_start: float | None = None
        self.gc_count = self.gc_on_thread = 0
        self.gc_total_ms = self.gc_max_ms = 0.
        self.gc_full_count = 0
        # 统计永久代需要遍历对象，仅在线程启动前执行一次。
        self.gc_frozen_at_start = gc.get_freeze_count()
        self.gc_full_last_ms = self.gc_full_max_ms = self.gc_full_total_ms = 0.
        self.prev_gc_count = 0
        self.prev_gc_ms = 0.
        self.work_ms = self.slowest_ms = 0.
        self.slowest = ""
        self.last_skip: dict[str, Any] | None = None

    def on_gc(self, phase: str, info: dict[str, int]) -> None:
        # 回收可能发生在任意线程、甚至在统计锁内，回调不取锁也不调用 profiler。
        if phase == "start":
            self.gc_start = time.perf_counter()
        elif phase == "stop" and self.gc_start is not None:
            ms = (time.perf_counter() - self.gc_start) * 1000.
            self.gc_start = None
            self.gc_count += 1
            self.gc_on_thread += int(threading.get_ident() == self.thread_id)
            self.gc_total_ms += ms
            self.gc_max_ms = max(self.gc_max_ms, ms)
            if info["generation"] == 2:
                self.gc_full_count += 1
                self.gc_full_last_ms = ms
                self.gc_full_max_ms = max(self.gc_full_max_ms, ms)
                self.gc_full_total_ms += ms

    def begin(self, late_ms: float, skipped: int) -> None:
        self.started = self.mark = time.perf_counter()
        count, total = self.gc_count, self.gc_total_ms
        if skipped:
            self.last_skip = {
                "slots": skipped, "lateness_ms": round(late_ms, 3),
                "previous_work_ms": round(self.work_ms, 3),
                "slowest_stage": self.slowest, "slowest_ms": round(self.slowest_ms, 3),
                "gc_count": count - self.prev_gc_count, "gc_ms": round(total - self.prev_gc_ms, 3),
            }
        self.prev_gc_count, self.prev_gc_ms = count, total
        self.slowest, self.slowest_ms = "", 0.
        self.stages.record("lateness", late_ms)

    def stage(self, name: str) -> None:
        end = time.perf_counter()
        ms = (end - self.mark) * 1000.
        if ms > self.slowest_ms:
            self.slowest, self.slowest_ms = name, ms
        self.stages.record(name, ms)
        self.mark = end

    def finish(self) -> None:
        self.work_ms = (time.perf_counter() - self.started) * 1000.
        self.stages.record("work", self.work_ms)

    def snapshot(self) -> dict[str, Any]:
        return {
            "timing_ms": self.stages.window_ms(),
            "gc": {"count": self.gc_count, "scheduler_count": self.gc_on_thread,
                   "total_ms": round(self.gc_total_ms, 3), "max_ms": round(self.gc_max_ms, 3),
                   "frozen_at_start": self.gc_frozen_at_start, "full_count": self.gc_full_count,
                   "full_last_ms": round(self.gc_full_last_ms, 3),
                   "full_max_ms": round(self.gc_full_max_ms, 3),
                   "full_total_ms": round(self.gc_full_total_ms, 3)},
            "last_skip": self.last_skip,
        }


def advance_deadline(deadline: float, now: float, period: float) -> tuple[float, int]:
    """Advance an absolute clock deadline, skipping expired slots without catch-up bursts."""
    if now <= deadline:
        return deadline + period, 0
    missed = int((now - deadline) // period)
    return deadline + (missed + 1) * period, missed


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b)))


def _yaw_xz(x: float, z: float, yaw: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return x * c + z * s, z * c - x * s


# 整体偏航补偿的绝对中心包络：T 是加在六设备上的总平移，不再允许 origin 段绕过该上限。
_PIVOT_TOTAL_LIMIT_M = 0.22


def _limit_pivot_translation(position: float, shift: float, limit: float) -> float:
    """只缩小额外平移，原始越界仍交给安全检查处理。"""
    if abs(position) > limit:
        return 0.
    if abs(position + shift) > limit:
        return math.copysign(limit, shift) - position
    return shift


def _quat_angle_deg(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    dot = abs(sum(left * right for left, right in zip(a, b)))
    dot = min(1.0, max(-1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


class BodyScheduler:
    NORMAL_COMMANDS = {
        "arm_pose", "hand", "move_hand", "reach_and_grab", "gesture", "sequence", "play_clip",
        "express", "semantic_clip",
    }
    INPUT_COMMANDS = {"input_axes", "input_button", "input_release"}
    # 闩锁期间必须连 turn 一起挡住。它不属于上面两组，但 play space 的 yaw 每帧无条件
    # 推进（见 _advance_yaw），出队处也不看 state，所以急停之后只要再来一条 turn，角色
    # 就会继续原地转——那样 body_stop(scope="freeze") 只做到了「不走」，没做到「不动」。
    # 导航器的朝向修正走的正是这条路（backend/service.py::_navigator_send_turn）。
    #
    # 但 disabled 不在 LATCHED_STATES 里：宿主不在线时开 body 输出会把角色拽成 T Pose，
    # 所以导航必须能在输出关闭的状态下转向，见 test_turn_works_while_body_output_is_disabled。
    LATCHED_STATES = {"stopped_latched", "fault_latched", "shutdown"}
    BLOCKED_STATES = {"disabled"} | LATCHED_STATES

    def __init__(
        self,
        config: BodyConfig,
        *,
        logger: Any = None,
        transport: Optional[DatagramTransport] = None,
        idle_frame_source: Optional[IdleFrameSource] = None,
        motion_started_callback: Callable[[BodyCommand, float], None] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.logger = logger
        self._transport = transport
        self._owns_transport = transport is None
        self._idle_frame_source = idle_frame_source
        self._motion_started_callback = motion_started_callback
        self._clock = clock
        self._sleep = sleeper
        self._commands: queue.PriorityQueue[PrioritizedCommand] = queue.PriorityQueue(config.max_queue_size)
        self._sequence = itertools.count()
        self._submit_lock = threading.Lock()
        self._urgent_lock = threading.Lock()
        self._urgent_stop: Optional[BodyCommand] = None
        self._urgent_input_release: Optional[Dict[str, Any]] = None
        self._pending_input_axes: Dict[str, Dict[str, Any]] = {}
        self._input_release_requested_at: Optional[float] = None
        self._input_release_count = 0
        self._last_input_release_latency_ms = 0.0
        self._max_input_release_latency_ms = 0.0
        self._snapshot_lock = threading.Lock()
        self._timing = _SchedulerTiming()
        self._snapshot: Dict[str, Any] = self._initial_snapshot()
        self._control = _ControlState()
        # 快照构建会深拷贝感知、行为与状态。供 UI/LLM 消费者使用，但不应置于 60Hz 控制路径上，因此以受限的 10Hz 发布。
        self._snapshot_interval_s = 0.1
        self._last_snapshot_at: Optional[float] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # The following fields are owned by the scheduler thread after start().
        self._frame = neutral_frame()
        self._output_frame = self._frame.clone()
        self._enabled = False
        self._state = "disabled"
        self._safety_state = "normal"
        self._active: Optional[ActiveMotion] = None
        self._current_action: Optional[Dict[str, Any]] = None
        self._previous_action: Optional[Dict[str, Any]] = None
        self._transition: Optional[Dict[str, Any]] = None
        self._disable_frames_remaining = 0
        self._last_error: Optional[str] = None
        self._error_count = 0
        self._sent_packets = 0
        self._send_failures = 0
        self._skipped_frames = 0
        self._last_send_at: Optional[float] = None
        self._send_intervals: deque[float] = deque(maxlen=120)
        self._last_lateness_ms = 0.0
        self._max_lateness_ms = 0.0
        self._arm_state: Dict[str, Any] = {
            "left": {"mode": "neutral", "elevation_deg": None, "plane": None, "reach": None},
            "right": {"mode": "neutral", "elevation_deg": None, "plane": None, "reach": None},
        }
        self._hand_state = {"left": "open", "right": "open"}
        self._expression_overlays: list[ExpressionOverlay] = []
        self._last_expression: Optional[Dict[str, Any]] = None
        self._idle_relay_applied = False
        self._idle_relay_error: Optional[str] = None
        self._input_overlay = ControllerInputOverlay()
        # 转向是 play space 的 yaw，不是某个身体姿势。它必须跨动作、待机中继和表情
        # 一直保持，所以作为变换叠在合成好的输出帧上，而不是写进 self._frame——
        # 后者每帧都会被动作采样覆盖掉。
        self._yaw_rad = 0.0
        self._yaw_target_rad = 0.0
        self._yaw_last_tick: Optional[float] = None
        self._yaw_hold_frames = 0
        self._yaw_commands = 0
        # 单次转向的可选限速（默认沿用安全上限 max_angular_speed_dps）；
        # ARDY 原地转身时传入接近真人的 ~95 deg/s 并启用平滑加减速（_yaw_smooth_profile），
        # 既让脚步有时间随转向真实抬脚迈步，也消灭起步/刹停时的硬方波顿挫。
        self._yaw_speed_dps = float(self.config.safety.max_angular_speed_dps)
        self._yaw_smooth_profile = False
        self._yaw_ramp_elapsed = 0.0
        # 枢轴补偿只保留一个总平移向量（追踪/输出空间 XZ，米）。有绝对中心包络，不做步态内回中。
        self._yaw_pivot_offset_xz: tuple[float, float] = (0.0, 0.0)
        self._behavior = BehaviorStateMachine(
            history_size=self.config.behavior.transition_history_size
        )

    def _initial_snapshot(self) -> Dict[str, Any]:
        return {
            "state": "disabled",
            "safety_state": "normal",
            "output_enabled": False,
            "heading": {
                "yaw_deg": 0.0,
                "target_yaw_deg": 0.0,
                "turning": False,
                "turn_commands": 0,
                "turn_speed_dps": self.config.safety.max_angular_speed_dps,
                "max_turn_speed_dps": self.config.safety.max_angular_speed_dps,
            },
            "udp": {
                "target": f"{self.config.host}:{self.config.port}",
                "connected": "unknown",
                "local_port": None,
                "last_send_at_monotonic": None,
                "sent_packets": 0,
                "send_failures": 0,
            },
            "current_action": None,
            "awareness": {
                "motion": None,
            "expression_overlays": [],
                "previous_action": None,
                "transition": None,
                "pose": {},
                "summary": "身体输出未启用。",
                "updated_at_monotonic": None,
            },
            "queue_length": 0,
            "arms": {},
            "hands": {},
            "expression_motion": {"active": [], "last": None},
            "idle_relay": {
                "enabled": self.config.vmc_idle.enabled,
                "listen_address": f"{self.config.vmc_idle.listen_host}:{self.config.vmc_idle.listen_port}",
                "connection": "unknown",
                "source_available": False,
                "applied": False,
            },
            "behavior": {
                "mode": "disabled",
                "phase": "disabled",
                "base": None,
                "overlays": [],
                "active_layers": [],
                "previous_base": None,
                "transition": None,
                "history": [],
                "last_decision": None,
                "policy_version": 1,
            },
            "metrics": {"actual_hz": 0.0, "skipped_frames": 0, "last_lateness_ms": 0.0,
                        "max_lateness_ms": 0.0, **self._timing.snapshot()},
            "last_error": None,
            "error_count": 0,
            "concurrent_sender_detection": "unsupported",
            "controller_input": {
                "mode": self.config.input.primary,
                "axes": {},
                "buttons": {},
                "release_metrics": {
                    "count": 0,
                    "last_latency_ms": 0.0,
                    "max_latency_ms": 0.0,
                    "target_ms": self.config.input.emergency_release_ms,
                },
            },
        }

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="neko-anyadance-body", daemon=True)
        self._thread.start()

    def shutdown(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=timeout)
        if thread and thread.is_alive() and self.logger:
            self.logger.warning("AnyaDance scheduler did not stop within %.1f seconds", timeout)

    @property
    def thread_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def snapshot(self) -> Dict[str, Any]:
        with self._snapshot_lock:
            current = self._snapshot
        # 已发布快照图发布后只整体替换、不原地修改（见 _publish_snapshot），
        # 因此锁内只取引用，锁外深拷贝。
        return copy.deepcopy(current)

    def heading_snapshot(self) -> Dict[str, Any]:
        """已发布朝向视图的浅拷（全部为标量），与 snapshot()["heading"] 同值同新鲜度。"""
        with self._snapshot_lock:
            heading = self._snapshot.get("heading")
        return dict(heading) if isinstance(heading, dict) else {}

    def _control_state(self) -> _ControlState:
        with self._snapshot_lock:
            return self._control

    def submit(self, kind: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        action_id = str(uuid.uuid4())
        control = self._control_state()
        state = control.state
        try:
            params = dict(params or {})
        except (TypeError, ValueError) as exc:
            return self._rejection(action_id, state, f"invalid command parameters: {exc}",
                                   safety_state=control.safety_state)
        if not self.thread_alive:
            return self._rejection(action_id, state, "scheduler is not running",
                                   safety_state=control.safety_state)
        if (
            (kind in self.NORMAL_COMMANDS or kind in self.INPUT_COMMANDS) and state in self.BLOCKED_STATES
        ) or (kind == "turn" and state in self.LATCHED_STATES):
            return self._rejection(action_id, state, f"body output cannot accept motions while state is {state}",
                                   safety_state=control.safety_state)
        if kind == "reset" and state == "disabled":
            return self._rejection(action_id, state, "body output is disabled; call body_enable first",
                                   safety_state=control.safety_state)
        if kind == "enable" and state != "disabled":
            if state in {"stopped_latched", "fault_latched"}:
                return self._rejection(
                    action_id,
                    state,
                    f"body output is {state}; call body_reset before enabling it again",
                    safety_state=control.safety_state,
                )
            return self._rejection(action_id, state, "body output is already enabled",
                                   safety_state=control.safety_state)
        if kind == "disable" and state == "disabled":
            return self._rejection(action_id, state, "body output is already disabled",
                                   safety_state=control.safety_state)
        if kind in {"express", "semantic_clip"} and self.config.behavior.protect_full_body_motion:
            gesture = str(params.get("gesture", "")) if kind == "express" else "__full_body_clip__"
            # 与 expression_admission 读取的字段完全一致（state + behavior.base.mode）。
            admission = {
                "state": state,
                "behavior": {
                    "base": {"mode": control.behavior_base_mode}
                    if control.behavior_base_mode else None
                },
            }
            allowed, reason = expression_admission(admission, gesture)
            if not allowed:
                return self._rejection(action_id, state, reason or "expression is blocked by current behavior",
                                       safety_state=control.safety_state)

        if kind == "stop":
            priority = 0
        elif kind in self.INPUT_COMMANDS or kind == "turn":
            priority = 2
        elif kind in {"disable", "reset", "enable", "cancel"}:
            priority = 1
        elif kind in {"express", "semantic_clip"}:
            priority = 15
        else:
            priority = 10
        command = BodyCommand(kind=kind, action_id=action_id, params=params)
        public_params = {key: value for key, value in params.items() if not key.startswith("_")}
        if kind == "stop":
            # Emergency stop never competes for capacity with the bounded normal queue.
            # Repeated stops coalesce to the newest action id.
            with self._urgent_lock:
                self._urgent_stop = command
            predicted = "disabled" if state == "disabled" else "stopped_latched"
            return {
                "accepted": True,
                "action_id": action_id,
                "state": predicted,
                "normalized_params": public_params,
                "target_pose_summary": self._target_pose_summary(kind, public_params),
                "reason": None,
                "safety_state": control.safety_state,
            }
        if kind == "input_release":
            # Release is a safety edge, not ordinary work: keep only the
            # newest side request and handle it before the bounded queue.
            with self._urgent_lock:
                self._urgent_input_release = params
                self._input_release_requested_at = self._clock()
            return {
                "accepted": True,
                "action_id": action_id,
                "state": "queued",
                "normalized_params": public_params,
                "target_pose_summary": self._target_pose_summary(kind, public_params),
                "reason": None,
                "safety_state": control.safety_state,
            }
        if kind == "input_axes":
            # Axis updates are state, not work items. Overwrite the previous
            # side value so a delayed HTTP caller cannot create a stale burst.
            side = str(params.get("side") or "").strip().lower()
            with self._urgent_lock:
                self._pending_input_axes[side] = params
            return {
                "accepted": True,
                "action_id": action_id,
                "state": "queued",
                "normalized_params": public_params,
                "target_pose_summary": self._target_pose_summary(kind, public_params),
                "reason": None,
                "safety_state": control.safety_state,
            }
        with self._submit_lock:
            item = PrioritizedCommand(priority, next(self._sequence), command)
            try:
                self._commands.put_nowait(item)
            except queue.Full:
                return self._rejection(action_id, state, "motion command queue is full",
                                       safety_state=control.safety_state)
        if kind == "enable":
            predicted = "idle"
        elif kind == "cancel":
            predicted = "holding"
        elif kind == "turn":
            # 转向只改 play space 的朝向，不驱动身体，所以不改变调度器状态；
            # 身体输出关着的时候它照样有效（虚拟 HMD 就是相机）。
            predicted = state
        else:
            predicted = "moving"
        return {
            "accepted": True,
            "action_id": action_id,
            "state": predicted,
            "normalized_params": public_params,
            "target_pose_summary": self._target_pose_summary(kind, public_params),
            "reason": None,
            "safety_state": control.safety_state,
        }

    def _rejection(
        self, action_id: str, state: str, reason: str, *,
        safety_state: str = "normal",
    ) -> Dict[str, Any]:
        return {
            "accepted": False,
            "action_id": action_id,
            "state": state,
            "normalized_params": {},
            "reason": reason,
            "safety_state": safety_state,
        }

    @staticmethod
    def _target_pose_summary(kind: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Describe the intended result without implying the motion has completed."""
        if kind == "arm_pose":
            azimuth = params.get("azimuth_deg")
            direction = params.get("plane") if azimuth is None else f"方位角 {azimuth:g}°"
            description = (
                f"{params.get('side', '指定')}手臂抬升到 {params.get('elevation_deg', 0):g}°，"
                f"方向 {direction}，伸展 {params.get('reach', 0):g}。"
            )
        elif kind == "move_hand":
            description = (
                f"{params.get('side', '指定')}手移动到相对 {params.get('relative_to')} 的 "
                f"({params.get('x_m', 0):g}, {params.get('y_m', 0):g}, {params.get('z_m', 0):g}) 米。"
            )
        elif kind == "hand":
            description = f"{params.get('side', '指定')}手变为 {params.get('pose')}，强度 {params.get('strength', 0):g}。"
        elif kind == "reach_and_grab":
            description = (
                f"{params.get('side', '指定')}手向 {params.get('height')} 高度、{params.get('direction')} 方向"
                f"伸出 {params.get('distance_m', 0):g} 米并触发握持；是否拿到物体未知。"
            )
        elif kind == "gesture":
            description = f"播放 {params.get('name')} 手势，结束后恢复动作前姿态。"
        elif kind == "sequence":
            description = f"播放 {len(params.get('steps', []))} 步动作序列，共 {params.get('loop_count', 1)} 轮。"
        elif kind in {"play_clip", "semantic_clip"}:
            description = (
                f"播放{'语义 VMD' if kind == 'semantic_clip' else '预制'}动作“{params.get('clip_name')}”，"
                f"速度 {params.get('speed', 1):g} 倍，"
                f"循环 {params.get('loop_count', 1)} 次。"
            )
        elif kind == "express":
            description = (
                f"以{params.get('intent_label', params.get('intent', '语义'))}意图播放"
                f"低优先级 {params.get('gesture')} 表达动作；高优先级全身动作会受到保护。"
            )
        else:
            descriptions = {
                "enable": "启用身体输出并采用标准 T Pose。",
                "disable": "平滑返回标准 T Pose 后停止输出。",
                "stop": "立即冻结当前合法姿态并释放控制器输入。",
                "reset": "解除安全锁定并平滑返回标准 T Pose。",
                "cancel": "取消当前动作并停在已经到达的合法姿态。",
            }
            description = descriptions.get(kind, kind)
        return {"kind": kind, "description": description, "completion_confirmed": False}

    def _run(self) -> None:
        period = 1.0 / self.config.rate_hz
        deadline = self._clock()
        timing = self._timing
        timing.thread_id = threading.get_ident()
        gc.callbacks.append(timing.on_gc)
        try:
            if self._transport is None:
                self._transport = UdpTransport()
            while not self._stop_event.is_set():
                now = self._clock()
                if now < deadline:
                    self._sleep(min(deadline - now, period))
                    continue
                lateness_ms = max(0.0, (now - deadline) * 1000.0)
                self._last_lateness_ms = lateness_ms
                self._max_lateness_ms = max(self._max_lateness_ms, lateness_ms)
                next_deadline, skipped = advance_deadline(deadline, now, period)
                deadline = next_deadline
                self._skipped_frames += skipped
                timing.begin(lateness_ms, skipped)
                try:
                    self._process_one_command(now)
                    timing.stage("command")
                    self._sample_active_motion(now)
                    timing.stage("motion")
                    self._sample_idle_relay()
                    timing.stage("relay")
                    self._sample_expression_motion(now)
                    self._apply_controller_input_overlay(now)
                    timing.stage("expression")
                    self._advance_yaw(now)
                    self._apply_play_space_yaw()
                    timing.stage("yaw")
                    if self._enabled:
                        self._send_current_frame(now)
                        timing.stage("send")
                        if self._disable_frames_remaining > 0:
                            self._disable_frames_remaining -= 1
                            if self._disable_frames_remaining == 0:
                                self._enabled = False
                                self._state = "disabled"
                                self._active = None
                                self._clear_current_action(now, "completed")
                    elif self._yaw_is_settling() or self._head_heartbeat_due(now):
                        # 身体输出关着也要能转向：只推 HMD，别的设备保持驱动里的
                        # 上一帧，所以不会把角色拽成 T Pose。转完后仍低频重发：驱动
                        # 保留最后收到的一帧，别的发送端（AnyaDance UI、探针脚本）
                        # 插一帧中立姿态就会让朝向固定偏掉，直到下次转向才恢复。
                        self._send_head_frame(now)
                        timing.stage("send")
                    previous_snapshot = self._last_snapshot_at
                    self._publish_snapshot_if_due(now)
                    if self._last_snapshot_at != previous_snapshot:
                        timing.stage("snapshot")
                except Exception as exc:  # scheduler must fail safe instead of dying
                    self._enter_fault(exc)
                    self._publish_snapshot()
                finally:
                    timing.finish()
        finally:
            if timing.on_gc in gc.callbacks:
                gc.callbacks.remove(timing.on_gc)
            self._shutdown_output(period)

    def _process_one_command(self, now: float) -> None:
        with self._urgent_lock:
            urgent = self._urgent_stop
            self._urgent_stop = None
            urgent_release = self._urgent_input_release
            self._urgent_input_release = None
            pending_axes = next(iter(self._pending_input_axes.values()), None)
            if pending_axes is not None:
                self._pending_input_axes.pop(str(pending_axes.get("side") or "").strip().lower(), None)
        if urgent is not None:
            self._handle_stop(urgent, now)
            return
        if urgent_release is not None:
            side = urgent_release.get("side")
            if side in {None, "", "all"}:
                self._input_overlay.clear()
            else:
                self._input_overlay.clear_side(str(side))
            requested_at = self._input_release_requested_at
            if requested_at is not None:
                latency_ms = max(0.0, (now - requested_at) * 1000.0)
                self._last_input_release_latency_ms = latency_ms
                self._max_input_release_latency_ms = max(self._max_input_release_latency_ms, latency_ms)
                self._input_release_count += 1
                self._input_release_requested_at = None
            return
        if pending_axes is not None:
            self._apply_input_axes_command(pending_axes, now)
            return
        try:
            item = self._commands.get_nowait()
        except queue.Empty:
            return
        try:
            command = item.command
            kind = command.kind
            if kind == "input_axes":
                self._apply_input_axes_command(command.params, now)
                return
            if kind == "turn":
                self._apply_turn_command(command.params)
                return
            if kind == "input_button":
                self._apply_input_button_command(command.params, now)
                return
            if kind == "input_release":
                side = command.params.get("side")
                if side in {None, "", "all"}:
                    self._input_overlay.clear()
                else:
                    self._input_overlay.clear_side(str(side))
                return
            if kind == "stop":
                self._handle_stop(command, now)
                return
            if kind == "enable":
                self._frame = neutral_frame()
                self._output_frame = self._frame.clone()
                self._reset_yaw_pivot()
                self._enabled = True
                self._state = "idle"
                self._safety_state = "normal"
                self._active = None
                self._clear_current_action(now, "replaced")
                self._last_error = None
                self._drop_expression_overlays(now, "replaced")
                self._input_overlay.clear()
                self._behavior.reset(now=now, outcome="replaced")
                return
            if kind == "disable":
                self._clear_commands()
                self._input_overlay.clear()
                self._drop_expression_overlays(now, "replaced")
                self._start_target_motion(command, now, neutral_frame(), completion="disable")
                return
            if kind == "reset":
                self._clear_commands()
                self._input_overlay.clear()
                self._drop_expression_overlays(now, "replaced")
                self._reset_yaw_pivot()
                self._safety_state = "normal"
                self._last_error = None
                self._start_target_motion(command, now, neutral_frame(), completion="idle")
                self._arm_state = {
                    "left": {"mode": "neutral", "elevation_deg": None, "plane": None, "reach": None},
                    "right": {"mode": "neutral", "elevation_deg": None, "plane": None, "reach": None},
                }
                self._hand_state = {"left": "open", "right": "open"}
                return
            if kind == "cancel":
                target_id = command.params.get("action_id")
                if self._active is not None and (not target_id or self._active.action_id == target_id):
                    self._active = None
                    self._state = "holding"
                    self._clear_current_action(now, "cancelled")
                elif self._current_action is not None and (
                    not target_id or self._current_action.get("id") == target_id
                ):
                    self._clear_current_action(now, "cancelled")
                # 表达层动作位于独立的低优先级通道，不会记录在 _active 或
                # _current_action 中，因此取消（body_stop(scope="action")）
                # 仍需淡出匹配的表达层动作。
                self._cancel_expression_overlays(now, action_id=target_id)
                return
            if kind in {"express", "semantic_clip"} and self.config.behavior.protect_full_body_motion:
                live_snapshot = {
                    "state": self._state,
                    "behavior": self._behavior.snapshot(runtime_state=self._state, now=now),
                }
                gesture = str(command.params.get("gesture", "")) if kind == "express" else "__full_body_clip__"
                allowed, reason = expression_admission(live_snapshot, gesture)
                if not allowed:
                    self._behavior.reject(
                        action_id=command.action_id,
                        kind=kind,
                        now=now,
                        reason=reason or "expression is blocked by current behavior",
                    )
                    return
            if kind == "express":
                self._start_expression_overlay(command, now)
                return
            if kind == "arm_pose":
                target = arm_pose_target(
                    self._frame,
                    profile=self.config.profile,
                    **{key: value for key, value in command.params.items() if key != "duration_ms"},
                )
                validate_frame(target, self.config.safety)
                self._cancel_expression_overlays(now)
                self._start_target_motion(command, now, target, completion="holding")
                for side in self._selected_sides(command.params["side"]):
                    self._arm_state[side] = {
                        "mode": "angle",
                        "elevation_deg": command.params["elevation_deg"],
                        "azimuth_deg": command.params.get("azimuth_deg"),
                        "plane": command.params.get("plane"),
                        "reach": command.params["reach"],
                    }
                return
            if kind == "hand":
                target = apply_hand_pose(
                    self._frame,
                    **{key: value for key, value in command.params.items() if key != "duration_ms"},
                )
                validate_frame(target, self.config.safety)
                self._cancel_expression_overlays(now)
                self._start_target_motion(command, now, target, completion="holding")
                for side in self._selected_sides(command.params["side"]):
                    self._hand_state[side] = command.params["pose"]
                return
            if kind == "move_hand":
                target = move_hand_target(
                    self._frame,
                    profile=self.config.profile,
                    **{key: value for key, value in command.params.items() if key != "duration_ms"},
                )
                validate_frame(target, self.config.safety)
                self._cancel_expression_overlays(now)
                self._start_target_motion(command, now, target, completion="holding")
                side = command.params["side"]
                self._arm_state[side] = {
                    "mode": "local_target",
                    "relative_to": command.params["relative_to"],
                    "position_m": {
                        "x": command.params["x_m"],
                        "y": command.params["y_m"],
                        "z": command.params["z_m"],
                    },
                }
                return
            if kind == "reach_and_grab":
                self._start_reach_and_grab(command, now)
                self._arm_state[command.params["side"]] = {
                    "mode": "reach",
                    "height": command.params["height"],
                    "direction": command.params["direction"],
                    "distance_m": command.params["distance_m"],
                }
                self._hand_state[command.params["side"]] = "grip"
                return
            if kind == "gesture":
                self._start_gesture(command, now)
                return
            if kind == "sequence":
                self._start_sequence(command, now)
                return
            if kind in {"play_clip", "semantic_clip"}:
                self._start_clip(command, now)
                return
            raise CommandRejected(f"unknown scheduler command: {kind}")
        except Exception as exc:
            # 目标帧构建和安全校验属于单条命令；任何参数或执行异常都只拒绝当前命令，
            # 不把整个身体输出错误地锁进故障状态。传输和调度线程级异常仍由 _run 统一兜底。
            self._last_error = f"command {command.kind} rejected: {type(exc).__name__}: {exc}"
            if self.logger:
                self.logger.warning("body command rejected (%s): %s", command.kind, exc)
            self._behavior.reject(
                action_id=command.action_id,
                kind=command.kind,
                now=now,
                reason=str(exc),
            )
        finally:
            self._commands.task_done()

    @staticmethod
    def _side_name(value: Any) -> str:
        side = str(value or "").strip().lower()
        if side not in {"left", "right"}:
            raise CommandRejected("controller side must be left or right")
        return side

    def _apply_input_axes_command(self, params: Mapping[str, Any], now: float) -> None:
        side = self._side_name(params.get("side"))
        x = float(params.get("x", 0.0))
        y = float(params.get("y", 0.0))
        if not math.isfinite(x) or not math.isfinite(y) or not -1.0 <= x <= 1.0 or not -1.0 <= y <= 1.0:
            raise CommandRejected("controller axes must be finite values between -1 and 1")
        duration_ms = int(params.get("duration_ms", 1000))
        if duration_ms < 100 or duration_ms > self.config.input.max_hold_ms:
            raise CommandRejected(f"duration_ms must be between 100 and {self.config.input.max_hold_ms}")
        self._input_overlay.axes[side] = (x, y)
        self._input_overlay.axis_expires_at[side] = now + duration_ms / 1000.0

    def _apply_input_button_command(self, params: Mapping[str, Any], now: float) -> None:
        side = self._side_name(params.get("side"))
        button = str(params.get("button") or "").strip().lower()
        if button not in {"trigger", "grip", "menu", "a", "b"}:
            raise CommandRejected("unsupported controller button")
        pressed_value = params.get("pressed", True)
        if not isinstance(pressed_value, bool):
            raise CommandRejected("pressed must be a boolean")
        pressed = pressed_value
        value = float(params.get("value", 1.0 if pressed else 0.0))
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise CommandRejected("button value must be between 0 and 1")
        if not pressed:
            self._input_overlay.buttons.pop((side, button), None)
            return
        duration_ms = int(params.get("hold_ms", self.config.vrchat_osc.input_pulse_ms))
        if duration_ms < 20 or duration_ms > self.config.input.max_hold_ms:
            raise CommandRejected(f"hold_ms must be between 20 and {self.config.input.max_hold_ms}")
        self._input_overlay.buttons[(side, button)] = (True, now + duration_ms / 1000.0, value)

    def _apply_controller_input_overlay(self, now: float) -> None:
        for side in tuple(self._input_overlay.axes):
            expires = self._input_overlay.axis_expires_at.get(side, 0.0)
            if now >= expires:
                self._input_overlay.axes.pop(side, None)
                self._input_overlay.axis_expires_at.pop(side, None)
                continue
            x, y = self._input_overlay.axes[side]
            controller = self._output_frame.controllers[side + "_controller"]
            controller.joystick_x = x
            controller.joystick_y = y
            controller.trackpad_x = x
            controller.trackpad_y = y

        for key in tuple(self._input_overlay.buttons):
            pressed, expires, value = self._input_overlay.buttons[key]
            if expires is not None and now >= expires:
                self._input_overlay.buttons.pop(key, None)
                continue
            side, button = key
            controller = self._output_frame.controllers[side + "_controller"]
            if button == "trigger":
                controller.trigger_click = pressed
                controller.trigger_value = value
            elif button == "grip":
                controller.grip_click = pressed
                controller.grip_value = value
            elif button == "menu":
                controller.menu_click = pressed
            elif button == "a":
                controller.a_click = pressed
            elif button == "b":
                controller.b_click = pressed

    # --- play space yaw ------------------------------------------------------
    #
    # VR 模式下 VRChat 不认 /input/LookHorizontal，虚拟右摇杆也只有一个方向偶尔
    # 生效，所以转向不走 VRChat 的输入层，而是直接转虚拟 HMD。实测（见
    # .scratch/turn_move.py）移动方向跟着头走：yaw 一改，/input/Vertical 就沿新
    # 朝向推进，转向 + 前进因此构成完整的二维导航。

    def _apply_turn_command(self, params: Dict[str, Any]) -> None:
        if params.get("halt"):
            self._halt_yaw()
            return
        if "correction_deg" in params:
            # 导航闭环的连续重定向语义：相对“当前实际 yaw”修正，而不是相对上一条
            # 尚未完成的 target 累加。必须在持有未归一化内部角度的调度器里计算；
            # snapshot 的 0..360° 会丢掉圈数，跨零点时可能误转整整一圈。
            target = self._yaw_rad + math.radians(float(params["correction_deg"]))
        elif "yaw_deg" in params:
            target = math.radians(float(params["yaw_deg"]))
        else:
            target = self._yaw_target_rad + math.radians(float(params.get("delta_deg", 0.0)))
        if not math.isfinite(target):
            raise CommandRejected("turn target must be finite")
        was_at_rest = abs(self._yaw_target_rad - self._yaw_rad) <= 1e-6
        raw_speed = params.get("speed_dps")
        max_spd = float(self.config.safety.max_angular_speed_dps)
        if raw_speed is None:
            self._yaw_speed_dps = max_spd
            self._yaw_smooth_profile = False
        else:
            speed_val = float(raw_speed)
            if not math.isfinite(speed_val) or speed_val <= 0.0:
                raise CommandRejected("turn speed_dps must be positive and finite")
            # 连续纠偏的速度来自导航或模型的实际步幅。强行提到 30°/s 会让慢转时视角跑在脚步前面。
            # 单次转身仍保留原有的最低转速，所有转向都受安全上限约束。
            streaming = "correction_deg" in params
            self._yaw_speed_dps = min(max_spd, speed_val if streaming else max(30.0, speed_val))
            # 仅对显式传入真人限速的单次原地转身（delta_deg / yaw_deg）启用 18° 末段 S 型加减速；
            # 导航 10 Hz 流式下发的 correction_deg 每次仅 ~5-7°（上层已按误差比例减速），若套用 18° 末段
            # 减速会把实际转速永久压半（65°/s -> 37°/s），与 ARDY 步频错配导致支撑脚倒转打滑。
            self._yaw_smooth_profile = not streaming and self._yaw_speed_dps < (max_spd - 1e-3)
            if was_at_rest:
                self._yaw_ramp_elapsed = 0.0
        self._yaw_target_rad = target
        self._yaw_commands += 1
        # 转到位之后再多发一小段。身体输出关着时我们只在转向期间发包，丢掉收尾帧
        # 就会停在差几度的地方；驱动保留最后一帧，多推 250ms 足够让它落地。
        self._yaw_hold_frames = max(self._yaw_hold_frames, max(2, int(self.config.rate_hz) // 4))

    def _head_heartbeat_due(self, now: float) -> bool:
        if self._yaw_commands == 0:
            return False    # 从没转过就不占驱动：朝向本来就是中立的
        return self._last_send_at is None or now - self._last_send_at >= HEAD_HEARTBEAT_S

    def _yaw_is_settling(self) -> bool:
        return abs(self._yaw_target_rad - self._yaw_rad) > 1e-6 or self._yaw_hold_frames > 0

    def _halt_yaw(self) -> None:
        """停在当前朝向。转向没有「回中」的概念，只有停。"""
        self._yaw_target_rad = self._yaw_rad
        self._yaw_hold_frames = 0
        self._yaw_speed_dps = float(self.config.safety.max_angular_speed_dps)
        self._yaw_smooth_profile = False
        self._yaw_ramp_elapsed = 0.0

    def _heading_snapshot(self) -> Dict[str, Any]:
        """当前朝向。相对会话起点，不是世界坐标——驱动不回传世界位姿。

        先取整再取模：反过来会让 -720.0000001 这种累积误差变成 359.9999…，
        四舍五入后报出区间外的 360.0，读的人会当成「转了一整圈」而不是零。
        """
        return {
            "yaw_deg": round(math.degrees(self._yaw_rad), 2) % 360.0,
            "target_yaw_deg": round(math.degrees(self._yaw_target_rad), 2) % 360.0,
            "turning": self._yaw_is_settling(),
            "turn_commands": self._yaw_commands,
            "turn_speed_dps": round(self._yaw_speed_dps, 2),
            "max_turn_speed_dps": self.config.safety.max_angular_speed_dps,
        }

    def _reset_yaw_pivot(self) -> None:
        self._yaw_pivot_offset_xz = (0.0, 0.0)

    def _yaw_translation(self) -> tuple[float, float]:
        """返回叠加在整副骨架上、且始终受绝对中心包络约束的总平移。"""
        return self._yaw_pivot_offset_xz

    def _update_yaw_pivot_for_step(self, old_yaw: float, new_yaw: float) -> None:
        """调度器主动步进偏航时用当前局部 HMD XZ 作瞬时枢轴，并对**总平移**做软上限。

        旧实现只限制 offset，另行保存的 origin 项仍可随 yaw 产生最多约 1.7m 的平移；且补偿在
        行走/待机中很少衰减，会跨转向和跨目标累积。现在只有这一个总向量，绝对幅度被软限制在
        _PIVOT_TOTAL_LIMIT_M 以内；在极端偏心时 HMD 不再完全钉死，但骨架整体不会越转越远。
        """
        if abs(new_yaw - old_yaw) <= 1e-9 or not self._enabled:
            return
        pivot = self._output_frame.devices.get("hmd") or self._output_frame.devices.get("hip")
        if pivot is None:
            return
        px, _, pz = pivot.position
        old_x, old_z = _yaw_xz(px, pz, old_yaw)
        new_x, new_z = _yaw_xz(px, pz, new_yaw)
        ox, oz = self._yaw_pivot_offset_xz
        nx = ox + (old_x - new_x)
        nz = oz + (old_z - new_z)
        rad = math.hypot(nx, nz)
        if rad > 1e-9:
            # C1 径向软限幅：小偏移近似 1:1 保留，大偏移渐近收敛，不会出现边界处硬截断跳变。
            lim = _PIVOT_TOTAL_LIMIT_M
            limited = lim * math.tanh(rad / lim)
            scale = limited / rad
            if scale < 1.0:
                nx *= scale
                nz *= scale
        self._yaw_pivot_offset_xz = (nx, nz)

    def _recenter_offset_local_xz(self) -> tuple[float, float]:
        """返回把当前输出整体拉回追踪原点所需的**输入局部系**位移（追踪米）。

        输出 = R(yaw) * retarget_local + T。逆旋转回局部系后，残余 = retarget_root_offset
        + R(-yaw) * T；它的相反数就是 ARDY 回中步态应产生的局部根位移。"""
        rx, rz = getattr(self._frame, "root_offset_xz", (0.0, 0.0))
        tx, tz = self._yaw_translation()
        lx, lz = _yaw_xz(tx, tz, -self._yaw_rad)
        return float(rx) + lx, float(rz) + lz

    def offset_diagnostics(self) -> dict[str, float]:
        """供 body.snapshot 与 ARDY 回中控制使用的只读分层偏移诊断。"""
        rx, rz = getattr(self._frame, "root_offset_xz", (0.0, 0.0))
        tx, tz = self._yaw_translation()
        lx, lz = _yaw_xz(tx, tz, -self._yaw_rad)
        out_x, out_z = _yaw_xz(float(rx), float(rz), self._yaw_rad)
        return {
            "pivot_translation_xz": [float(tx), float(tz)],
            "pivot_translation_norm_m": float(math.hypot(tx, tz)),
            "pivot_limit_m": float(_PIVOT_TOTAL_LIMIT_M),
            "retarget_root_offset_xz": [float(rx), float(rz)],
            "pivot_local_xz": [float(lx), float(lz)],
            "recenter_local_xz": [float(rx) + float(lx), float(rz) + float(lz)],
            "output_root_offset_xz": [float(out_x) + float(tx), float(out_z) + float(tz)],
            "output_root_offset_norm_m": float(math.hypot(float(out_x) + float(tx), float(out_z) + float(tz))),
            "recenter_local_norm_m": float(math.hypot(float(rx) + float(lx), float(rz) + float(lz))),
        }

    def _advance_yaw(self, now: float) -> None:
        previous = self._yaw_last_tick
        self._yaw_last_tick = now
        dt = 1.0 / self.config.rate_hz if previous is None else max(0.0, now - previous)
        old_yaw = self._yaw_rad
        remaining = self._yaw_target_rad - self._yaw_rad
        if abs(remaining) <= 1e-6:
            self._yaw_rad = self._yaw_target_rad
            if self._yaw_hold_frames > 0:
                self._yaw_hold_frames -= 1
            if self._yaw_hold_frames == 0:
                self._yaw_speed_dps = float(self.config.safety.max_angular_speed_dps)
                self._yaw_smooth_profile = False
                self._yaw_ramp_elapsed = 0.0
            return
        eff_speed_dps = self._yaw_speed_dps
        if self._yaw_smooth_profile:
            # 起步 0.12 s 柔和加速（40% -> 100%）+ 末段 18° 平滑减速（100% -> 24%，最低 22°/s 确保有限时间精准落点），
            # 彻底取代一帧硬启停，同时与 ARDY 的预停提前量自然衔接。
            self._yaw_ramp_elapsed += dt
            scale_in = 0.40 + 0.60 * smoothstep(min(1.0, self._yaw_ramp_elapsed / 0.12))
            ease_out_rad = math.radians(18.0)
            if abs(remaining) < ease_out_rad:
                frac = abs(remaining) / ease_out_rad
                scale_out = 0.24 + 0.76 * frac
            else:
                scale_out = 1.0
            eff_speed_dps = max(22.0, self._yaw_speed_dps * min(scale_in, scale_out))
        step = math.radians(eff_speed_dps) * dt
        if step <= 0.0 or step >= abs(remaining):
            self._yaw_rad = self._yaw_target_rad
        else:
            self._yaw_rad += math.copysign(step, remaining)
        self._update_yaw_pivot_for_step(old_yaw, self._yaw_rad)

    def _apply_play_space_yaw(self) -> None:
        """把偏航和绕站位自转的平移一次性应用到所有设备。"""
        yaw = self._yaw_rad
        ox, oz = self._yaw_translation()
        has_yaw = abs(yaw) >= 1e-9
        has_off = abs(ox) >= 1e-9 or abs(oz) >= 1e-9
        if not has_yaw and not has_off:
            return
        rotation = (0.0, math.sin(yaw / 2.0), 0.0, math.cos(yaw / 2.0)) if has_yaw else None
        cos_y = math.cos(yaw) if has_yaw else 1.0
        sin_y = math.sin(yaw) if has_yaw else 0.0
        limit = self.config.safety.max_position_abs_m - 1e-6
        for device in self._output_frame.devices.values():
            x, y, z = device.position
            if has_yaw:
                x, z = x * cos_y + z * sin_y, -x * sin_y + z * cos_y
            if has_off:
                # 六个设备取共同余量，不能逐个夹紧手脚。
                ox = _limit_pivot_translation(x, ox, limit)
                oz = _limit_pivot_translation(z, oz, limit)
            device.position = (x, y, z)
            if rotation is not None:
                device.rotation = quat_multiply(rotation, device.rotation)
        if has_off:
            for device in self._output_frame.devices.values():
                x, y, z = device.position
                device.position = (x + ox, y, z + oz)

    def controller_input_snapshot(self) -> dict[str, Any]:
        """Return a cheap, JSON-safe view of the scheduler-owned input state."""
        return {
            "mode": self.config.input.primary,
            "axes": {side: {"x": round(x, 4), "y": round(y, 4)} for side, (x, y) in self._input_overlay.axes.items()},
            "buttons": {
                f"{side}:{button}": {"pressed": pressed, "value": round(value, 4)}
                for (side, button), (pressed, _expires, value) in self._input_overlay.buttons.items()
            },
            "release_metrics": {
                "count": self._input_release_count,
                "last_latency_ms": round(self._last_input_release_latency_ms, 3),
                "max_latency_ms": round(self._max_input_release_latency_ms, 3),
                "target_ms": self.config.input.emergency_release_ms,
            },
        }

    def _handle_stop(self, command: BodyCommand, now: float) -> None:
        self._clear_commands()
        with self._urgent_lock:
            self._pending_input_axes.clear()
            self._urgent_input_release = None
            self._input_release_requested_at = None
        self._input_overlay.clear()
        self._active = None
        self._drop_expression_overlays(now, "stopped")
        self._halt_yaw()
        neutralize_inputs(self._frame)
        self._state = "stopped_latched" if self._enabled else "disabled"
        self._safety_state = "stopped" if self._enabled else "normal"
        self._set_current_action(
            {"id": command.action_id, "name": "body_stop", "progress": 1.0},
            now,
            policy_kind=command.kind,
            policy_params=command.params,
        )

    def _start_expression_overlay(self, command: BodyCommand, now: float) -> None:
        gesture = str(command.params.get("gesture", ""))
        if gesture not in EXPRESSION_GESTURES:
            raise ValueError(f"unsupported expression gesture: {gesture}")
        intent = str(command.params.get("intent", ""))[:64] or None
        # One expression lane mirrors AnimationMixer's newest-action fade:
        # cancel the outgoing overlay, then blend the new delta over the live base.
        self._cancel_expression_overlays(now)
        overlay = ExpressionOverlay(
            action_id=command.action_id,
            gesture=gesture,
            side=str(command.params.get("side", "right")),
            energy=float(command.params.get("energy", 0.4)),
            started_at=now,
            duration_s=float(command.params.get("duration_ms", 1200)) / 1000.0,
            reference=self._frame.clone(),
            source="llm_intent",
            intent=intent,
        )
        self._expression_overlays.append(overlay)
        self._behavior.activate_overlay(
            action_id=command.action_id,
            kind=command.kind,
            now=now,
            params=command.params,
        )
        self._last_expression = {
            "id": command.action_id,
            "gesture": gesture,
            "intent": intent,
            "source": overlay.source,
            "side": overlay.side,
            "energy": round(overlay.energy, 3),
            "started_at_monotonic": now,
            "state": "moving",
        }

    def _drop_expression_overlays(self, now: float, outcome: str) -> None:
        for overlay in self._expression_overlays:
            self._behavior.finish_overlay(
                action_id=overlay.action_id,
                now=now,
                outcome=outcome,
            )
        self._expression_overlays.clear()

    def _cancel_expression_overlays(self, now: float, *, action_id: str | None = None) -> None:
        for overlay in self._expression_overlays:
            if (not action_id or overlay.action_id == action_id) and overlay.cancelled_at is None:
                overlay.cancelled_at = now

    def _sample_expression_motion(self, now: float) -> None:
        output = self._frame.clone()
        remaining: list[ExpressionOverlay] = []
        for overlay in self._expression_overlays:
            sampled, channels, weight = sample_expression(overlay, now, self.config.profile)
            output = apply_expression_overlay(output, overlay.reference, sampled, channels, weight)
            if not overlay.expired(now):
                remaining.append(overlay)
            else:
                outcome = "completed" if overlay.cancelled_at is None else "cancelled"
                self._behavior.finish_overlay(
                    action_id=overlay.action_id,
                    now=now,
                    outcome=outcome,
                )
                if self._last_expression and self._last_expression.get("id") == overlay.action_id:
                    self._last_expression["state"] = outcome
                    self._last_expression["ended_at_monotonic"] = now
        self._expression_overlays = remaining
        validate_frame(output, self.config.safety)
        self._output_frame = output

    def _sample_idle_relay(self) -> None:
        self._idle_relay_applied = False
        source = self._idle_frame_source
        if source is None or not self._enabled or self._state != "idle" or self._active is not None:
            return
        try:
            frame = source.latest_frame()
        except Exception as exc:
            self._idle_relay_error = f"idle VMC source failed: {exc}"
            return
        if frame is None:
            return
        try:
            validate_frame(frame, self.config.safety)
        except ValueError as exc:
            self._idle_relay_error = f"idle VMC frame rejected: {exc}"
            return
        self._frame = frame
        handoff = float(getattr(frame, "yaw_handoff_rad", 0.0) or 0.0)
        if math.isfinite(handoff) and abs(handoff) > 1e-9:
            # 原子接收来自 ARDY 的自由偏航过户：与帧内 align_theta 等量对冲，SteamVR 最终朝向变化严格为 0°。
            self._yaw_rad += handoff
            self._yaw_target_rad += handoff
            frame.yaw_handoff_rad = 0.0
        self._idle_relay_applied = True
        self._idle_relay_error = None

    def _start_target_motion(self, command: BodyCommand, now: float, target: FrameState, *, completion: str) -> None:
        start = self._frame.clone()
        requested = float(command.params.get("duration_ms", self.config.default_duration_ms)) / 1000.0
        duration = max(requested, self._minimum_safe_duration(start, target))
        self._active = ActiveMotion(
            action_id=command.action_id,
            name=command.kind,
            started_at=now,
            duration_s=duration,
            sampler=lambda progress, a=start, b=target: interpolate_frame(a, b, progress),
            completion=completion,
            normalized_params={**command.params, "applied_duration_ms": round(duration * 1000.0)},
        )
        self._state = "moving"
        self._set_current_action(
            {"id": command.action_id, "name": command.kind, "progress": 0.0},
            now,
            policy_kind=command.kind,
            policy_params=command.params,
        )

    def _start_reach_and_grab(self, command: BodyCommand, now: float) -> None:
        start = self._frame.clone()
        target_open = reach_target(self._frame, profile=self.config.profile, **{
            key: value for key, value in command.params.items() if key != "duration_ms"
        })
        target_grip = apply_hand_pose(target_open, side=command.params["side"], pose="grip", strength=1.0)
        validate_frame(target_grip, self.config.safety)
        self._cancel_expression_overlays(now)
        requested = command.params["duration_ms"] / 1000.0
        duration = max(requested, self._minimum_safe_duration(start, target_open))

        def sample(progress: float) -> FrameState:
            result = interpolate_frame(start, target_open, progress)
            if progress >= 0.85:
                grip_progress = (progress - 0.85) / 0.15
                return interpolate_frame(result, target_grip, grip_progress)
            return result

        self._active = ActiveMotion(
            action_id=command.action_id,
            name=command.kind,
            started_at=now,
            duration_s=duration,
            sampler=sample,
            completion="holding",
            normalized_params={**command.params, "applied_duration_ms": round(duration * 1000.0)},
        )
        self._state = "moving"
        self._set_current_action(
            {"id": command.action_id, "name": command.kind, "progress": 0.0},
            now,
            policy_kind=command.kind,
            policy_params=command.params,
        )
        callback = self._motion_started_callback
        if callback is not None:
            try:
                callback(command, duration)
            except Exception as exc:
                if self.logger:
                    self.logger.warning("motion-start callback failed: %s", exc)

    def _start_gesture(self, command: BodyCommand, now: float) -> None:
        start = self._frame.clone()
        duration = GESTURE_DURATIONS[command.params["name"]]
        # 手势预设与显式命令共用手臂/手部求解器，极端体型可能在轨迹中途越界。
        # 先预检关键轨迹点，让明显越界的坏手势提前拒绝；运行时校验负责兜底。
        minimum_duration = self._validate_gesture_trajectory(
            start,
            name=command.params["name"],
            side=command.params["side"],
            intensity=command.params["intensity"],
        )
        duration = max(duration, minimum_duration)
        self._cancel_expression_overlays(now)
        self._active = ActiveMotion(
            action_id=command.action_id,
            name=command.kind,
            started_at=now,
            duration_s=duration,
            sampler=lambda progress, base=start: gesture_frame(base, progress=progress, profile=self.config.profile, **command.params),
            completion="idle",
            normalized_params={**command.params, "applied_duration_ms": round(duration * 1000.0)},
        )
        self._state = "moving"
        self._set_current_action(
            {
                "id": command.action_id,
                "name": command.params["name"],
                "action_type": "gesture",
                "progress": 0.0,
            },
            now,
            policy_kind=command.kind,
            policy_params=command.params,
        )

    def _validate_gesture_trajectory(
        self,
        start: FrameState,
        *,
        name: str,
        side: str,
        intensity: float,
    ) -> float:
        """预检手势轨迹并返回满足速度限制所需的最小时长。"""
        # 五个关键进度点可以覆盖手势的主要分段，同时避免在实时线程中
        # 为一个序列重复计算数百个完整 FrameState；未采到的点由运行时校验兜底。
        progress_points = (0.0, 0.25, 0.5, 0.75, 1.0)
        minimum_duration = 1.0 / self.config.rate_hz
        previous: FrameState | None = None
        previous_progress = 0.0
        for progress in progress_points:
            current = gesture_frame(
                start,
                name=name,
                side=side,
                intensity=intensity,
                progress=progress,
                profile=self.config.profile,
            )
            validate_frame(current, self.config.safety)
            if previous is not None:
                progress_delta = max(progress - previous_progress, 1e-6)
                linear = max(
                    _distance(previous.devices[device].position, current.devices[device].position)
                    for device in previous.devices
                ) / (progress_delta * self.config.safety.max_linear_speed_mps)
                angular = max(
                    _quat_angle_deg(previous.devices[device].rotation, current.devices[device].rotation)
                    for device in previous.devices
                ) / (progress_delta * self.config.safety.max_angular_speed_dps)
                minimum_duration = max(minimum_duration, linear, angular)
            previous = current
            previous_progress = progress
        return minimum_duration

    def _start_sequence(self, command: BodyCommand, now: float) -> None:
        segments: list[SequenceSegment] = []
        current = self._frame.clone()
        offset = 0.0
        steps = command.params["steps"]
        gesture_cache: dict[tuple[str, str, float], tuple[FrameState, float]] = {}
        for _ in range(command.params["loop_count"]):
            for step in steps:
                kind = step["type"]
                start = current.clone()
                requested = step["duration_ms"] / 1000.0
                if kind == "wait":
                    target = start.clone()
                    duration = requested
                    sampler = lambda progress, base=start: base.clone()
                elif kind == "gesture":
                    target = start.clone()
                    gesture_key = (step["name"], step["side"], step["intensity"])
                    cached = gesture_cache.get(gesture_key)
                    if cached is not None and cached[0] == start:
                        minimum_duration = cached[1]
                    else:
                        minimum_duration = self._validate_gesture_trajectory(
                            start,
                            name=step["name"],
                            side=step["side"],
                            intensity=step["intensity"],
                        )
                        gesture_cache[gesture_key] = (start.clone(), minimum_duration)
                    duration = max(requested, minimum_duration)
                    sampler = lambda progress, base=start, spec=step: gesture_frame(
                        base,
                        name=spec["name"],
                        side=spec["side"],
                        intensity=spec["intensity"],
                        progress=progress,
                        profile=self.config.profile,
                    )
                else:
                    if kind == "arm_pose":
                        target = arm_pose_target(
                            start,
                            profile=self.config.profile,
                            **{key: value for key, value in step.items() if key not in {"type", "duration_ms"}},
                        )
                    elif kind == "hand":
                        target = apply_hand_pose(
                            start,
                            **{key: value for key, value in step.items() if key not in {"type", "duration_ms"}},
                        )
                    elif kind == "move_hand":
                        target = move_hand_target(
                            start,
                            profile=self.config.profile,
                            **{key: value for key, value in step.items() if key not in {"type", "duration_ms"}},
                        )
                    else:
                        raise ValueError(f"unsupported sequence step: {kind}")
                    validate_frame(target, self.config.safety)
                    duration = max(requested, self._minimum_safe_duration(start, target))
                    sampler = lambda progress, a=start, b=target: interpolate_frame(a, b, progress)
                segments.append(SequenceSegment(offset, duration, sampler, target.clone()))
                offset += duration
                current = target.clone()

        total_duration = max(offset, 1.0 / self.config.rate_hz)
        if total_duration > 30.0:
            raise CommandRejected("expanded sequence duration must not exceed 30000 ms")

        # 所有步骤已经展开并完成校验，此时再取消表达层动作，不会因命令拒绝而遗留半状态。
        self._cancel_expression_overlays(now)

        def sample(progress: float) -> FrameState:
            elapsed = min(total_duration, max(0.0, progress) * total_duration)
            for segment in segments:
                if elapsed <= segment.offset_s + segment.duration_s:
                    local = (elapsed - segment.offset_s) / max(segment.duration_s, 1e-6)
                    return segment.sampler(min(1.0, max(0.0, local)))
            return current.clone()

        self._active = ActiveMotion(
            action_id=command.action_id,
            name="sequence",
            started_at=now,
            duration_s=total_duration,
            sampler=sample,
            completion="holding",
            normalized_params={
                "step_count": len(steps),
                "loop_count": command.params["loop_count"],
                "applied_duration_ms": round(total_duration * 1000.0),
            },
        )
        self._state = "moving"
        self._set_current_action(
            {"id": command.action_id, "name": "sequence", "progress": 0.0, "step_count": len(steps)},
            now,
            policy_kind=command.kind,
            policy_params=command.params,
        )

    def _start_clip(self, command: BodyCommand, now: float) -> None:
        clip: NyaClip = command.params["_clip"]
        base = self._frame.clone()
        anchor = command.params["anchor"]
        if anchor:
            first_hmd = clip.frames[0].frame.devices["hmd"].position
            current_hmd = base.devices["hmd"].position
            offset_x = current_hmd[0] - first_hmd[0]
            offset_z = current_hmd[2] - first_hmd[2]
        else:
            offset_x = 0.0
            offset_z = 0.0
        first = sample_clip(clip, 0.0, base=base, offset_x=offset_x, offset_z=offset_z)
        last = sample_clip(clip, clip.duration_s, base=base, offset_x=offset_x, offset_z=offset_z)
        validate_frame(first, self.config.safety)
        validate_frame(last, self.config.safety)
        self._cancel_expression_overlays(now)

        requested_transition = command.params["transition_ms"] / 1000.0
        transition_in = max(requested_transition, self._minimum_safe_duration(base, first))
        speed = command.params["speed"]
        loops = command.params["loop_count"]
        playback_duration = 0.0 if clip.is_pose else (clip.duration_s / speed) * loops
        restore_after = command.params["restore_after"]
        transition_out = max(requested_transition, self._minimum_safe_duration(last, base)) if restore_after else 0.0
        total_duration = max(transition_in + playback_duration + transition_out, 1.0 / self.config.rate_hz)

        def sample(progress: float) -> FrameState:
            elapsed = min(total_duration, max(0.0, progress) * total_duration)
            if elapsed < transition_in:
                return interpolate_frame(base, first, elapsed / max(transition_in, 1e-6))
            elapsed -= transition_in
            if playback_duration > 0.0 and elapsed < playback_duration:
                source_time = elapsed * speed
                local_time = source_time % clip.duration_s
                return sample_clip(clip, local_time, base=base, offset_x=offset_x, offset_z=offset_z)
            if restore_after:
                elapsed = max(0.0, elapsed - playback_duration)
                return interpolate_frame(last, base, min(1.0, elapsed / max(transition_out, 1e-6)))
            return last.clone()

        action_name = "semantic_clip" if command.kind == "semantic_clip" else "play_clip"
        semantic_fields = {
            key: copy.deepcopy(command.params[key])
            for key in ("semantic_intent", "intent_label", "motion_source", "motion_label", "source_name")
            if key in command.params
        }
        self._active = ActiveMotion(
            action_id=command.action_id,
            name=action_name,
            started_at=now,
            duration_s=total_duration,
            sampler=sample,
            completion="idle" if restore_after else "holding",
            normalized_params={
                "clip_name": clip.name,
                "speed": speed,
                "loop_count": loops,
                "anchor": anchor,
                "restore_after": restore_after,
                "applied_transition_ms": round(transition_in * 1000.0),
                "applied_duration_ms": round(total_duration * 1000.0),
                **semantic_fields,
            },
        )
        self._state = "moving"
        self._set_current_action(
            {
                "id": command.action_id,
                "name": action_name,
                "clip_name": clip.name,
                "progress": 0.0,
                **semantic_fields,
            },
            now,
            policy_kind=command.kind,
            policy_params=command.params,
        )

    def _sample_active_motion(self, now: float) -> None:
        motion = self._active
        if motion is None:
            return
        progress = min(1.0, max(0.0, (now - motion.started_at) / max(motion.duration_s, 1e-6)))
        sampled = motion.sampler(progress)
        try:
            validate_frame(sampled, self.config.safety)
        except ValueError as exc:
            # 轨迹预检采用有限采样点，运行时仍必须把未采到的越界帧当作普通拒绝，
            # 不能让一个坏动作把整个实时调度器锁死。保留上一帧合法姿态并结束动作。
            self._output_frame = self._frame.clone()
            self._active = None
            self._state = "holding"
            self._clear_current_action(now, "rejected")
            self._behavior.reject(
                action_id=motion.action_id,
                kind=motion.name,
                now=now,
                reason=str(exc),
            )
            if self.logger:
                self.logger.warning("body motion rejected during sampling (%s): %s", motion.name, exc)
            return
        self._frame = sampled
        if self._current_action is not None:
            self._current_action["progress"] = round(progress, 4)
            self._current_action["params"] = motion.normalized_params
        if progress < 1.0:
            return
        self._active = None
        if motion.completion == "disable":
            self._disable_frames_remaining = 6
            self._state = "moving"
        elif motion.completion == "holding":
            self._state = "holding"
        else:
            self._state = "idle"
            self._clear_current_action(now, "completed")

    @staticmethod
    def _action_descriptor(action: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not action:
            return None
        descriptor = {
            key: copy.deepcopy(action[key])
            for key in (
                "id", "name", "action_type", "clip_name", "progress", "step_count",
                "semantic_intent", "intent_label", "motion_source", "motion_label", "source_name",
            )
            if key in action
        }
        params = action.get("params")
        if isinstance(params, dict):
            for key in (
                "side", "pose", "name", "clip_name", "loop_count", "speed",
                "semantic_intent", "intent_label", "motion_source", "motion_label", "source_name",
            ):
                if key in params:
                    descriptor[key] = copy.deepcopy(params[key])
        return descriptor

    def _set_current_action(
        self,
        action: Dict[str, Any],
        now: float,
        *,
        policy_kind: str,
        policy_params: Mapping[str, Any] | None = None,
    ) -> None:
        action.setdefault("started_at_monotonic", now)
        previous = self._action_descriptor(self._current_action)
        if previous is not None:
            previous["outcome"] = "interrupted"
            previous["ended_at_monotonic"] = now
            self._previous_action = previous
        self._transition = {
            "from": previous,
            "to": self._action_descriptor(action),
            "started_at_monotonic": now,
        }
        self._current_action = action
        self._behavior.activate_base(
            action_id=str(action.get("id", "")),
            kind=policy_kind,
            now=now,
            params=policy_params,
        )

    def _clear_current_action(self, now: float, outcome: str) -> None:
        action_id = str(self._current_action.get("id", "")) if self._current_action else None
        previous = self._action_descriptor(self._current_action)
        if previous is not None:
            previous["outcome"] = outcome
            previous["ended_at_monotonic"] = now
            self._previous_action = previous
            self._transition = {
                "from": previous,
                "to": None,
                "started_at_monotonic": now,
            }
        self._current_action = None
        self._behavior.finish_base(action_id=action_id, now=now, outcome=outcome)

    def _minimum_safe_duration(self, start: FrameState, target: FrameState) -> float:
        linear = max(
            _distance(start.devices[name].position, target.devices[name].position)
            for name in start.devices
        ) / self.config.safety.max_linear_speed_mps
        angular = max(
            _quat_angle_deg(start.devices[name].rotation, target.devices[name].rotation)
            for name in start.devices
        ) / self.config.safety.max_angular_speed_dps
        return max(linear, angular, 1.0 / self.config.rate_hz)

    def _send_current_frame(self, now: float) -> None:
        if self._transport is None:
            raise RuntimeError("UDP transport is not initialized")
        try:
            payload = encode_frame(self._output_frame, self.config.safety)
            self._transport.send(payload, (self.config.host, self.config.port))
        except Exception:
            self._send_failures += 1
            raise
        if self._last_send_at is not None:
            self._send_intervals.append(max(0.0, now - self._last_send_at))
        self._last_send_at = now
        self._sent_packets += 1

    def _send_head_frame(self, now: float) -> None:
        """只推 HMD 的部分帧，用于身体输出关闭时的转向。"""
        if self._transport is None:
            raise RuntimeError("UDP transport is not initialized")
        try:
            payload = encode_head_frame(self._output_frame.devices["hmd"], self.config.safety)
            self._transport.send(payload, (self.config.host, self.config.port))
        except Exception:
            self._send_failures += 1
            raise
        if self._last_send_at is not None:
            self._send_intervals.append(max(0.0, now - self._last_send_at))
        self._last_send_at = now
        self._sent_packets += 1

    def _enter_fault(self, exc: Exception) -> None:
        now = self._clock()
        self._error_count += 1
        self._last_error = f"{type(exc).__name__}: {exc}"
        self._active = None
        self._drop_expression_overlays(now, "faulted")
        self._frame = neutral_frame()
        self._output_frame = self._frame.clone()
        self._reset_yaw_pivot()
        self._input_overlay.clear()
        # 就地停转，而不是回到 yaw 0：故障时把镜头甩回原点比停下更吓人，而且
        # 继续朝目标推进会让每一帧都重新触发这个异常。
        self._halt_yaw()
        neutralize_inputs(self._frame)
        self._state = "fault_latched" if self._enabled else "disabled"
        self._safety_state = "fault" if self._enabled else "normal"
        self._clear_current_action(now, "faulted")
        self._clear_commands()
        if self.logger:
            self.logger.exception("AnyaDance scheduler entered fail-safe state: %s", exc)

    def _shutdown_output(self, period: float) -> None:
        if self._enabled and self._transport is not None:
            self._input_overlay.clear()
            self._frame = neutral_frame()
            self._output_frame = self._frame.clone()
            self._reset_yaw_pivot()
            # 中立的是身体姿势，不是朝向：不叠 yaw 会把镜头甩回会话起点。
            self._apply_play_space_yaw()
            for _ in range(6):
                try:
                    self._send_current_frame(self._clock())
                except Exception as exc:
                    self._last_error = f"shutdown send failed: {exc}"
                    break
                self._sleep(period)
        self._enabled = False
        self._active = None
        now = self._clock()
        self._drop_expression_overlays(now, "shutdown")
        self._state = "shutdown"
        self._clear_current_action(now, "shutdown")
        if self._transport is not None:
            try:
                self._transport.close()
            except Exception:
                pass
        self._publish_snapshot()

    def _clear_commands(self) -> None:
        with self._urgent_lock:
            self._pending_input_axes.clear()
        while True:
            try:
                self._commands.get_nowait()
            except queue.Empty:
                return
            else:
                self._commands.task_done()

    @staticmethod
    def _selected_sides(side: str) -> tuple[str, ...]:
        return ("left", "right") if side == "both" else (side,)

    @staticmethod
    def _direction_label(azimuth_deg: float) -> str:
        if -45.0 <= azimuth_deg <= 45.0:
            return "forward"
        if 45.0 < azimuth_deg < 135.0:
            return "right"
        if -135.0 < azimuth_deg < -45.0:
            return "left"
        return "backward"

    @staticmethod
    def _elevation_label(elevation_deg: float) -> str:
        if elevation_deg < 30.0:
            return "lowered"
        if elevation_deg < 70.0:
            return "low"
        if elevation_deg <= 110.0:
            return "horizontal"
        if elevation_deg < 155.0:
            return "raised"
        return "overhead"

    @staticmethod
    def _hand_pose(controller: Any) -> str:
        bends = controller.finger_bends
        values = tuple(float(bends.get(name, 0.0)) for name in ("thumb", "index", "middle", "ring", "pinky"))
        if controller.grip_click or controller.grip_value >= 0.75:
            return "grip"
        if values[1] < 0.3 and min(values[2:]) > 0.6:
            return "point"
        average = sum(values) / len(values)
        if average < 0.15:
            return "open"
        if average > 0.8:
            return "fist"
        return "partially_closed"

    @staticmethod
    def _quat_to_euler_deg(quat: tuple[float, float, float, float]) -> Dict[str, float]:
        x, y, z, w = quat
        sin_pitch = 2.0 * (w * x + y * z)
        cos_pitch = 1.0 - 2.0 * (x * x + y * y)
        pitch = math.atan2(sin_pitch, cos_pitch)
        sin_yaw = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
        yaw = math.asin(sin_yaw)
        sin_roll = 2.0 * (w * z + x * y)
        cos_roll = 1.0 - 2.0 * (y * y + z * z)
        roll = math.atan2(sin_roll, cos_roll)
        return {
            "pitch_deg": round(math.degrees(pitch), 1),
            "yaw_deg": round(math.degrees(yaw), 1),
            "roll_deg": round(math.degrees(roll), 1),
        }

    def _semantic_pose(self) -> Dict[str, Any]:
        frame = self._output_frame
        hmd = frame.devices["hmd"]
        pose: Dict[str, Any] = {"head": self._quat_to_euler_deg(hmd.rotation)}
        for side, sign in (("left", -1.0), ("right", 1.0)):
            shoulder = (
                hmd.position[0] + sign * self.config.profile.shoulder_width_m / 2.0,
                hmd.position[1] - self.config.profile.shoulder_drop_m,
                hmd.position[2],
            )
            hand = frame.devices[f"{side}_controller"].position
            vector = tuple(hand[index] - shoulder[index] for index in range(3))
            distance = max(_distance(hand, shoulder), 1e-9)
            elevation = math.degrees(math.acos(max(-1.0, min(1.0, -vector[1] / distance))))
            azimuth = math.degrees(math.atan2(vector[0], -vector[2]))
            controller = frame.controllers[f"{side}_controller"]
            pose[f"{side}_arm"] = {
                "elevation_deg": round(elevation, 1),
                "azimuth_deg": round(azimuth, 1),
                "reach": round(distance / self.config.profile.arm_length_m, 2),
                "elevation": self._elevation_label(elevation),
                "direction": self._direction_label(azimuth),
                "hand_position_m": {"x": round(hand[0], 3), "y": round(hand[1], 3), "z": round(hand[2], 3)},
            }
            pose[f"{side}_hand"] = {
                "pose": self._hand_pose(controller),
                "rotation": self._quat_to_euler_deg(frame.devices[f"{side}_controller"].rotation),
                "rotation_xyzw": [
                    round(float(value), 5)
                    for value in frame.devices[f"{side}_controller"].rotation
                ],
                "grip_engaged": bool(controller.grip_click),
                "grip_value": round(float(controller.grip_value), 3),
                "finger_bends": {key: round(float(value), 3) for key, value in controller.finger_bends.items()},
            }
        return pose

    def _motion_awareness(self, now: float) -> Optional[Dict[str, Any]]:
        action = self._action_descriptor(self._current_action)
        if action is None:
            return None
        motion = self._active
        started_at = float(self._current_action.get("started_at_monotonic", now))
        if motion is not None and motion.action_id == action.get("id"):
            duration = motion.duration_s
            elapsed = min(duration, max(0.0, now - motion.started_at))
            remaining = max(0.0, duration - elapsed)
        else:
            params = self._current_action.get("params", {})
            duration = float(params.get("applied_duration_ms", 0.0)) / 1000.0 if isinstance(params, dict) else 0.0
            elapsed = duration if self._state in {"holding", "stopped_latched"} else max(0.0, now - started_at)
            remaining = 0.0
        name = str(action.get("name", "unknown"))
        if name == "semantic_clip":
            source = "semantic_vmd"
        elif name == "play_clip":
            source = "preset_clip"
        elif name == "sequence":
            source = "sequence"
        elif action.get("action_type") == "gesture" or name in {"wave", "nod", "bow"}:
            source = "gesture"
        elif name in {"body_stop", "enable", "disable", "reset", "cancel"}:
            source = "system"
        else:
            source = "pose_command"
        return {
            **action,
            "source": source,
            "phase": self._state,
            "elapsed_seconds": round(elapsed, 3),
            "remaining_seconds": round(remaining, 3),
            "duration_seconds": round(duration, 3),
            "completed": motion is None and self._state in {"holding", "idle", "stopped_latched", "disabled"},
        }

    def _awareness_summary(self, motion: Optional[Dict[str, Any]], pose: Dict[str, Any]) -> str:
        if not self._enabled:
            return "身体输出未启用。"
        if self._state == "fault_latched":
            return "身体输出处于故障锁定，正在发送安全姿态。"
        if self._state == "stopped_latched":
            prefix = "身体已急停并冻结当前姿态，控制器输入已释放。"
        elif motion:
            label = motion.get("clip_name") or motion.get("name")
            if self._state == "moving":
                prefix = f"正在执行“{label}”，进度 {float(motion.get('progress', 0.0)) * 100:.0f}%。"
            elif self._state == "holding":
                prefix = f"“{label}”已到达目标，正在保持该姿态。"
            else:
                prefix = f"当前动作是“{label}”。"
        elif self._expression_overlays:
            label = self._expression_overlays[-1].gesture
            prefix = f"正在执行低强度“{label}”表达动作。"
        elif self._idle_relay_applied:
            prefix = "正在中转 N.E.K.O 宿主的 VMC 待机姿态。"
        else:
            prefix = "身体输出已启用，当前没有进行中的动作。"
        elevation_cn = {"lowered": "下垂", "low": "低位", "horizontal": "水平", "raised": "抬起", "overhead": "举过头顶"}
        direction_cn = {"forward": "向前", "right": "向右", "left": "向左", "backward": "向后"}
        hand_cn = {"open": "张开", "fist": "握拳", "grip": "抓握", "point": "指向", "partially_closed": "半握"}
        parts = []
        for side, side_cn in (("left", "左"), ("right", "右")):
            arm = pose[f"{side}_arm"]
            hand = pose[f"{side}_hand"]
            parts.append(
                f"{side_cn}臂{elevation_cn[arm['elevation']]}{direction_cn[arm['direction']]}，"
                f"{side_cn}手{hand_cn[hand['pose']]}"
            )
        return prefix + " " + "；".join(parts) + "。"

    def _idle_relay_snapshot(self) -> Dict[str, Any]:
        source = self._idle_frame_source
        if source is None:
            status: Dict[str, Any] = {
                "enabled": self.config.vmc_idle.enabled,
                "listen_address": f"{self.config.vmc_idle.listen_host}:{self.config.vmc_idle.listen_port}",
                "connection": "unknown",
                "source_available": False,
            }
        else:
            try:
                status = dict(source.snapshot())
            except Exception as exc:
                status = {
                    "enabled": self.config.vmc_idle.enabled,
                    "listen_address": f"{self.config.vmc_idle.listen_host}:{self.config.vmc_idle.listen_port}",
                    "connection": "error",
                    "source_available": False,
                    "last_error": f"idle VMC status failed: {exc}",
                }
        status["applied"] = self._idle_relay_applied
        if self._idle_relay_error:
            status["frame_error"] = self._idle_relay_error
        return status

    def _build_awareness(self, now: float, behavior: Dict[str, Any], idle_relay: Dict[str, Any]) -> Dict[str, Any]:
        pose = self._semantic_pose()
        motion = self._motion_awareness(now)
        return {
            "motion": motion,
            "expression_overlays": [
                {
                    "id": overlay.action_id,
                    "gesture": overlay.gesture,
                    "intent": overlay.intent,
                    "source": overlay.source,
                    "side": overlay.side,
                    "energy": round(overlay.energy, 3),
                    "progress": round(overlay.progress(now), 4),
                }
                for overlay in self._expression_overlays
            ],
            "previous_action": copy.deepcopy(self._previous_action),
            "transition": copy.deepcopy(self._transition),
            "behavior": behavior,
            "idle_relay": idle_relay,
            "pose": pose,
            "summary": self._awareness_summary(motion, pose),
            "updated_at_monotonic": now,
        }

    def _publish_snapshot(self) -> None:
        now = self._clock()
        actual_hz = 0.0
        if self._send_intervals:
            mean_interval = sum(self._send_intervals) / len(self._send_intervals)
            actual_hz = 1.0 / mean_interval if mean_interval > 0 else 0.0
        behavior = self._behavior.snapshot(runtime_state=self._state, now=now)
        behavior_base = behavior.get("base") if isinstance(behavior, Mapping) else None
        behavior_base_mode = (
            str(behavior_base.get("mode", "")) if isinstance(behavior_base, Mapping) else ""
        )
        idle_relay = self._idle_relay_snapshot()
        transport = self._transport
        local_port = transport.local_port if transport is not None else None
        snapshot = {
            "state": self._state,
            "safety_state": self._safety_state,
            "output_enabled": self._enabled,
            "heading": self._heading_snapshot(),
            "udp": {
                "target": f"{self.config.host}:{self.config.port}",
                "connected": "unknown",
                "local_port": local_port,
                "last_send_at_monotonic": self._last_send_at,
                "sent_packets": self._sent_packets,
                "send_failures": self._send_failures,
            },
            "current_action": copy.deepcopy(self._current_action),
            "awareness": self._build_awareness(now, behavior, idle_relay),
            "queue_length": self._commands.qsize() + (1 if self._urgent_stop is not None else 0),
            "arms": copy.deepcopy(self._arm_state),
            "hands": copy.deepcopy(self._hand_state),
            "expression_motion": {
                "active": [
                    {
                        "id": overlay.action_id,
                        "gesture": overlay.gesture,
                        "intent": overlay.intent,
                        "source": overlay.source,
                        "side": overlay.side,
                        "energy": round(overlay.energy, 3),
                        "progress": round(overlay.progress(now), 4),
                        "cancelled": overlay.cancelled_at is not None,
                    }
                    for overlay in self._expression_overlays
                ],
                "last": copy.deepcopy(self._last_expression),
            },
            "idle_relay": idle_relay,
            "behavior": behavior,
            "metrics": {
                "actual_hz": round(actual_hz, 2),
                "skipped_frames": self._skipped_frames,
                "last_lateness_ms": round(self._last_lateness_ms, 3),
                "max_lateness_ms": round(self._max_lateness_ms, 3),
                **self._timing.snapshot(),
            },
            "last_error": self._last_error,
            "error_count": self._error_count,
            "concurrent_sender_detection": "unsupported",
            "controller_input": self.controller_input_snapshot(),
            "offset_diagnostics": self.offset_diagnostics(),
        }
        control = _ControlState(self._state, self._safety_state, behavior_base_mode)
        with self._snapshot_lock:
            self._snapshot = snapshot
            self._control = control
        self._last_snapshot_at = now

    def _publish_snapshot_if_due(self, now: float) -> None:
        """Publish telemetry without adding deep-copy work to every frame."""
        if self._last_snapshot_at is None or now - self._last_snapshot_at >= self._snapshot_interval_s:
            self._publish_snapshot()
