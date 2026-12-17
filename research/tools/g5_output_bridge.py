# -*- coding: utf-8 -*-
r'''G5 输出桥：把 ``G5Runtime.act()`` 的动作字典接到仓库既有的 HMD + OSC 两条通道。

这一层只做「动作 -> 下发」的翻译与安全闸门，不含任何策略/推理逻辑，也不修改任何既有模块。
依赖面严格限定为：Python 标准库 + 仓库既有纯 Python 模块
（``config`` / ``model`` / ``motion`` / ``osc`` / ``protocol``）。**零 torch / transformers /
cv2 / numpy 依赖**，因此主 ``.venv``(Py3.12) 与 ``.venv_xpu``(Py3.14) 里都能直接 import。

两条通道
--------
**模式 A：直连（默认，独立可用）—— ``DirectHmdOscSink``**

    自己持有两个 socket，完全不经后端进程：

    * HMD 通道：``protocol.encode_head_frame(DeviceState, SafetyConfig)`` 编出**只含 hmd**
      的部分帧，UDP 发到 ``127.0.0.1:39570``（AnyaDance 驱动监听口）。协议允许发送方少报
      设备，驱动会为省略的设备保留上一次位姿，所以这条通道只推头部、不会把角色拽成
      T Pose。六点骨骼帧完全不需要。
    * OSC 通道：``osc.VrchatOscBridge`` 下发 ``/input/Vertical``（前进/后退）与
      ``/input/Horizontal``（横移），UDP 发到 ``127.0.0.1:9000``（VRChat 的 OSC 输入口）。
      轴向名用 ``osc._AXIS_ADDRESSES`` 里的 ``move_vertical`` / ``move_horizontal``。

    转向**走虚拟 HMD 的 yaw**（整个 play space 一起转），不走 ``/input/LookHorizontal``：
    VR 模式下后者是死路（见 ``backend/service.py`` 的 ``set_turn``，约 3679-3688 行），
    发包会回 ``accepted: true`` 却什么都不动。

**模式 B：转发到主后端 HTTP API —— ``BackendHttpSink``**

    把同样的动作翻译成 ``POST /osc/turn``、``POST /osc/locomotion``、
    ``POST /osc/stop_movement`` 三个路由（``backend/process.py`` 约 509-525 行），交给已经
    跑着的 ``backend/service.py`` 去驱动调度器与 OSC 桥。适合「后端已经在跑」的部署形态，
    代价是**多一跳 HTTP、且模式 B 无法控制 pitch**（见下）。

符号约定（2026-12-14 在真实代码上用 ``.venv/Scripts/python.exe`` 实测，不是推断）
--------------------------------------------------------------------------------
    euler_rotation(pitch_deg=+10) -> fy_pitch=-10.00  scheduler_pitch=+10.00  forward_y=+0.1736  -> 抬头看天
    euler_rotation(pitch_deg=-10) -> fy_pitch=+10.00  scheduler_pitch=-10.00  forward_y=-0.1736  -> 低头看地
    euler_rotation(yaw_deg=+30)   -> scheduler_yaw=+30.00  fwd=(-0.500, 0.000, -0.866)

由这三行锁死四条结论（本模块的注释与自测都按它写，不要推翻）：

1. ``motion.euler_rotation(pitch_deg=+D)`` 的效果是**抬头（向上看）**；
   ``scheduler.BodyScheduler._quat_to_euler_deg`` 回报的 ``pitch_deg`` 与该输入**同号**。
2. G5 的 ``y_mille > 0`` 是**低头（往下看）**（官方 ``Y>0 means move down``，见
   ``g5_protocol.py`` 的 ``Y5_TO_MILLE`` 与 ``encode_y5`` 注释）。
   所以 **HMD 的 ``euler_rotation(pitch_deg=)`` 参数 = ``-g5.pitch_deg``**。
   这是一次**真正的符号反转**：G5 正 = 低头，euler 正 = 抬头。
3. G5 的 ``x_mille > 0`` 是**右转**；而 scheduler 的 ``correction_deg`` / ``delta_deg``
   **正值 = 左转（CCW）**。所以 ``correction_deg = -yaw_deg``。``g5_runtime._physics``
   已经算好了 ``correction_deg`` 字段，这里**直接用，不要再取一次负**（取两次等于没取）。
   只有该字段缺失时才回退到 ``-yaw_deg``。
4. ``scheduler._apply_play_space_yaw`` 用 ``yaw=+30`` 把 ``(0,0,-1)`` 旋到 ``(-0.5,0,-0.866)``，
   即世界系下看向 -X 侧 —— 与「左转」一致，证明 scheduler 的 yaw 正方向 = 左转。
   本模块累加出的 HMD yaw 直接喂 ``euler_rotation(yaw_deg=)``，正方向同样是左转。

安全门（缺一不可）
------------------
* ``dry_run=True`` 是**默认值**。dry run 下**一个真实 UDP 包都不发、socket 都不创建**，
  只把「本来要发什么」记进 ``last_commands``，并返回 ``{'dry_run': True, 'commands': [...]}``。
* HMD pitch **硬限幅** ``[-pitch_limit_deg, +pitch_limit_deg]``（默认 ±45 度）。
* HMD 帧按 ``rate_hz``（默认 60 Hz）由后台线程**持续重发**：驱动只保留最后收到的一帧，
  别的发送端（AnyaDance UI、探针脚本）插一帧中立姿态就会把朝向顶回去，必须持续压住。
* ``emergency_stop()``：立刻下发 ``/input/Vertical=0.0``、``/input/Horizontal=0.0``、
  停掉 HMD 重发线程并置 ``estop``，循环锁死到显式 ``resume()``。
* **看门狗**：``send()`` 间隔超过 ``watchdog_timeout_s``（由后台线程巡检，不需要别人再调
  一次 ``send`` 才会发现）或连续错误 >= ``watchdog_max_errors``，自动 halt 释放移动键，
  绝不卡在「一直按着 W」的状态。看门狗触发的 halt **不**永久锁死，``resume()`` 可解除；
  ``emergency_stop()`` 才会锁死（``status()['locked']`` 区分这两者）。

模式 B 的能力边界（**有意如此，不粉饰**）
----------------------------------------
主后端只有摇杆语义的 ``/osc/turn``，没有 HMD pitch 通道，所以 ``BackendHttpSink``：

* 任何 pitch 下发都返回 ``{'ok': False, 'reason': 'backend_has_no_hmd_pitch'}``，
  ``reset_pitch()`` 同样返回这一条 —— 不假装成功；
* 转向按 ``horizontal = correction_deg / (TURN_SPEED_DPS * duration_s)`` 换算成摇杆值
  （``TURN_SPEED_DPS = 180.0``，即 ``backend/service.py:125``），方向与服务同号（正 = 左转）；
* ``duration_ms`` 由服务端钳在 ``[100, 10000]``（``backend/service.py:79-80``），
  100 ms 下限意味着最小可表达转角约 18 度，比它更小的修正会被这个下限放大，调用方需自知。

用法
----
    from g5_output_bridge import OutputBridge

    bridge = OutputBridge(mode='direct', dry_run=True)   # dry_run 是默认值
    bridge.send(runtime.act(rgb))                        # runtime.act() 的返回原样传入
    bridge.emergency_stop()                              # 出事就按这个
    bridge.close()
'''
from __future__ import annotations

import json
import math
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Mapping

# ------------------------------------------------------------------ 仓库模块引导
#
# 仓库根目录名 ``n.e.k.o_plugin_vrc_body`` 含点、不是合法标识符，所以根级模块
# （config.py / model.py / motion.py / osc.py / protocol.py）只能作为
# ``neko_anyadance_body`` 的**子模块**导入——它们内部写的是 ``from .config import ...``
# 这种相对导入。这里复用 ``tests/_bootstrap.py`` 与
# ``research/tools/stereo_scale_calibration.py`` 的同一招：造一个合成包，``__path__``
# 指向仓库根，且**刻意不执行根 __init__.py**（那会把整个 N.E.K.O 插件 SDK 入口拉进来，
# 本模块不需要，也不该依赖）。
_REPO_ROOT = Path(__file__).resolve().parents[2]

if 'neko_anyadance_body' not in sys.modules:
    _pkg = types.ModuleType('neko_anyadance_body')
    _pkg.__doc__ = '合成包：__path__ 指向仓库根，供 research/ 下的工具导入根级模块。'
    _pkg.__path__ = [str(_REPO_ROOT)]  # type: ignore[attr-defined]
    sys.modules['neko_anyadance_body'] = _pkg

from neko_anyadance_body.config import SafetyConfig, VrchatOscConfig  # noqa: E402
from neko_anyadance_body.model import DeviceState  # noqa: E402
from neko_anyadance_body.motion import euler_rotation  # noqa: E402
from neko_anyadance_body.osc import VrchatOscBridge  # noqa: E402
from neko_anyadance_body.protocol import encode_head_frame  # noqa: E402

# ------------------------------------------------------------------ 常量
# AnyaDance 驱动默认监听口（UDP，只认 encode_head_frame / encode_frame 编出的 JSON）。
HMD_HOST_DEFAULT = '127.0.0.1'
HMD_PORT_DEFAULT = 39570
# VRChat 的 OSC 输入口（VRChat 自己 listen，我们往里发）。
OSC_HOST_DEFAULT = '127.0.0.1'
OSC_PORT_DEFAULT = 9000

# 主后端的摇杆语义换算系数，抄自 ``backend/service.py:125`` 的 ``TURN_SPEED_DPS``：
# 那里是 ``delta_deg = horizontal * TURN_SPEED_DPS * (duration_ms / 1000)``，
# 这里反解成 ``horizontal = correction_deg / (TURN_SPEED_DPS * duration_s)``。
# 抄常量而不是 import service：service.py 会拉进 cv2/numpy/调度器整条链，与本模块的
# 「零重依赖」约束冲突；而写错这个数的表现是「转的角度差一个系数」，自测会挡。
TURN_SPEED_DPS = 180.0
# 服务端对 duration_ms 的硬边界（``backend/service.py:79-80``）。模式 B 必须自己先钳，
# 越界请求会被服务端整条拒绝，表现为「发了但没转」。
BACKEND_DURATION_MIN_MS = 100
BACKEND_DURATION_MAX_MS = 10000

# 一次 send 在下发通道里保持多久。G5 一拍 200 ms，hold 超过它没意义（下一拍会覆盖），
# 但也不能太小：osc 的 set_axes 要求非零值必须配正的 duration_s。
DEFAULT_HOLD_MS = 200
MAX_HOLD_MS = 5000

DEFAULT_WATCHDOG_MAX_ERRORS = 5
DEFAULT_WATCHDOG_TIMEOUT_S = 1.0
DEFAULT_LOG_SIZE = 200

# 虚拟 HMD 的位置：与 ``model.neutral_frame()`` 的 hmd 一致。只转头、不挪位，
# 所以位置是常量；room-scale 偏移在这个部署形态下不存在（完全虚拟模式）。
HMD_POSITION = (0.0, 1.50, 0.0)



# ------------------------------------------------------------------ 小工具
def _finite(value: Any, default: float = 0.0) -> float:
    '''把任意输入读成有限浮点；bool / None / NaN / Inf 一律退回 default。

    动作字典来自模型输出，字段缺失或写坏都必须**当作 0**（安全侧）：NaN 一旦流进
    四元数，``protocol._validate_device_pose`` 会直接抛，那一拍整个帧就丢了。
    '''
    if isinstance(value, bool) or value is None:
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return numeric if math.isfinite(numeric) else default


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _quat_to_euler_deg(quat: tuple[float, float, float, float]) -> dict[str, float]:
    '''与 ``scheduler.BodyScheduler._quat_to_euler_deg`` 逐字同口径的解算。

    故意**复制**而不 import scheduler：``scheduler.py`` 会把 behavior / nya /
    expression_motion / protocol 整条链拉进来（且要 ``PluginConfig`` 才能用），
    对一个「只要 20 行三角函数」的桥接层来说依赖面太大。自测里用真 scheduler 对拍。
    '''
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
        'pitch_deg': round(math.degrees(pitch), 1),
        'yaw_deg': round(math.degrees(yaw), 1),
        'roll_deg': round(math.degrees(roll), 1),
    }


def _quat_rotate(quat: tuple[float, float, float, float],
                 vector: tuple[float, float, float] = (0.0, 0.0, -1.0),
                 ) -> tuple[float, float, float]:
    '''把向量按四元数旋过去。只用于验证朝向，不下发。'''
    x, y, z, w = quat
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _pick_axis(action: Mapping[str, Any], *names: str, default: float = 0.0) -> float:
    '''按优先级取第一个存在的字段名（便于接不同版本的 act() 返回）。'''
    for name in names:
        if name in action:
            return _finite(action.get(name), default)
    return default


def _extract_command(action: Mapping[str, Any], *, pitch_limit_deg: float) -> dict[str, Any]:
    '''把 ``G5Runtime.act()`` 的返回翻译成通道无关的「标准指令」。

    **符号的唯一翻转点就在这里**，下游两个 sink 都吃这个字典，不许各自再翻一次：

    * ``hmd_pitch_deg = -g5.pitch_deg`` —— G5 正 = 低头，``euler_rotation`` 正 = 抬头。
    * ``correction_deg`` 直接用 ``g5_runtime._physics()`` 算好的字段（已是左正语义）；
      只有它缺失时才回退到 ``-yaw_deg``（同一个式子的定义式）。
    * ``vertical``：前进为正 / 后退为负，与 ``/input/Vertical`` 同号。
    * ``horizontal``：横移，右正，与 ``/input/Horizontal`` 同号。
    '''
    g5_pitch = _pick_axis(action, 'pitch_deg')
    g5_yaw = _pick_axis(action, 'yaw_deg')
    if 'correction_deg' in action:
        correction_deg = _finite(action.get('correction_deg'), -g5_yaw)
    else:
        # correction_deg = -yaw_deg：scheduler 左正，G5 右正，取负对齐。
        correction_deg = -g5_yaw

    forward = _clamp(_pick_axis(action, 'forward_axis'), 1.0)
    strafe = _clamp(_pick_axis(action, 'strafe_axis'), 1.0)
    backward = bool(action.get('backward', False))
    stop = bool(action.get('stop', False))

    # 前进/后退合成同一个 /input/Vertical（G5 的动作串是 W 组数 + S 键，两者互斥：
    # ``_physics`` 里 backward 只在 forward_axis == 0 时才可能为真）。
    vertical = 0.0
    if forward > 0.0:
        vertical = forward
    elif backward:
        vertical = -1.0
    elif _pick_axis(action, 'backward_axis') > 0.0:
        vertical = -_clamp(_pick_axis(action, 'backward_axis'), 1.0)

    if stop:
        # STOP 技能 / 空动作：移动整体归零；pitch 仍是「回到平视」，所以保留目标值。
        vertical = 0.0
        strafe = 0.0
        correction_deg = 0.0

    hmd_pitch_deg = _clamp(-g5_pitch, abs(float(pitch_limit_deg)))
    return {
        'yaw_deg': round(g5_yaw, 3),
        'correction_deg': round(correction_deg, 3),
        'hmd_pitch_deg': round(hmd_pitch_deg, 3),
        'g5_pitch_deg': round(g5_pitch, 3),
        'vertical': round(vertical, 4),
        'horizontal': round(_clamp(strafe, 1.0), 4),
        'stop': stop,
    }


def _hold_seconds(hold_ms: Any) -> float:
    '''hold_ms -> 秒，钳在 [1ms, MAX_HOLD_MS]。

    0 或负值必须变成正的：``osc.set_axes`` 对**非零**轴值要求 ``duration_s > 0``，
    传 0 会被整条拒绝（返回 ``(False, 'a non-zero axis value requires a positive duration')``），
    表现就是「发了指令但人不动」。
    '''
    try:
        ms = float(hold_ms)
    except (TypeError, ValueError, OverflowError):
        ms = float(DEFAULT_HOLD_MS)
    if not math.isfinite(ms) or ms <= 0.0:
        ms = float(DEFAULT_HOLD_MS)
    return max(1.0, min(float(MAX_HOLD_MS), ms)) / 1000.0


def _has_locomotion(commands: Iterable[Mapping[str, Any]]) -> bool:
    '''这一拍有没有真的按下移动键（用于决定看门狗是否需要去松键）。

    只看确切的轴地址与取值，不去猜命令字典的其它字段：0.0 残留不算按下，
    否则每拍都会把看门狗 arm 起来，空闲期照样每隔 timeout 刷一对 0.0 包。
    '''
    for command in commands:
        address = command.get('address')
        if address not in ('/input/Vertical', '/input/Horizontal'):
            continue
        value = _finite(command.get('value'))
        if abs(value) > 1e-9:
            return True
    return False


class _CommandLog:
    '''有界下发记录，供 ``status()['log']`` / ``last_commands`` 读取。'''

    def __init__(self, size: int) -> None:
        self.maxlen = max(1, int(size))
        self._items: deque = deque(maxlen=self.maxlen)
        self._lock = threading.Lock()
        self._dropped = 0

    def add(self, record: Mapping[str, Any]) -> None:
        with self._lock:
            if len(self._items) >= self.maxlen:
                self._dropped += 1
            self._items.append(dict(record))

    def tail(self, count: int = 1) -> list:
        with self._lock:
            items = list(self._items)
        count = int(count)
        if count <= 0:
            return []
        return items[-count:]

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class _HmdFrameLoop:
    '''按固定频率持续把 HMD 部分帧推给驱动。

    为什么必须**持续**发：AnyaDance 驱动只保留最后收到的一帧。别的发送端
    （``scheduler`` 的身体输出、``research/tools/roomscale_probe.py`` 这类探针）只要插一帧
    中立姿态，头就被顶回去，直到我们下一次发包才恢复。所以这里不是「有变化才发」，
    而是「一直发，值没变也发」。
    '''

    def __init__(self, sink: 'DirectHmdOscSink', rate_hz: float) -> None:
        self._sink = sink
        self._period = 1.0 / max(1.0, float(rate_hz))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frames_sent = 0
        self.send_failures = 0
        self.last_error: str | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='g5-hmd-loop', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        self._thread = None

    @property
    def alive(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def _run(self) -> None:
        deadline = time.perf_counter()
        while not self._stop.is_set():
            try:
                self._sink._push_hmd_frame()
                self.frames_sent += 1
            except Exception as exc:  # noqa: BLE001 - 后台线程不许死
                self.send_failures += 1
                self.last_error = '%s: %s' % (type(exc).__name__, exc)
                self._sink._note_error(self.last_error)
            # 用绝对 deadline 而不是 sleep(period)：sendto 本身的抖动会累积，
            # 60 Hz 下那种累积足以让帧间隔肉眼可见地不均匀。
            deadline += self._period
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                # 落后太多（被调度/GC 抢走）就重置基准，不要补发一串旧帧。
                deadline = time.perf_counter()
                continue
            self._stop.wait(remaining)


class DirectHmdOscSink:
    '''模式 A：自己持有 HMD UDP + VRChat OSC 两条通道，直连驱动与 VRChat。

    状态语义：``yaw_rad`` / ``pitch_rad`` 是**增量累加**的绝对目标（不是每拍重置）。
    G5 每 200 ms 给一个「这一拍相对上拍转多少」的 delta，累加起来才是当前朝向 ——
    与 ``scheduler._apply_turn_command`` 的 ``correction_deg = 当前实际 + delta`` 同一口径。

    dry run 与真实模式**共用同一套内部状态**，所以 ``dry_run=True`` 跑出来的 yaw/pitch
    轨迹就是真跑时会下发的轨迹，可以直接拿来验收符号，而不只是「大概看看」。
    '''

    def __init__(self, *, hmd_host: str = HMD_HOST_DEFAULT, hmd_port: int = HMD_PORT_DEFAULT,
                 osc_host: str = OSC_HOST_DEFAULT, osc_port: int = OSC_PORT_DEFAULT,
                 dry_run: bool = True, pitch_limit_deg: float = 45.0,
                 rate_hz: float = 60.0, smooth_ms: float = 0.0,
                 safety: 'SafetyConfig | None' = None,
                 log_size: int = DEFAULT_LOG_SIZE) -> None:
        self.hmd_host = str(hmd_host)
        self.hmd_port = int(hmd_port)
        self.osc_host = str(osc_host)
        self.osc_port = int(osc_port)
        self.dry_run = bool(dry_run)
        self.pitch_limit_deg = abs(float(pitch_limit_deg))
        self.rate_hz = max(1.0, float(rate_hz))
        self.smooth_s = max(0.0, float(smooth_ms)) / 1000.0
        # SafetyConfig 是 frozen dataclass，只在 encode_head_frame 里做位姿校验用。
        # 默认值 max_position_abs_m=3.0 / max_y_m=2.0，而 HMD 在 y=1.50，没被卡。
        self.safety = safety if safety is not None else SafetyConfig()

        self._lock = threading.RLock()
        self.yaw_rad = 0.0
        self.pitch_rad = 0.0
        # 60Hz 平滑插值起点/时刻（smooth_ms=0 时退化为瞬时跳变，100% 兼容既有单测）
        self._ramp_from_yaw = 0.0
        self._ramp_from_pitch = 0.0
        self._ramp_t0 = 0.0
        self.vertical = 0.0
        self.horizontal = 0.0
        self._closed = False
        # 最近一次发送失败的原因（HMD 线程与 OSC 共用一条，够诊断用）。
        self.last_error: str | None = None
        self.last_commands: list[dict[str, Any]] = []
        self._log = _CommandLog(log_size)

        self._hmd_socket: socket.socket | None = None
        self._osc: VrchatOscBridge | None = None
        self._hmd_loop: _HmdFrameLoop | None = None

        if not self.dry_run:
            self._open_channels()

    # ---------------------------------------------------------- 通道生命周期
    def _open_channels(self) -> None:
        '''真实模式下才创建 socket。dry run 里连 socket 都不建。

        幂等：`OutputBridge.set_dry_run(False)` 会在运行中补调一次，已经开过就直接返回，
        否则每切一次就多一个 socket + 一条 OSC 线程。
        '''
        with self._lock:
            if self._closed:
                raise RuntimeError('sink is closed')
            if self._hmd_socket is not None and self._osc is not None:
                if self._hmd_loop is not None and not self._hmd_loop.alive:
                    self._hmd_loop.start()
                return
        self._hmd_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # 监听端口用 0 让内核分配空闲端口。**不要**用 9001：那是 VRChat 回传
        # avatar 参数的端口，后端进程通常已经 bind 住了。
        #
        # 关于 bind 失败（已核 ``osc.py:387-409``）：VrchatOscBridge.start() 在
        # receiver.bind() 抛 OSError 时只调 ``_record_error()`` 记一条错误，然后
        # **照常**创建发送 socket 并启动线程 —— 也就是说 listen 端口占不上**不影响**
        # 发送能力，只是收不到回传。所以这里的 bind 失败不是致命问题，但为了避免在
        # 日志里刷出一堆误导性错误，默认显式用 0 端口。
        config = VrchatOscConfig(
            enabled=True,
            send_host=self.osc_host,
            send_port=self.osc_port,
            listen_host='127.0.0.1',
            listen_port=0,
            allowed_sender='127.0.0.1',
        )
        bridge = VrchatOscBridge(config)
        bridge.start()
        self._osc = bridge
        loop = _HmdFrameLoop(self, self.rate_hz)
        loop.start()
        self._hmd_loop = loop

    def close(self) -> None:
        '''停线程、归零轴、关 socket。幂等，可重复调用。

        顺序要紧：先停 HMD 线程（否则它会在关 socket 之后继续 sendto 到已关闭的 fd），
        再归零 OSC 轴（人身安全优先于端口整洁），最后才关 socket。
        '''
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loop = self._hmd_loop
            self._hmd_loop = None
            osc = self._osc
            self._osc = None
            sock = self._hmd_socket
            self._hmd_socket = None
        if loop is not None:
            loop.stop()
        if osc is not None:
            # 归零必须在桥的线程还活着时做：stop() 之后 set_axes/stop_axes 会因
            # send socket 已关而全部失败，那时想「最后再按一下刹车」已经没机会了。
            try:
                osc.stop_all_axes()
            except Exception:  # noqa: BLE001 - 关停路径不许再抛
                pass
            try:
                osc.stop(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _note_error(self, message: str) -> None:
        with self._lock:
            self.last_error = str(message)[:300]

    # ---------------------------------------------------------- HMD 帧
    def _interpolated_angles_rad(self) -> tuple[float, float]:
        """当前时刻下发给 HMD 的 (yaw_rad, pitch_rad)。smooth_s>0 时在 60Hz 线程里线性插值。"""
        with self._lock:
            if self.smooth_s <= 1e-6 or self._ramp_t0 <= 0.0:
                return self.yaw_rad, self.pitch_rad
            # perf_counter：60Hz 线程与单测都用它（Windows monotonic 只有 ~15.6ms 分辨率，会抖）
            alpha = min(1.0, max(0.0, (time.perf_counter() - self._ramp_t0) / self.smooth_s))
            y = self._ramp_from_yaw + alpha * (self.yaw_rad - self._ramp_from_yaw)
            p = self._ramp_from_pitch + alpha * (self.pitch_rad - self._ramp_from_pitch)
            return y, p

    def head_rotation(self) -> tuple[float, float, float, float]:
        '''当前 HMD 四元数（x, y, z, w）。smooth_ms>0 时按当前插值角生成。'''
        y_rad, p_rad = self._interpolated_angles_rad()
        return euler_rotation(yaw_deg=math.degrees(y_rad), pitch_deg=math.degrees(p_rad))

    def head_euler_deg(self) -> dict[str, float]:
        '''当前 HMD 姿态在 scheduler 口径下的欧拉角（pitch_deg / yaw_deg / roll_deg）。'''
        return _quat_to_euler_deg(self.head_rotation())

    def _push_hmd_frame(self) -> None:
        '''真正发一帧 HMD 部分帧。只有真实模式会走到这里（dry run 不起线程）。'''
        sock = self._hmd_socket
        if sock is None:
            return
        payload = self._head_payload()
        sock.sendto(payload, (self.hmd_host, self.hmd_port))

    def _head_payload(self) -> bytes:
        device = DeviceState(HMD_POSITION, self.head_rotation())
        return encode_head_frame(device, self.safety)

    # ---------------------------------------------------------- 对外接口
    def send(self, action: dict, *, hold_ms: int = DEFAULT_HOLD_MS) -> dict:
        '''把一拍 ``G5Runtime.act()`` 的动作下发给两条通道。

        返回字典里必定含 ``ok``；dry run 时含 ``dry_run: True`` 与 ``commands``
        （这一拍**本来会发**的全部指令），真实模式下 ``commands`` 是实际发出的指令。
        '''
        if not isinstance(action, Mapping):
            raise TypeError('action must be a mapping (the return value of G5Runtime.act())')
        command = _extract_command(action, pitch_limit_deg=self.pitch_limit_deg)
        seconds = _hold_seconds(hold_ms)

        with self._lock:
            if self._closed:
                raise RuntimeError('sink is closed')
            # 增量累加：correction_deg 是「相对当前实际朝向」的量，与
            # scheduler._apply_turn_command 里 ``target = _yaw_rad + radians(correction)``
            # 完全同口径。pitch 同理，且写回时就地硬限幅。
            if self.smooth_s > 1e-6:
                cur_y, cur_p = self._interpolated_angles_rad()
                self._ramp_from_yaw = cur_y
                self._ramp_from_pitch = cur_p
                self._ramp_t0 = time.perf_counter()
            self.yaw_rad += math.radians(command['correction_deg'])
            self.pitch_rad = _clamp(
                self.pitch_rad + math.radians(command['hmd_pitch_deg']),
                math.radians(self.pitch_limit_deg),
            )
            self.vertical = float(command['vertical'])
            self.horizontal = float(command['horizontal'])
            yaw_deg_now = math.degrees(self.yaw_rad)
            pitch_deg_now = math.degrees(self.pitch_rad)
            vertical = self.vertical
            horizontal = self.horizontal

        commands = [{
            'channel': 'hmd',
            'address': '%s:%d' % (self.hmd_host, self.hmd_port),
            'rotation_xyzw': [round(v, 6) for v in self.head_rotation()],
            'yaw_deg': round(yaw_deg_now, 3),
            'pitch_deg': round(pitch_deg_now, 3),
        }, {
            'channel': 'osc',
            'address': '/input/Vertical',
            'value': round(vertical, 4),
            'duration_s': round(seconds, 4),
        }, {
            'channel': 'osc',
            'address': '/input/Horizontal',
            'value': round(horizontal, 4),
            'duration_s': round(seconds, 4),
        }]

        record = {
            'dry_run': self.dry_run,
            'yaw_deg': round(yaw_deg_now, 3),
            'pitch_deg': round(pitch_deg_now, 3),
            'vertical': round(vertical, 4),
            'horizontal': round(horizontal, 4),
            'g5_yaw_deg': command['yaw_deg'],
            'g5_pitch_deg': command['g5_pitch_deg'],
            'hold_ms': round(seconds * 1000.0, 1),
        }

        if self.dry_run:
            self._store(commands, record)
            return {'ok': True, 'dry_run': True, 'commands': commands,
                    'yaw_deg': record['yaw_deg'], 'pitch_deg': record['pitch_deg']}

        # halt() 会把 HMD 重发线程停掉（头就不再被推）。下一拍 send 必须把它拉起来，
        # 否则「halt 之后又恢复下发」会变成只走 OSC、头永远卡在停下时的朝向。
        loop = self._hmd_loop
        if loop is not None and not loop.alive:
            loop.start()
        sent, reasons = self._dispatch(vertical, horizontal, seconds)
        record['sent'] = sent
        self._store(commands, record)
        result = {'ok': sent, 'dry_run': False, 'commands': commands,
                  'yaw_deg': record['yaw_deg'], 'pitch_deg': record['pitch_deg']}
        if reasons:
            result['errors'] = reasons
            self._note_error('; '.join(reasons))
        return result

    def _dispatch(self, vertical: float, horizontal: float, seconds: float) -> tuple[bool, list[str]]:
        '''把两个轴交给 OSC 桥；HMD 由后台线程持续推，这里不用再发。'''
        reasons: list[str] = []
        osc = self._osc
        if osc is None:
            return False, ['OSC bridge is not initialized']
        axes: dict[str, float] = {'move_vertical': vertical, 'move_horizontal': horizontal}
        try:
            ok, reason = osc.set_axes(axes, seconds)
        except Exception as exc:  # noqa: BLE001
            reasons.append('%s: %s' % (type(exc).__name__, exc))
            ok = False
            reason = None
        if reason:
            reasons.append(str(reason))
        return bool(ok) and not reasons, reasons

    def _store(self, commands: Iterable[Mapping[str, Any]], record: Mapping[str, Any]) -> None:
        with self._lock:
            self.last_commands = [dict(item) for item in commands]
        self._log.add(record)

    def halt(self) -> dict:
        '''停步：OSC 两个移动轴立刻归零 + HMD 重发线程停转（头不再被推）。

        注意 HMD **不发归零帧**是有意的：驱动保留最后收到的一帧，我们停下就等于
        把姿态冻结在当前朝向。想回平视用 ``reset_pitch()``。
        '''
        with self._lock:
            self.vertical = 0.0
            self.horizontal = 0.0
            loop = self._hmd_loop
        if loop is not None:
            loop.stop()
        commands = [
            {'channel': 'osc', 'address': '/input/Vertical', 'value': 0.0},
            {'channel': 'osc', 'address': '/input/Horizontal', 'value': 0.0},
        ]
        osc = self._osc
        ok = True
        reasons: list[str] = []
        if osc is not None and not self.dry_run:
            try:
                sent, reason = osc.stop_axes(('move_vertical', 'move_horizontal'))
                ok = bool(sent)
                if reason:
                    reasons.append(str(reason))
            except Exception as exc:  # noqa: BLE001
                ok = False
                reasons.append('%s: %s' % (type(exc).__name__, exc))
        self._store(commands, {'halt': True, 'dry_run': self.dry_run,
                               'vertical': 0.0, 'horizontal': 0.0})
        result = {'ok': ok, 'dry_run': self.dry_run, 'commands': commands,
                  'vertical': 0.0, 'horizontal': 0.0}
        if reasons:
            result['errors'] = reasons
        return result

    def reset_pitch(self) -> dict:
        '''一键回平：pitch 归零并在真实模式下立刻推一帧平视的 HMD。'''
        with self._lock:
            self.pitch_rad = 0.0
            self._ramp_from_pitch = 0.0
            loop = self._hmd_loop
        rotation = self.head_rotation()
        commands = [{
            'channel': 'hmd',
            'address': '%s:%d' % (self.hmd_host, self.hmd_port),
            'rotation_xyzw': [round(v, 6) for v in rotation],
            'yaw_deg': round(math.degrees(self.yaw_rad), 3),
            'pitch_deg': 0.0,
        }]
        if not self.dry_run:
            try:
                self._push_hmd_frame()
            except Exception as exc:  # noqa: BLE001
                self._note_error('%s: %s' % (type(exc).__name__, exc))
                return {'ok': False, 'dry_run': False, 'commands': commands,
                        'errors': [str(exc)]}
            if loop is not None and not loop.alive:
                loop.start()
        self._store(commands, {'reset_pitch': True, 'dry_run': self.dry_run, 'pitch_deg': 0.0})
        return {'ok': True, 'dry_run': self.dry_run, 'commands': commands, 'pitch_deg': 0.0}


class BackendHttpSink:
    '''模式 B：把动作翻译成主后端的 HTTP 路由请求。

    后端路由（``backend/process.py`` 约 509-525 行）：

    * ``POST /osc/turn``          body ``{'horizontal': float, 'duration_ms': int}``
    * ``POST /osc/locomotion``    body ``{'vertical': float, 'horizontal': float, 'duration_ms': int}``
    * ``POST /osc/stop_movement`` body ``{}``

    全部需要 ``X-Neko-Backend-Token`` 头（``backend/process.py`` 的 ``_authorized``）；
    ``token=None`` 时**不发**这个头（后端若配了 token，请求会 401，调用方要自己传）。

    **pitch 在这个模式下不可达**：主后端只有摇杆语义的 ``/osc/turn``，没有 HMD pitch
    通道。所以任何 pitch 相关调用都如实返回 ``{'ok': False,
    'reason': 'backend_has_no_hmd_pitch'}`` —— 这是有意的能力边界，不是 TODO，
    也不会为了「看起来成功」而假装发送。要控 pitch 只能用模式 A。
    '''

    def __init__(self, *, base_url: str = 'http://127.0.0.1:48912', token: str | None = None,
                 dry_run: bool = True, timeout: float = 3.0,
                 log_size: int = DEFAULT_LOG_SIZE) -> None:
        self.base_url = str(base_url).rstrip('/')
        self.token = token
        self.dry_run = bool(dry_run)
        self.timeout = float(timeout)
        self.last_commands: list[dict[str, Any]] = []
        self._log = _CommandLog(log_size)
        self._lock = threading.RLock()
        self._closed = False
        # 模式 B 没有本地 HMD 状态可累加 —— 真实转角由远端的 scheduler 维护。
        # 这里保留一份**仅用于展示/日志**的估算值，不要拿它当权威。
        self.yaw_rad = 0.0
        self.pitch_rad = 0.0

    # ---------------------------------------------------------- HTTP
    def _post(self, path: str, body: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
        data = json.dumps(dict(body), ensure_ascii=False).encode('utf-8')
        headers = {'Content-Type': 'application/json; charset=utf-8'}
        if self.token is not None:
            headers['X-Neko-Backend-Token'] = str(self.token)
        request = urllib.request.Request(
            self.base_url + path, data=data, headers=headers, method='POST')
        try:
            # 不走系统代理：127.0.0.1 也会被 HTTP(S)_PROXY 劫走（与 osc.py 的
            # _LOCAL_OPENER 同一个理由）。
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=self.timeout) as response:
                raw = response.read(65536)
                return True, json.loads(raw.decode('utf-8', 'replace') or '{}')
        except urllib.error.HTTPError as exc:
            detail = ''
            try:
                detail = exc.read(4096).decode('utf-8', 'replace')
            except Exception:  # noqa: BLE001
                detail = ''
            return False, {'error': 'HTTP %s' % exc.code, 'detail': detail[:300]}
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return False, {'error': '%s: %s' % (type(exc).__name__, exc)}

    def _dispatch(self, path: str, body: Mapping[str, Any],
                  commands: Iterable[Mapping[str, Any]]) -> dict:
        command_list = [dict(item) for item in commands]
        record = {'post': path, 'body': dict(body), 'dry_run': self.dry_run}
        if self.dry_run:
            self._store(command_list, record)
            return {'ok': True, 'dry_run': True, 'commands': command_list}
        ok, payload = self._post(path, body)
        # 后端返回 {'accepted': bool, 'reason': str|None}；accepted=False 也是失败，
        # 不能因为 HTTP 200 就当作成功。
        accepted = bool(payload.get('accepted', ok)) if isinstance(payload, Mapping) else ok
        record['response'] = payload
        self._store(command_list, record)
        result = {'ok': bool(ok and accepted), 'dry_run': False,
                  'commands': command_list, 'response': payload}
        if not (ok and accepted):
            reason = payload.get('reason') if isinstance(payload, Mapping) else None
            result['errors'] = [str(reason or payload.get('error') or 'backend rejected the command')]
        return result

    def _store(self, commands: Iterable[Mapping[str, Any]], record: Mapping[str, Any]) -> None:
        with self._lock:
            self.last_commands = [dict(item) for item in commands]
        self._log.add(record)

    @staticmethod
    def _duration_ms(seconds: float) -> int:
        '''秒 -> 服务端要求的整数毫秒，钳在 [BACKEND_DURATION_MIN_MS, MAX]。'''
        ms = int(round(max(0.0, float(seconds)) * 1000.0))
        return max(int(BACKEND_DURATION_MIN_MS), min(int(BACKEND_DURATION_MAX_MS), ms))

    # ---------------------------------------------------------- 对外接口
    def send(self, action: dict, *, hold_ms: int = DEFAULT_HOLD_MS) -> dict:
        '''一拍动作 -> 最多两条 HTTP 请求（按需）。

        转向与走位分开请求，对应两个不同路由；两者都为 0 时一条都不发，
        免得每 200 ms 往后端刷一个空动作。
        '''
        if not isinstance(action, Mapping):
            raise TypeError('action must be a mapping (the return value of G5Runtime.act())')
        command = _extract_command(action, pitch_limit_deg=45.0)
        seconds = _hold_seconds(hold_ms)
        duration_ms = self._duration_ms(seconds)
        commands: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []

        correction = float(command['correction_deg'])
        if abs(correction) > 1e-9:
            # 摇杆语义：horizontal=1.0 持续 duration_s 秒约转 TURN_SPEED_DPS*duration_s 度。
            # 所以最长的 1.0 会被限制在 -1..1，转不够就代表这一拍转不完（下一拍继续补）。
            horizontal = correction / (TURN_SPEED_DPS * seconds)
            horizontal = max(-1.0, min(1.0, horizontal))
            commands.append({'channel': 'http', 'path': '/osc/turn',
                             'body': {'horizontal': round(horizontal, 6),
                                      'duration_ms': duration_ms}})
            with self._lock:
                self.yaw_rad += math.radians(correction)
            results.append(self._dispatch('/osc/turn', commands[-1]['body'], [commands[-1]]))

        vertical = float(command['vertical'])
        horizontal_move = float(command['horizontal'])
        if abs(vertical) > 1e-9 or abs(horizontal_move) > 1e-9:
            body = {'vertical': round(vertical, 6),
                    'horizontal': round(horizontal_move, 6),
                    'duration_ms': duration_ms}
            commands.append({'channel': 'http', 'path': '/osc/locomotion', 'body': body})
            results.append(self._dispatch('/osc/locomotion', body, [commands[-1]]))

        if not commands:
            # 零动作：什么都不发，但仍要留一条记录（看门狗用 send() 的调用时刻，不是记录）。
            self._store([], {'post': None, 'body': {}, 'dry_run': self.dry_run,
                             'skipped': 'zero action'})
            return {'ok': True, 'dry_run': self.dry_run, 'commands': [],
                    'pitch_note': 'backend_has_no_hmd_pitch'}

        ok = all(bool(item.get('ok')) for item in results)
        out: dict[str, Any] = {'ok': ok, 'dry_run': self.dry_run, 'commands': commands,
                               'results': results,
                               'pitch_note': 'backend_has_no_hmd_pitch'}
        failures = [reason for item in results for reason in (item.get('errors') or [])]
        if failures:
            out['errors'] = failures
        return out

    def halt(self) -> dict:
        '''POST /osc/stop_movement：释放移动轴。'''
        commands = [{'channel': 'http', 'path': '/osc/stop_movement', 'body': {}}]
        return self._dispatch('/osc/stop_movement', {}, commands)

    def reset_pitch(self) -> dict:
        '''模式 B **无法**回平 pitch —— 如实返回失败原因，不假装成功。'''
        self._store([], {'reset_pitch': True, 'ok': False,
                         'reason': 'backend_has_no_hmd_pitch'})
        return {'ok': False, 'reason': 'backend_has_no_hmd_pitch', 'dry_run': self.dry_run}

    def close(self) -> None:
        '''没有长连接要关；只在关闭前尽力松一次移动键（幂等）。'''
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self.halt()
        except Exception:  # noqa: BLE001 - 关停路径不许再抛
            pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                'base_url': self.base_url,
                'dry_run': self.dry_run,
                'yaw_deg': round(math.degrees(self.yaw_rad), 2),
                'log_size': len(self._log),
                'pitch_supported': False,
            }



class OutputBridge:
    '''统一门面：模式选择 + 干跑开关 + 看门狗 + 急停。

    看门狗有**两条**独立通路，缺一条就会出现「人不动时永远发现不了」的盲区：

    1. **调用式**：每次 ``send()`` 先比对 ``monotonic`` 与上次 send 的时刻，
       超时则先 halt 再继续本拍。覆盖「调用方自己慢了/卡了一下」。
    2. **巡检式**：一个后台线程按 ``watchdog_timeout_s / 4`` 的周期主动检查。
       如果只有第 1 条，一旦调用方彻底停了（进程挂了、模型卡死、上层循环
       抛了异常），就再也不会有人调 ``send()``，看门狗永远不触发 —— 而这时
       移动键**还是按着的**。这是最危险的失效模式，必须靠独立线程兜住。

    estop 与 halt 是两种不同的闸：

    * ``halt()``（含看门狗触发）：释放移动键，``resume()`` 之后可直接重新跑；
    * ``emergency_stop()``：释放移动键 **并锁死**（``estop=True`` 且
      ``status()['locked']=True``），必须显式 ``resume()`` 才恢复；锁死期间 ``send()``
      只返回被拒结果、不下发任何东西。
    '''

    MODES = ('direct', 'backend')

    def __init__(self, *, mode: str = 'direct', dry_run: bool = True,
                 watchdog_timeout_s: float = DEFAULT_WATCHDOG_TIMEOUT_S,
                 watchdog_max_errors: int = DEFAULT_WATCHDOG_MAX_ERRORS,
                 log_size: int = DEFAULT_LOG_SIZE, **sink_kwargs: Any) -> None:
        if mode not in self.MODES:
            raise ValueError('mode must be one of %r' % (self.MODES,))
        self.mode = mode
        self.watchdog_timeout_s = max(0.05, float(watchdog_timeout_s))
        self.watchdog_max_errors = max(1, int(watchdog_max_errors))
        self.log_size = max(1, int(log_size))

        self._lock = threading.RLock()
        self._log = _CommandLog(self.log_size)
        self._errors = 0
        self._consecutive_errors = 0
        self._last_error: str | None = None
        self._estop = False
        self._locked = False
        self._closed = False
        self._last_send_at: float | None = None
        self._watchdog_trips = 0
        self.last_commands: list[dict[str, Any]] = []
        self._last_result: dict[str, Any] | None = None
        # 是否有移动键被按着（= 看门狗需要负责去松）。看门狗只在 armed 时动手：某个
        # halt 已经把键松开之后再 halt 只会每 watchdog_timeout_s 刷一对没用的 0.0
        # 包，把日志和 UDP 淹掉。send() 下发了非零移动就重新 arm。
        self._motion_armed = False

        sink_kwargs.setdefault('dry_run', bool(dry_run))
        sink_kwargs.setdefault('log_size', self.log_size)
        if mode == 'direct':
            self._sink: Any = DirectHmdOscSink(**sink_kwargs)
        else:
            self._sink = BackendHttpSink(**sink_kwargs)

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watchdog_run, name='g5-bridge-watchdog',
                                        daemon=True)
        self._thread.start()

    # ---------------------------------------------------------- 干跑开关
    @property
    def dry_run(self) -> bool:
        return bool(getattr(self._sink, 'dry_run', True))

    def set_dry_run(self, value: bool) -> None:
        '''运行时切换干跑。

        从真实切回干跑时会先 ``halt()``：否则已经下发的移动键会**留在按下状态**
        （干跑模式不再发包，谁也不会去松它）。从干跑切到真实时，direct 模式会补建
        通道并接着用当前累加姿态，避免第一次真实下发时头突然跳回中立。
        '''
        value = bool(value)
        with self._lock:
            if self._closed:
                raise RuntimeError('bridge is closed')
            current = bool(getattr(self._sink, 'dry_run', True))
        if value == current:
            return
        if value:
            self.halt('switch_to_dry_run')
            self._sink.dry_run = True
            return
        self._sink.dry_run = False
        opener = getattr(self._sink, '_open_channels', None)
        if callable(opener):
            sink_lock = getattr(self._sink, '_lock', self._lock)
            with sink_lock:
                already = getattr(self._sink, '_hmd_socket', None) is not None
            if not already:
                opener()

    # ---------------------------------------------------------- 看门狗
    def _watchdog_run(self) -> None:
        period = max(0.02, self.watchdog_timeout_s / 4.0)
        while not self._stop.wait(period):
            try:
                self._watchdog_check()
            except Exception:  # noqa: BLE001 - 巡检线程不许死
                pass

    def _watchdog_check(self) -> None:
        with self._lock:
            if self._closed or self._estop:
                return
            if not self._motion_armed:
                # 没有键被按着，就没有什么可释放的；继续盯着下一次 send 即可。
                return
            last = self._last_send_at
            if last is None:
                return
            stale = (time.monotonic() - last) > self.watchdog_timeout_s
            too_many = self._consecutive_errors >= self.watchdog_max_errors
            if not stale and not too_many:
                return
            if stale:
                reason = 'send timeout > %.2fs' % self.watchdog_timeout_s
            else:
                reason = '%d consecutive errors' % self._consecutive_errors
            self._watchdog_trips += 1
            # 重新锚定 last_send_at，否则同一条件每个周期都会重复触发一次，
            # 变成每秒好几次 halt 刷爆日志。真正的新一拍照样会覆盖它。
            self._last_send_at = time.monotonic()
        self.halt('watchdog: ' + reason)

    # ---------------------------------------------------------- 下发
    def send(self, action: dict, *, hold_ms: int = DEFAULT_HOLD_MS) -> dict:
        '''下发一拍。被 estop 锁死时**不做任何下发**，只返回被拒结果。'''
        with self._lock:
            if self._closed:
                raise RuntimeError('bridge is closed')
            if self._estop:
                refused = {'ok': False, 'blocked': True, 'estop': True,
                           'reason': 'emergency stop is latched; call resume() first',
                           'commands': []}
                self._log.add({'blocked': True, 'reason': 'estop'})
                self._last_result = refused
                return refused
            stale = self._motion_armed and self._take_timeout_halt_needed()
            self._last_send_at = time.monotonic()
        if stale:
            # 调用式看门狗：上一拍之后停了太久，先把键松开再下发本拍。
            self.halt('watchdog: send timeout')
        try:
            result = self._sink.send(action, hold_ms=hold_ms)
        except Exception as exc:  # noqa: BLE001 - 任何异常都必须计数并如实上报
            with self._lock:
                self._errors += 1
                self._consecutive_errors += 1
                self._last_error = '%s: %s' % (type(exc).__name__, exc)
                tripped = self._consecutive_errors >= self.watchdog_max_errors
                if tripped:
                    # 这条 halt 是看门狗主动干的，记账要如实：status() 的 trips 必须
                    # 反映「安全闸真的动过手」，不然排查时会以为看门狗从没触发。
                    self._watchdog_trips += 1
            self._log.add({'error': self._last_error})
            if tripped:
                self.halt('watchdog: too many errors')
            return {'ok': False, 'dry_run': self.dry_run, 'error': self._last_error,
                    'commands': []}
        with self._lock:
            tripped = False
            if result.get('ok', True):
                self._consecutive_errors = 0
            else:
                self._errors += 1
                self._consecutive_errors += 1
                errors = result.get('errors') or []
                self._last_error = str(errors[0]) if errors else 'sink reported failure'
                tripped = self._consecutive_errors >= self.watchdog_max_errors
                if tripped:
                    self._watchdog_trips += 1
            self._last_result = result
            self.last_commands = [dict(item) for item in (result.get('commands') or [])]
            if result.get('ok', True):
                self._motion_armed = _has_locomotion(result.get('commands') or [])
        if tripped:
            self.halt('watchdog: too many errors')
        return result

    def _take_timeout_halt_needed(self) -> bool:
        '''调用式看门狗判定（必须在持锁状态下调用，只做判定不做副作用）。'''
        last = self._last_send_at
        if last is None:
            return False
        if (time.monotonic() - last) <= self.watchdog_timeout_s:
            return False
        return True

    def halt(self, reason: str | None = None) -> dict:
        '''释放移动键（**不**锁死）。看门狗与手动停步都走这里。'''
        with self._lock:
            if self._closed:
                return {'ok': False, 'reason': 'bridge is closed'}
            self._last_send_at = time.monotonic()
            self._motion_armed = False
        try:
            result = self._sink.halt()
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._errors += 1
                self._last_error = '%s: %s' % (type(exc).__name__, exc)
            return {'ok': False, 'error': self._last_error}
        with self._lock:
            self.last_commands = [dict(item) for item in (result.get('commands') or [])]
            self._last_result = result
        self._log.add({'halt': True, 'reason': reason or 'manual',
                       'ok': bool(result.get('ok'))})
        return result

    def emergency_stop(self) -> dict:
        '''急停：移动键立即归零 + 停 HMD 重发 + 锁死。只有 ``resume()`` 能解锁。'''
        with self._lock:
            self._estop = True
            self._locked = True
            self._last_send_at = time.monotonic()
        result = self.halt('emergency_stop')
        out = dict(result)
        out['estop'] = True
        out['locked'] = True
        with self._lock:
            self._last_result = out
        self._log.add({'emergency_stop': True, 'ok': bool(result.get('ok'))})
        return out

    def reset_pitch(self) -> dict:
        '''一键回平。模式 B 会如实返回 ``backend_has_no_hmd_pitch``。'''
        with self._lock:
            if self._closed:
                raise RuntimeError('bridge is closed')
            if self._estop:
                return {'ok': False, 'blocked': True, 'estop': True,
                        'reason': 'emergency stop is latched; call resume() first',
                        'pitch_deg': None}
        result = self._sink.reset_pitch()
        self._log.add({'reset_pitch': True, 'ok': bool(result.get('ok'))})
        return result

    def resume(self) -> dict:
        '''解除 estop 锁死，并把看门狗计时重新锚定到现在。'''
        with self._lock:
            was_estop = self._estop
            self._estop = False
            self._locked = False
            self._consecutive_errors = 0
            self._last_send_at = time.monotonic()
        self._log.add({'resume': True, 'was_estop': was_estop})
        return {'ok': True, 'estop': False, 'locked': False, 'was_estop': was_estop}

    # ---------------------------------------------------------- 状态
    def status(self) -> dict:
        '''mode / dry_run / estop / yaw_deg / pitch_deg / errors / last_commands / log。'''
        sink_status = None
        sink_status_getter = getattr(self._sink, 'status', None)
        if callable(sink_status_getter):
            try:
                sink_status = sink_status_getter()
            except Exception:  # noqa: BLE001
                sink_status = None
        with self._lock:
            yaw_deg = round(math.degrees(getattr(self._sink, 'yaw_rad', 0.0)), 2)
            pitch_deg = round(math.degrees(getattr(self._sink, 'pitch_rad', 0.0)), 2)
            last = self._last_send_at
            idle = None if last is None else round(max(0.0, time.monotonic() - last), 3)
            return {
                'mode': self.mode,
                'dry_run': self.dry_run,
                'estop': self._estop,
                'locked': self._locked,
                'yaw_deg': yaw_deg,
                'pitch_deg': pitch_deg,
                'errors': self._errors,
                'consecutive_errors': self._consecutive_errors,
                'last_error': self._last_error,
                'watchdog_trips': self._watchdog_trips,
                'watchdog_timeout_s': self.watchdog_timeout_s,
                'watchdog_max_errors': self.watchdog_max_errors,
                'idle_s': idle,
                'last_commands': [dict(item) for item in self.last_commands],
                'log': self._log.tail(20),
                'log_size': len(self._log),
                'sink': sink_status,
            }

    def close(self) -> None:
        '''停看门狗、停 sink。幂等。'''
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._estop = True
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(2.0)
        try:
            self._sink.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> 'OutputBridge':
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


__all__ = [
    'DirectHmdOscSink',
    'BackendHttpSink',
    'OutputBridge',
    'TURN_SPEED_DPS',
    'HMD_PORT_DEFAULT',
    'OSC_PORT_DEFAULT',
]
