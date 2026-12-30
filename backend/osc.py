"""Minimal, dependency-free VRChat OSC transport and state cache."""

from __future__ import annotations

from collections import OrderedDict
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
import glob
import heapq
import itertools
import json
import math
import os
import queue
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable
import urllib.request

from .config import VrchatOscConfig


MAX_OSC_PACKET_BYTES = 65535
_OSC_RELAY_HDR = struct.Struct("<ddHHH")
_OSC_RELAY_HANDSHAKE = struct.Struct("<HH")
_OSC_RELAY_SCRIPT = r"""
from collections import deque
import os, socket, struct, sys, threading, time

host = sys.argv[1]
port = int(sys.argv[2])
max_bytes = int(sys.argv[3])
out = sys.stdout.buffer
sock = None
try:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    except OSError:
        pass
    sock.bind((host, port))
    bound_port = int(sock.getsockname()[1])
    out.write(struct.pack("<HH", 0, bound_port))
    out.flush()
except OSError as exc:
    msg = str(exc).encode("utf-8", "replace")[:512]
    code = (int(getattr(exc, "errno", 0) or 1) & 0xFFFF) or 1
    out.write(struct.pack("<HH", code, len(msg)) + msg)
    out.flush()
    if sock is not None:
        try:
            sock.close()
        except OSError:
            pass
    os._exit(0)

def _watch_parent():
    try:
        sys.stdin.buffer.read(1)
    except Exception:
        pass
    try:
        sock.close()
    except OSError:
        pass
    os._exit(0)

buf = deque(maxlen=4096)
cond = threading.Condition()
pack_hdr = struct.Struct("<ddHHH").pack

def _writer():
    write = out.write
    flush = out.flush
    while True:
        with cond:
            while not buf:
                cond.wait()
            batch = list(buf)
            buf.clear()
        try:
            write(b"".join(batch))
            flush()
        except OSError:
            os._exit(0)

threading.Thread(target=_watch_parent, daemon=True).start()
threading.Thread(target=_writer, daemon=True).start()
perf = time.perf_counter
wall = time.time
recv = sock.recvfrom
try:
    while True:
        pkt, addr = recv(max_bytes)
        ts = perf()
        tw = wall()
        ip_b = str(addr[0]).encode("ascii", "replace")[:64]
        frame = pack_hdr(ts, tw, len(ip_b), int(addr[1]) & 0xFFFF, len(pkt)) + ip_b + pkt
        with cond:
            buf.append(frame)
            cond.notify()
except OSError:
    pass
finally:
    try:
        sock.close()
    except OSError:
        pass
"""


def _read_exact(stream: Any, n: int) -> bytes | None:
    """从无缓冲管道阻塞读满 n 字节；遇到 EOF 或错误返回 None。"""
    chunks: list[bytes] = []
    got = 0
    while got < n:
        try:
            part = stream.read(n - got)
        except OSError:
            return None
        if not part:
            return None
        chunks.append(part)
        got += len(part)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)
_INPUT_ADDRESSES = {
    ("grab", "left"): "/input/GrabLeft",
    ("grab", "right"): "/input/GrabRight",
    ("use", "left"): "/input/UseLeft",
    ("use", "right"): "/input/UseRight",
    ("drop", "left"): "/input/DropLeft",
    ("drop", "right"): "/input/DropRight",
}
_AXIS_ADDRESSES = {
    "move_vertical": "/input/Vertical",
    "move_horizontal": "/input/Horizontal",
    "look_horizontal": "/input/LookHorizontal",
}
_BUTTON_ADDRESSES = {
    "move_forward": "/input/MoveForward",
    "move_backward": "/input/MoveBackward",
    "move_left": "/input/MoveLeft",
    "move_right": "/input/MoveRight",
    "look_left": "/input/LookLeft",
    "look_right": "/input/LookRight",
    "run": "/input/Run",
    "jump": "/input/Jump",
}
_INPUT_HOLD_MIN_MS = 20
_INPUT_HOLD_MAX_MS = 1000

# VRChat 内置 Avatar 参数。名称取自 VRChat 官方 Avatar Parameters 文档，但**本仓库
# 无法验证实机上的实际回传**：built-in 参数只有在 avatar 的参数列表里存在时才会被
# VRChat 驱动并经 OSC 发回 9001。因此所有读取路径都必须能接受「一个都收不到」，
# 返回 available=false 而不是猜一个速度出来。
_VELOCITY_AXIS_PARAMETERS = ("VelocityX", "VelocityY", "VelocityZ")
BUILTIN_MOTION_PARAMETERS = _VELOCITY_AXIS_PARAMETERS + ("Upright", "Grounded", "AngularY")
# 原样进录制（params.jsonl）的内置参数：运动 + 头像缩放。缩放参数决定双目尺度和（可能）移动速度，
# 离线换算必须知道录制时的值。全部是变化驱动：缩放不改就不会再发，所以录制开始时另存一份缓存快照。
RECORDED_AVATAR_PARAMETERS = BUILTIN_MOTION_PARAMETERS + (
    "VelocityMagnitude", "ScaleFactor", "ScaleFactorInverse", "EyeHeightAsMeters", "EyeHeightAsPercent",
    "ScaleModified")
# 不在 /avatar/parameters/ 下的眼高地址；缓存键用完整地址，不会和参数名撞。
_AVATAR_EYEHEIGHT_ADDRESSES = ("/avatar/eyeheight", "/avatar/eyeheightmin", "/avatar/eyeheightmax",
                               "/avatar/eyeheightscalingallowed")

# 「最后一次回传说自己是静止的」的判定阈值。低于它时链路沉默与取值不矛盾
# （没变化自然没有包），可用性保持；高于它时沉默与取值矛盾，说明链路是在运动中
# 断掉的。上界由实测卡墙速度 0.08 m/s 定死：顶着墙推摇杆必须仍算「在动」，否则
# 撞墙时若速度恒定不发包，就会被读成「静止且可信」。真正的静止恒为 0，所以只需
# 一个能盖住浮点噪声、又明显低于 0.08 的值。
_RESTING_SPEED_MPS = 0.05


def _numeric(value: Any) -> float | None:
    """把 OSC 标量读成有限浮点；bool 不算数值（Grounded 单独处理）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


class OscProtocolError(ValueError):
    """Raised when an OSC packet is malformed or unsupported."""


def _padded(raw: bytes) -> bytes:
    return raw + (b"\x00" * ((-len(raw)) % 4))


def _osc_string(value: str) -> bytes:
    if "\x00" in value:
        raise OscProtocolError("OSC strings cannot contain NUL")
    return _padded(value.encode("utf-8") + b"\x00")


def _validate_address(address: str) -> str:
    if not isinstance(address, str) or not address.startswith("/") or "\x00" in address:
        raise OscProtocolError("OSC address must start with '/' and contain no NUL")
    if len(address.encode("utf-8")) > 1024:
        raise OscProtocolError("OSC address is too long")
    return address


def validate_parameter_name(name: Any) -> str:
    normalized = str(name or "").strip()
    if (
        not normalized
        or len(normalized) > 128
        or "/" in normalized
        or "\x00" in normalized
        or any(char in normalized for char in "*?[]{}")
    ):
        raise ValueError("parameter name must be 1-128 characters without '/', NUL, or OSC wildcards")
    return normalized


def normalize_parameter_value(value: Any) -> bool | int | float:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if not -(2**31) <= value < 2**31:
            raise ValueError("integer avatar parameter must fit signed 32-bit range")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("float avatar parameter must be finite")
        return value
    raise ValueError("avatar parameter value must be a boolean, integer, or finite float")


def encode_osc_message(address: str, arguments: Iterable[Any] = ()) -> bytes:
    """Encode one OSC 1.0 message using only types needed by VRChat."""
    _validate_address(address)
    tags: list[str] = []
    payload: list[bytes] = []
    for value in arguments:
        if isinstance(value, bool):
            tags.append("T" if value else "F")
        elif isinstance(value, int):
            if not -(2**31) <= value < 2**31:
                raise OscProtocolError("OSC int must fit signed 32-bit range")
            tags.append("i")
            payload.append(struct.pack(">i", value))
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise OscProtocolError("OSC float must be finite")
            tags.append("f")
            payload.append(struct.pack(">f", value))
        elif isinstance(value, str):
            tags.append("s")
            payload.append(_osc_string(value))
        elif isinstance(value, (bytes, bytearray, memoryview)):
            blob = bytes(value)
            tags.append("b")
            payload.append(struct.pack(">i", len(blob)) + _padded(blob))
        elif value is None:
            tags.append("N")
        else:
            raise OscProtocolError(f"unsupported OSC argument type: {type(value).__name__}")
    packet = _osc_string(address) + _osc_string("," + "".join(tags)) + b"".join(payload)
    if len(packet) > MAX_OSC_PACKET_BYTES:
        raise OscProtocolError("OSC packet exceeds UDP payload limit")
    return packet


def _read_string(packet: bytes, offset: int) -> tuple[str, int]:
    if offset < 0 or offset >= len(packet):
        raise OscProtocolError("truncated OSC string")
    end = packet.find(b"\x00", offset)
    if end < 0:
        raise OscProtocolError("unterminated OSC string")
    next_offset = (end + 4) & ~3
    if next_offset > len(packet):
        raise OscProtocolError("truncated OSC string padding")
    try:
        value = packet[offset:end].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OscProtocolError("OSC string is not valid UTF-8") from exc
    return value, next_offset


def _unpack(packet: bytes, offset: int, fmt: str, size: int) -> tuple[Any, int]:
    if offset + size > len(packet):
        raise OscProtocolError("truncated OSC argument")
    return struct.unpack_from(fmt, packet, offset)[0], offset + size


def _decode_message(packet: bytes) -> tuple[str, tuple[Any, ...]]:
    address, offset = _read_string(packet, 0)
    _validate_address(address)
    tags, offset = _read_string(packet, offset)
    if not tags.startswith(","):
        raise OscProtocolError("OSC type tag string must start with ','")
    arguments: list[Any] = []
    for tag in tags[1:]:
        if tag == "i":
            value, offset = _unpack(packet, offset, ">i", 4)
        elif tag == "f":
            value, offset = _unpack(packet, offset, ">f", 4)
            if not math.isfinite(value):
                raise OscProtocolError("OSC float must be finite")
        elif tag == "s":
            value, offset = _read_string(packet, offset)
        elif tag == "b":
            length, offset = _unpack(packet, offset, ">i", 4)
            if length < 0 or offset + length > len(packet):
                raise OscProtocolError("invalid OSC blob length")
            value = packet[offset:offset + length]
            offset = (offset + length + 3) & ~3
            if offset > len(packet):
                raise OscProtocolError("truncated OSC blob padding")
        elif tag == "T":
            value = True
        elif tag == "F":
            value = False
        elif tag == "N":
            value = None
        elif tag == "h":
            value, offset = _unpack(packet, offset, ">q", 8)
        elif tag == "d":
            value, offset = _unpack(packet, offset, ">d", 8)
            if not math.isfinite(value):
                raise OscProtocolError("OSC double must be finite")
        else:
            raise OscProtocolError(f"unsupported OSC type tag: {tag!r}")
        arguments.append(value)
    if any(byte != 0 for byte in packet[offset:]):
        raise OscProtocolError("unexpected trailing OSC data")
    return address, tuple(arguments)


def decode_osc_packet(packet: bytes, *, _depth: int = 0) -> list[tuple[str, tuple[Any, ...]]]:
    """Decode an OSC message or bundle into a flat list of messages."""
    if not isinstance(packet, bytes) or not packet or len(packet) > MAX_OSC_PACKET_BYTES:
        raise OscProtocolError("invalid OSC packet size")
    if _depth > 8:
        raise OscProtocolError("OSC bundle nesting is too deep")
    if not packet.startswith(b"#bundle\x00"):
        return [_decode_message(packet)]
    if len(packet) < 16:
        raise OscProtocolError("truncated OSC bundle")
    offset = 16  # '#bundle\0' plus the 64-bit timetag.
    messages: list[tuple[str, tuple[Any, ...]]] = []
    while offset < len(packet):
        length, offset = _unpack(packet, offset, ">i", 4)
        if length <= 0 or offset + length > len(packet):
            raise OscProtocolError("invalid OSC bundle element length")
        messages.extend(decode_osc_packet(packet[offset:offset + length], _depth=_depth + 1))
        offset += length
    return messages


@dataclass(order=True)
class _ScheduledInput:
    deadline: float
    sequence: int
    action: str = field(compare=False)
    side: str = field(compare=False)
    pressed: bool = field(compare=False)
    guard: Callable[[], bool] | None = field(compare=False, default=None)
    pulse_id: int | None = field(compare=False, default=None)
    # "input" 走 _INPUT_ADDRESSES 的 action/side 对；"button" 走 _BUTTON_ADDRESSES，
    # 只用 action 存按钮名，side 留空。两者的 OSC 载荷类型不同（浮点 vs 整数），
    # 必须在分派时就分开，不能让调用方误把一种当另一种发出去。
    kind: str = field(compare=False, default="input")


_OSCQUERY_LOG_GLOB = os.path.join("%USERPROFILE%", "AppData", "LocalLow", "VRChat", "VRChat", "output_log_*.txt")
_OSCQUERY_PORT_RE = re.compile(rb"Advertising Service \S+ of type OSCQuery on (\d+)")
_OSCQUERY_PORT_TTL_S = 30.0
_oscquery_port_cache: tuple[float, int | None] = (-math.inf, None)
# 不走系统代理：127.0.0.1 也会被 HTTP(S)_PROXY 劫走。
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def vrchat_oscquery_port(log_glob: str | None = None) -> int | None:
    """VRChat 自己的 OSCQuery HTTP 端口（每次启动随机）：最新 output_log 里最后一条广播。

    只读日志里这一行端口号，不解析别的。30 s 缓存，失败返回 None。"""
    global _oscquery_port_cache
    now = time.monotonic()
    if log_glob is None and now - _oscquery_port_cache[0] < _OSCQUERY_PORT_TTL_S:
        return _oscquery_port_cache[1]
    port = None
    try:
        logs = glob.glob(os.path.expandvars(log_glob or _OSCQUERY_LOG_GLOB))
        if logs:
            with open(max(logs, key=os.path.getmtime), "rb") as fh:
                found = _OSCQUERY_PORT_RE.findall(fh.read())
            port = int(found[-1]) if found else None
    except (OSError, ValueError):
        port = None
    if log_glob is None:
        _oscquery_port_cache = (now, port)
    return port


def oscquery_value(port: int, address: str, timeout_s: float = 0.3) -> Any:
    """GET VRChat OSCQuery 节点的 VALUE（列表取首元素）。拿不到返回 None。"""
    try:
        with _LOCAL_OPENER.open(f"http://127.0.0.1:{int(port)}{address}", timeout=timeout_s) as resp:
            body = json.loads(resp.read(65536).decode("utf-8", "replace"))
    except (OSError, ValueError):
        return None
    value = body.get("VALUE") if isinstance(body, dict) else None
    if isinstance(value, list):
        value = value[0] if value else None
    return value


class VrchatOscBridge:
    """Own the OSC sockets, cache avatar feedback, and schedule safe input pulses."""

    def __init__(
        self,
        config: VrchatOscConfig,
        *,
        logger: Any = None,
        # perf_counter：OSC 接收时刻是 nav 航位推算的积分锚点，必须与 nav_online 同域。
        # time.monotonic 在 Windows 上是 GetTickCount64()，读数台阶 15.6 ms；nav 侧已改
        # perf_counter（2026-10-24），两边不同域会让 DeadReckoner 的 dt 出现 ±16 ms 偏移。
        clock: Callable[[], float] = time.perf_counter,
        wall_clock: Callable[[], float] = time.time,
        isolated_receiver: bool | None = None,
    ) -> None:
        self.config = config
        self.logger = logger
        self._clock = clock
        self._wall_clock = wall_clock
        self._isolated_receiver = isolated_receiver
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._send_socket: socket.socket | None = None
        self._receive_socket: socket.socket | None = None
        self._receive_proc: subprocess.Popen[bytes] | None = None
        self._pipe_thread: threading.Thread | None = None
        self._pipe_queue: queue.Queue[tuple[float, float, str, int, bytes]] = queue.Queue(maxsize=4096)
        self._scheduled: list[_ScheduledInput] = []
        self._schedule_sequence = itertools.count()
        self._pulse_sequence = itertools.count()
        self._started_pulses: set[int] = set()
        self._parameters: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # 速度必须按接收时刻保存，不能只读取最后一个参数再与较早的 WGC 帧配对。
        self._motion_history: deque[dict[str, float]] = deque(maxlen=512)
        # 竖直通道（VelocityY / Grounded）单独存：水平速度历史喂航位推算和视觉对齐，口径不能混。
        # 用途是录制与离线评估楼层/竖直位移；两者同样是变化驱动、无心跳。
        self._vertical_history: deque[dict[str, Any]] = deque(maxlen=512)
        # RECORDED_AVATAR_PARAMETERS + 眼高地址的逐条原始样本，只供录制。同一个 bundle 里的消息
        # 共用一个接收时刻，所以去重靠 seq 而不是时间戳。换 avatar 不清空，改记一条 avatar_change。
        self._param_history: deque[dict[str, Any]] = deque(maxlen=1024)
        self._param_seq = itertools.count(1)
        # /avatar/eyeheight* 的最新值（不在 /avatar/parameters/ 下，_parameters 不收）。
        self._avatar_values: dict[str, dict[str, Any]] = {}
        self._avatar_id: str | None = None
        self._avatar_changed_at_unix: float | None = None
        self._held_inputs: set[tuple[str, str]] = set()
        self._held_buttons: set[str] = set()
        # {axis: (value, expires_at, generation)}.  The generation prevents
        # an old expiry callback from zeroing a newer command for the same axis.
        self._active_axes: dict[str, tuple[float, float, int]] = {}
        self._axis_generation = itertools.count()
        self._receiver_listening = False
        self._sent_packets = 0
        self._send_failures = 0
        self._received_packets = 0
        self._decoded_messages = 0
        self._rejected_packets = 0
        self._last_send_at_unix: float | None = None
        self._last_receive_at_unix: float | None = None
        self._last_receive_at_monotonic: float | None = None
        self._last_error: str | None = None

    @property
    def thread_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        if not self.config.enabled or self.thread_alive:
            return
        self._stop_event.clear()
        self._wake_event.clear()
        try:
            self._send_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._send_socket.setblocking(False)
        except OSError as exc:
            self._record_error(f"could not create OSC send socket: {exc}")
            return
        receiver = None
        use_isolated = (
            self._isolated_receiver is True
            or (
                self._isolated_receiver is None
                and self._clock is time.perf_counter
                and self._wall_clock is time.time
                and getattr(sys, "executable", None)
                and not getattr(sys, "frozen", False)
            )
        )
        bound_handled = False
        if use_isolated:
            bound_handled = self._start_isolated_receiver()
        if not bound_handled:
            try:
                receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                receiver.bind((self.config.listen_host, self.config.listen_port))
                receiver.settimeout(0.02)
                self._receive_socket = receiver
                with self._lock:
                    self._receiver_listening = True
            except OSError as exc:
                # bind 失败时 receiver 已经持有一个 OS socket。它是局部变量，出作用域后
                # 会被 GC，但异常 traceback 一旦把它挂住，FD 就一直不释放——重试 start()
                # 会逐个累积到 EMFILE。而此时 self._receive_socket 仍是 None，stop()
                # （全文件唯一的回收点）根本拿不到它，所以必须在这里就关掉。
                # socket.close() 幂等，与 stop() 不会重复关。
                if receiver is not None:
                    try:
                        receiver.close()
                    except OSError:
                        pass
                self._receive_socket = None
                self._record_error(
                    f"could not listen on {self.config.listen_host}:{self.config.listen_port}: {exc}"
                )
        self._thread = threading.Thread(target=self._run, name="neko-vrchat-osc", daemon=True)
        self._thread.start()

    def _start_isolated_receiver(self) -> bool:
        """在独立轻量 Python 子进程中接收 UDP 并打系统级 perf_counter()，避免主进程 GIL 拖晚 OSC 时间戳。

        返回 True 表示已完成监听或已确认 bind 失败（无需退回同进程重复 bind）；
        返回 False 表示子进程启动/握手异常，调用方应退回同进程 socket 接收。
        """
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc: subprocess.Popen[bytes] | None = None
        try:
            proc = subprocess.Popen(
                [
                    sys.executable, "-S", "-u", "-c", _OSC_RELAY_SCRIPT,
                    str(self.config.listen_host),
                    str(int(self.config.listen_port)),
                    str(int(MAX_OSC_PACKET_BYTES)),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                creationflags=creationflags,
            )
            assert proc.stdout is not None
            # 限时等待子进程返回 4 字节 bind 握手，防止异常阻塞 start()。
            hdr_box: list[bytes | None] = [None]
            def _wait_hdr() -> None:
                hdr_box[0] = _read_exact(proc.stdout, _OSC_RELAY_HANDSHAKE.size)
            ht = threading.Thread(target=_wait_hdr, name="neko-osc-handshake", daemon=True)
            ht.start()
            ht.join(timeout=2.0)
            hdr = hdr_box[0]
            if ht.is_alive() or hdr is None:
                self._terminate_proc(proc)
                return False
            code, arg = _OSC_RELAY_HANDSHAKE.unpack(hdr)
            if code != 0:
                msg_b = _read_exact(proc.stdout, arg) if arg > 0 else b""
                msg = (msg_b or b"bind failed").decode("utf-8", "replace")
                self._terminate_proc(proc)
                self._record_error(
                    f"could not listen on {self.config.listen_host}:{self.config.listen_port}: {msg}"
                )
                return True
            self._pipe_queue = queue.Queue(maxsize=4096)
            self._receive_proc = proc
            with self._lock:
                self._receiver_listening = True
            self._pipe_thread = threading.Thread(
                target=self._pipe_reader_loop,
                args=(proc,),
                name="neko-osc-pipe",
                daemon=True,
            )
            self._pipe_thread.start()
            return True
        except OSError:
            if proc is not None:
                self._terminate_proc(proc)
            return False

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=0.5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def _pipe_reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        hdr_size = _OSC_RELAY_HDR.size
        unpack_hdr = _OSC_RELAY_HDR.unpack
        q = self._pipe_queue
        while not self._stop_event.is_set():
            hdr = _read_exact(stream, hdr_size)
            if hdr is None:
                break
            ts, tw, ip_len, port, pkt_len = unpack_hdr(hdr)
            if ip_len > 256 or pkt_len > MAX_OSC_PACKET_BYTES:
                break
            ip_b = _read_exact(stream, ip_len) if ip_len else b""
            pkt = _read_exact(stream, pkt_len) if pkt_len else b""
            if ip_b is None or pkt is None:
                break
            item = (ts, tw, ip_b.decode("ascii", "replace"), int(port), pkt)
            try:
                q.put_nowait(item)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(item)
                except queue.Full:
                    pass
        if not self._stop_event.is_set() and self._receive_proc is proc:
            with self._lock:
                self._receiver_listening = False
            self._record_error("isolated OSC receiver exited unexpectedly")

    def stop(self, timeout: float = 2.0) -> None:
        if self.config.enabled and self._send_socket is not None:
            self.cancel_scheduled_inputs(release=True)
        self._stop_event.set()
        self._wake_event.set()
        proc = self._receive_proc
        self._receive_proc = None
        if proc is not None:
            self._terminate_proc(proc)
        pipe_thread = self._pipe_thread
        if pipe_thread and pipe_thread.is_alive():
            pipe_thread.join(timeout)
        self._pipe_thread = None
        receiver = self._receive_socket
        if receiver is not None:
            try:
                receiver.close()
            except OSError:
                pass
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout)
        sender = self._send_socket
        if sender is not None:
            try:
                sender.close()
            except OSError:
                pass
        with self._lock:
            self._receiver_listening = False
        self._receive_socket = None
        self._send_socket = None
        self._thread = None

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message[:500]
        if self.logger:
            self.logger.warning("VRChat OSC: %s", message)

    def _send(self, address: str, arguments: Iterable[Any]) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "VRChat OSC is disabled"
        sender = self._send_socket
        if sender is None:
            return False, "VRChat OSC sender is not initialized"
        try:
            packet = encode_osc_message(address, arguments)
            sender.sendto(packet, (self.config.send_host, self.config.send_port))
        except (OSError, OscProtocolError) as exc:
            with self._lock:
                self._send_failures += 1
            self._record_error(str(exc))
            return False, str(exc)
        with self._lock:
            self._sent_packets += 1
            self._last_send_at_unix = self._wall_clock()
        return True, None

    def send_parameter(self, name: Any, value: Any) -> tuple[bool, str | None]:
        parameter = validate_parameter_name(name)
        normalized = normalize_parameter_value(value)
        return self._send(f"/avatar/parameters/{parameter}", (normalized,))

    def send_chatbox(self, text: Any, *, immediate: bool = True) -> tuple[bool, str | None]:
        """通过 /chatbox/input 发送聊天框文本。"""
        if not isinstance(text, str):
            return False, "text must be a string"
        if not isinstance(immediate, bool):
            return False, "immediate must be a boolean"
        message = text.replace("\x00", "").strip()
        if not message or len(message) > 144:
            return False, "text must be between 1 and 144 characters"
        return self._send("/chatbox/input", (message, immediate, False))

    def send_input(self, action: str, side: str, pressed: bool) -> tuple[bool, str | None]:
        if not isinstance(pressed, bool):
            return False, "pressed must be a boolean"
        normalized_action = str(action).strip().lower()
        normalized_side = str(side).strip().lower()
        address = _INPUT_ADDRESSES.get((normalized_action, normalized_side))
        if address is None:
            return False, "action/side must identify grab, use, or drop for left or right"
        with self._lock:
            sent, reason = self._send(address, (1 if pressed else 0,))
            if sent:
                key = (normalized_action, normalized_side)
                if pressed:
                    self._held_inputs.add(key)
                else:
                    self._held_inputs.discard(key)
        return sent, reason

    def send_button(self, button: str, pressed: bool) -> tuple[bool, str | None]:
        """Send one of VRChat's button-style input addresses.

        Button inputs require OSC integers (1/0), whereas movement axes use
        floats.  Keeping this path separate prevents callers from accidentally
        sending a float to e.g. ``/input/Jump``.
        """
        if not isinstance(pressed, bool):
            return False, "pressed must be a boolean"
        normalized = str(button).strip().lower().replace("-", "_")
        address = _BUTTON_ADDRESSES.get(normalized)
        if address is None:
            return False, f"unknown button: {button}"
        with self._lock:
            sent, reason = self._send(address, (1 if pressed else 0,))
            if sent:
                if pressed:
                    self._held_buttons.add(normalized)
                else:
                    self._held_buttons.discard(normalized)
        return sent, reason

    @staticmethod
    def _normalize_hold_ms(value: Any, default: int) -> int | None:
        if value is None:
            value = default
        if isinstance(value, bool):
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if (
            not math.isfinite(numeric)
            or not numeric.is_integer()
            or not _INPUT_HOLD_MIN_MS <= numeric <= _INPUT_HOLD_MAX_MS
        ):
            return None
        return int(numeric)

    def pulse_input(self, action: str, side: str, hold_ms: int | None = None) -> tuple[bool, str | None]:
        duration_ms = self._normalize_hold_ms(hold_ms, self.config.input_pulse_ms)
        if duration_ms is None:
            return False, f"hold_ms must be an integer between {_INPUT_HOLD_MIN_MS} and {_INPUT_HOLD_MAX_MS}"
        sent, reason = self.send_input(action, side, True)
        if not sent:
            return False, reason
        try:
            self._schedule_input(action, side, False, duration_ms / 1000.0)
        except (TypeError, ValueError) as exc:
            # Do not leave a pressed VRChat input behind if scheduling fails.
            self.send_input(action, side, False)
            return False, str(exc)
        return True, None

    def schedule_input_pulse(
        self,
        action: str,
        side: str,
        *,
        delay_s: float,
        hold_ms: int | None = None,
        guard: Callable[[], bool] | None = None,
    ) -> bool:
        if not self.config.enabled or self._send_socket is None:
            return False
        if isinstance(delay_s, bool):
            return False
        try:
            delay = float(delay_s)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(delay) or delay < 0.0:
            return False
        duration_ms = self._normalize_hold_ms(hold_ms, self.config.input_pulse_ms)
        if duration_ms is None:
            return False
        pulse_id = next(self._pulse_sequence)
        self._schedule_input(action, side, True, delay, guard=guard, pulse_id=pulse_id)
        self._schedule_input(
            action,
            side,
            False,
            delay + duration_ms / 1000.0,
            pulse_id=pulse_id,
        )
        return True

    def schedule_button_release(self, button: str, *, delay_s: float) -> bool:
        """安排一次延迟的按钮释放（``/input/Jump`` 等整数按钮地址）。

        跳跃这类按钮由调用方先同步按下、再由这里排释放，因为 VRChat 只在按下沿触发，
        必须让按下与释放隔开真实时间。急停时 ``cancel_scheduled_inputs`` 会清队列并
        统一释放所有按钮，所以这里排不上也不会留下卡住的键。
        """
        if not self.config.enabled or self._send_socket is None:
            return False
        if isinstance(delay_s, bool):
            return False
        try:
            delay = float(delay_s)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(delay) or delay < 0.0:
            return False
        normalized = str(button).strip().lower().replace("-", "_")
        if normalized not in _BUTTON_ADDRESSES:
            return False
        event = _ScheduledInput(
            self._clock() + delay,
            next(self._schedule_sequence),
            normalized,
            "",
            False,
            None,
            None,
            "button",
        )
        with self._lock:
            heapq.heappush(self._scheduled, event)
        self._wake_event.set()
        return True

    def _schedule_input(
        self,
        action: str,
        side: str,
        pressed: bool,
        delay_s: float,
        *,
        guard: Callable[[], bool] | None = None,
        pulse_id: int | None = None,
    ) -> None:
        normalized_action = str(action).strip().lower()
        normalized_side = str(side).strip().lower()
        if (normalized_action, normalized_side) not in _INPUT_ADDRESSES:
            raise ValueError("invalid VRChat OSC input")
        event = _ScheduledInput(
            self._clock() + max(0.0, delay_s),
            next(self._schedule_sequence),
            normalized_action,
            normalized_side,
            bool(pressed),
            guard,
            pulse_id,
        )
        with self._lock:
            heapq.heappush(self._scheduled, event)
        self._wake_event.set()

    def cancel_scheduled_inputs(self, *, release: bool) -> None:
        with self._lock:
            self._scheduled.clear()
            self._started_pulses.clear()
            held = tuple(self._held_inputs)
            held_buttons = tuple(self._held_buttons)
        if release:
            # Release known pressed inputs, then send all supported releases so
            # a lost local state update can never leave a VRChat button stuck.
            keys = set(held) | set(_INPUT_ADDRESSES)
            for action, side in sorted(keys):
                self.send_input(action, side, False)
            # Release button-style movement inputs too.  This is intentionally
            # separate from axis zeroing because VRChat expects integer 0 for
            # buttons and float 0.0 for axes.
            buttons = set(held_buttons) | set(_BUTTON_ADDRESSES)
            for button in sorted(buttons):
                self.send_button(button, False)
            self.stop_all_axes()
        self._wake_event.set()

    @staticmethod
    def _normalize_axis_value(value: Any, name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite number")
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(numeric) or not -1.0 <= numeric <= 1.0:
            raise ValueError(f"{name} must be between -1 and 1")
        return numeric

    @staticmethod
    def _normalize_axis_name(axis: Any) -> str:
        normalized = str(axis).strip().lower().replace("-", "_")
        if normalized not in _AXIS_ADDRESSES:
            raise ValueError(f"unknown axis: {axis}")
        return normalized

    def set_axes(
        self,
        values: Mapping[str, Any],
        duration_s: float = 0.0,
    ) -> tuple[bool, str | None]:
        """Set several float axes as one serialized command.

        Validation, packets, active-state bookkeeping, and rollback all happen
        under one lock. This prevents an emergency stop from landing between
        the two packets of a diagonal locomotion command.
        """
        if not isinstance(values, Mapping) or not values:
            return False, "axis values must be a non-empty object"
        if isinstance(duration_s, bool):
            return False, "axis duration must be a finite non-negative number"
        try:
            duration = float(duration_s)
        except (TypeError, ValueError, OverflowError):
            return False, "axis duration must be a finite non-negative number"
        if not math.isfinite(duration) or duration < 0.0:
            return False, "axis duration must be finite and non-negative"

        normalized: list[tuple[str, float]] = []
        try:
            for raw_axis, raw_value in values.items():
                axis = self._normalize_axis_name(raw_axis)
                numeric = self._normalize_axis_value(raw_value, "axis value")
                if duration == 0.0 and numeric != 0.0:
                    return False, "a non-zero axis value requires a positive duration"
                normalized.append((axis, numeric))
        except ValueError as exc:
            return False, str(exc)

        failures: list[str] = []
        with self._lock:
            for axis, numeric in normalized:
                sent, reason = self._send(_AXIS_ADDRESSES[axis], (numeric,))
                if not sent:
                    failures.append(f"{axis}: {reason or 'send failed'}")
                    break

            if failures:
                # Release every requested axis, including the one whose
                # non-zero packet failed, and retain bookkeeping when a zero
                # packet itself cannot be sent.
                for axis in dict.fromkeys(item[0] for item in normalized):
                    released, release_reason = self._send(_AXIS_ADDRESSES[axis], (0.0,))
                    if released:
                        self._active_axes.pop(axis, None)
                    else:
                        failures.append(f"{axis} rollback: {release_reason or 'send failed'}")
            else:
                expires_at = self._clock() + duration
                for axis, numeric in normalized:
                    if duration > 0.0:
                        self._active_axes[axis] = (
                            numeric,
                            expires_at,
                            next(self._axis_generation),
                        )
                    else:
                        self._active_axes.pop(axis, None)

        self._wake_event.set()
        if failures:
            return False, "; ".join(failures)[:500]
        return True, None

    def set_axis(self, axis: str, value: float, duration_s: float = 0.0) -> tuple[bool, str | None]:
        """持续设置一个移动/转向轴。"""
        return self.set_axes({axis: value}, duration_s)

    def stop_axes(self, axes: Iterable[str] | None = None) -> tuple[bool, str | None]:
        """立即归零指定的轴；没有指定时归零全部已知轴。

        Zero packets are sent while holding the state lock so a concurrent
        command cannot be inserted between state clearing and the safety
        release. Failed releases for active axes remain tracked and are
        retried by the expiry loop or a subsequent stop call.
        """
        if axes is None:
            requested = list(_AXIS_ADDRESSES)
        else:
            requested = []
            for raw_axis in axes:
                normalized = str(raw_axis).strip().lower().replace("-", "_")
                if normalized not in _AXIS_ADDRESSES:
                    return False, f"unknown axis: {raw_axis}"
                if normalized not in requested:
                    requested.append(normalized)
        failures: list[str] = []
        with self._lock:
            for axis in requested:
                address = _AXIS_ADDRESSES[axis]
                sent, reason = self._send(address, (0.0,))
                if sent:
                    self._active_axes.pop(axis, None)
                else:
                    failures.append(f"{axis}: {reason or 'send failed'}")
        self._wake_event.set()
        if failures:
            return False, "; ".join(failures)[:500]
        return True, None

    def stop_all_axes(self) -> tuple[bool, str | None]:
        """立即归零所有已知移动轴."""
        return self.stop_axes()

    def _run_axis_expirations(self) -> None:
        """检查并归零过期的轴。"""
        now = self._clock()
        expired: list[tuple[str, int]] = []
        with self._lock:
            for axis, (_value, expires_at, generation) in list(self._active_axes.items()):
                if now >= expires_at:
                    expired.append((axis, generation))
            # Keep the lock while sending the release.  This makes the
            # generation check and the physical zero packet one atomic action
            # relative to set_axis().
            for axis, generation in expired:
                current = self._active_axes.get(axis)
                if current is None or current[2] != generation:
                    continue
                sent, _reason = self._send(_AXIS_ADDRESSES[axis], (0.0,))
                if sent:
                    self._active_axes.pop(axis, None)

    def _run_due_inputs(self) -> None:
        now = self._clock()
        due: list[_ScheduledInput] = []
        with self._lock:
            while self._scheduled and self._scheduled[0].deadline <= now:
                due.append(heapq.heappop(self._scheduled))
        for event in due:
            if event.guard is not None:
                try:
                    if not event.guard():
                        continue
                except Exception as exc:
                    self._record_error(f"scheduled input guard failed: {exc}")
                    continue
            if event.pulse_id is not None and not event.pressed:
                with self._lock:
                    if event.pulse_id not in self._started_pulses:
                        continue
            if event.kind == "button":
                sent, _ = self.send_button(event.action, event.pressed)
            else:
                sent, _ = self.send_input(event.action, event.side, event.pressed)
            if event.pulse_id is not None:
                with self._lock:
                    if event.pressed:
                        if sent:
                            self._started_pulses.add(event.pulse_id)
                    else:
                        self._started_pulses.discard(event.pulse_id)

    @staticmethod
    def _safe_value(value: Any) -> Any:
        if isinstance(value, bytes):
            return {"blob_bytes": len(value)}
        return value

    def _handle_message(
        self,
        address: str,
        arguments: tuple[Any, ...],
        *,
        now_mono: float | None = None,
        now_wall: float | None = None,
    ) -> None:
        if now_wall is None:
            now_wall = self._wall_clock()
        if now_mono is None:
            now_mono = self._clock()
        if address == "/avatar/change" and arguments:
            avatar_id = str(arguments[0])[:256]
            with self._lock:
                if avatar_id != self._avatar_id:
                    self._parameters.clear()
                    self._avatar_values.clear()
                    self._motion_history.clear()
                    self._vertical_history.clear()
                self._avatar_id = avatar_id
                self._avatar_changed_at_unix = now_wall
                self._append_param_locked(now_mono, "avatar_change", avatar_id)
            return
        if address in _AVATAR_EYEHEIGHT_ADDRESSES and arguments:
            value = self._safe_value(arguments[0])
            with self._lock:
                self._avatar_values[address] = {"value": value, "received_at_monotonic": now_mono}
                self._append_param_locked(now_mono, address, value)
            return
        prefix = "/avatar/parameters/"
        if address.startswith(prefix) and arguments:
            name = address[len(prefix):]
            if not name or len(name) > 256:
                return
            record = {
                "value": self._safe_value(arguments[0]),
                "received_at_unix": now_wall,
                # 控制判据必须用单调时钟；系统时间校准不能让旧速度突然变新。
                "received_at_monotonic": now_mono,
            }
            with self._lock:
                self._parameters.pop(name, None)
                self._parameters[name] = record
                while len(self._parameters) > self.config.parameter_cache_size:
                    self._parameters.popitem(last=False)
                if name in RECORDED_AVATAR_PARAMETERS:
                    self._append_param_locked(now_mono, name, record["value"])
                if name in {"VelocityY", "Grounded"}:
                    vy = _numeric((self._parameters.get("VelocityY") or {}).get("value"))
                    g = (self._parameters.get("Grounded") or {}).get("value")
                    self._vertical_history.append({
                        "timestamp": now_mono,
                        "source": name,
                        "velocity_y": vy,
                        "grounded": g if isinstance(g, bool) else None,
                    })
                if name in {"VelocityX", "VelocityZ"}:
                    x = _numeric((self._parameters.get("VelocityX") or {}).get("value"))
                    z = _numeric((self._parameters.get("VelocityZ") or {}).get("value"))
                    x_at = _numeric((self._parameters.get("VelocityX") or {}).get("received_at_monotonic"))
                    z_at = _numeric((self._parameters.get("VelocityZ") or {}).get("received_at_monotonic"))
                    if x is not None and z is not None and x_at is not None and z_at is not None:
                        self._motion_history.append({
                            # 两轴时间差在服务端再次校验；这里保留各自时间，
                            # 不让一条旧轴值冒充当前帧的完整速度。
                            "timestamp": max(x_at, z_at),
                            "velocity_x": x,
                            "velocity_z": z,
                            "velocity_x_timestamp": x_at,
                            "velocity_z_timestamp": z_at,
                        })

    def _append_param_locked(self, timestamp: float, name: str, value: Any) -> None:
        self._param_history.append({"seq": next(self._param_seq), "timestamp": timestamp,
                                    "name": name, "value": value})

    def _ingest_packet(
        self,
        packet: bytes,
        sender: tuple[str, int],
        *,
        now_mono: float | None = None,
        now_wall: float | None = None,
    ) -> None:
        if self.config.allowed_sender and sender[0] != self.config.allowed_sender:
            with self._lock:
                self._rejected_packets += 1
            return
        try:
            messages = decode_osc_packet(packet)
        except OscProtocolError as exc:
            with self._lock:
                self._rejected_packets += 1
            self._record_error(f"rejected OSC packet: {exc}")
            return
        mono = float(now_mono) if (now_mono is not None and math.isfinite(now_mono)) else self._clock()
        wall = float(now_wall) if (now_wall is not None and math.isfinite(now_wall)) else self._wall_clock()
        with self._lock:
            self._received_packets += 1
            self._decoded_messages += len(messages)
            self._last_receive_at_monotonic = mono
            self._last_receive_at_unix = wall
            self._last_error = None
        for address, arguments in messages:
            self._handle_message(address, arguments, now_mono=mono, now_wall=wall)

    def _receive_once(self) -> None:
        if self._receive_proc is not None:
            q = self._pipe_queue
            try:
                first = q.get(timeout=0.02)
            except queue.Empty:
                return
            ts, tw, ip, port, pkt = first
            self._ingest_packet(pkt, (ip, port), now_mono=ts, now_wall=tw)
            for _ in range(127):
                try:
                    ts, tw, ip, port, pkt = q.get_nowait()
                except queue.Empty:
                    break
                self._ingest_packet(pkt, (ip, port), now_mono=ts, now_wall=tw)
            return
        receiver = self._receive_socket
        if receiver is None:
            self._wake_event.wait(0.02)
            self._wake_event.clear()
            return
        try:
            packet, sender = receiver.recvfrom(MAX_OSC_PACKET_BYTES)
        except socket.timeout:
            return
        except OSError as exc:
            if not self._stop_event.is_set():
                self._record_error(f"OSC receive failed: {exc}")
            return
        self._ingest_packet(packet, sender)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._run_due_inputs()
            self._run_axis_expirations()
            self._receive_once()
        with self._lock:
            self._receiver_listening = False

    def snapshot(self, *, include_parameters: bool = True) -> dict[str, Any]:
        now = self._clock()
        # 诊断面板要能在未 arm 时也看到「VRChat 有没有在回传移动」——导航器的
        # last_motion 只在 tick 里刷新，授权解除后就冻住了。
        motion = self.motion_feedback()
        with self._lock:
            age_ms = None
            if self._last_receive_at_monotonic is not None:
                age_ms = max(0.0, (now - self._last_receive_at_monotonic) * 1000.0)
            result: dict[str, Any] = {
                "enabled": self.config.enabled,
                "send_target": f"{self.config.send_host}:{self.config.send_port}",
                "listen_address": f"{self.config.listen_host}:{self.config.listen_port}",
                "receiver_listening": self._receiver_listening,
                "receiver_isolated": self._receive_proc is not None,
                "thread_alive": self.thread_alive,
                "connection": "detected" if self._last_receive_at_monotonic is not None else "unknown",
                "avatar_id": self._avatar_id,
                "avatar_changed_at_unix": self._avatar_changed_at_unix,
                "parameter_count": len(self._parameters),
                "held_inputs": [f"{action}_{side}" for action, side in sorted(self._held_inputs)],
                "held_buttons": sorted(self._held_buttons),
                "scheduled_inputs": len(self._scheduled),
                "active_axes": {
                    axis: {
                        "value": value,
                        "remaining_ms": max(0.0, (expires_at - now) * 1000.0),
                    }
                    for axis, (value, expires_at, _generation) in sorted(self._active_axes.items())
                },
                "sent_packets": self._sent_packets,
                "send_failures": self._send_failures,
                "received_packets": self._received_packets,
                "decoded_messages": self._decoded_messages,
                "rejected_packets": self._rejected_packets,
                "last_send_at_unix": self._last_send_at_unix,
                "last_receive_at_unix": self._last_receive_at_unix,
                "last_receive_age_ms": age_ms,
                "last_error": self._last_error,
                "delivery_confirmation": "unavailable",
                "motion": motion,
            }
            if include_parameters:
                result["parameters"] = dict(self._parameters)
            return result

    def motion_feedback(self, *, max_age_ms: int = 2000) -> dict[str, Any]:
        """从 VRChat 内置 Avatar 参数读取实际移动反馈。

        这是全仓库唯一一条「VRChat 说我动了没有」的通路：AnyaDance 与 OSC 都只能
        确认本机发送成功，`accepted=true` 从来不代表角色真的移动了。有了它，导航
        器才能区分「正在前进」和「顶着墙推摇杆」。

        两个必须记住的前提：

        1. **参数名已实机验证（2026-08-23），但仍要防缺配。** 实测 ``VelocityX/Y/Z``、
           ``AngularY``、``Grounded`` 会回传，且 ``VelocityX/Z`` 是 avatar 本地系。
           不过内置参数只有在 avatar 的参数列表里存在时才会被驱动并回传；换一个没配
           的 avatar 就一个都收不到。此时返回 ``available=false`` 并给出 ``expected``，
           绝不猜一个速度出来。
        2. **VelocityX/Z 只在角色移动时回传。** 因此速度记录是一次短命的运动
           样本，不是可以永久保持的状态。静止时没有新包完全正常，但旧的 0 或旧的
           移动速度都不能冒充当前速度；样本超过 ``max_age_ms`` 后统一返回
           ``available=false``。导航器会结合「前进命令何时开始」判断样本是不是本次
           命令产生的。当前 Avatar 曾经回传过 X/Z 后，前进宽限结束后的持续沉默
           才能解释为零速度；从未证明支持这些参数时仍保持不可观测。
        """
        try:
            limit_ms = max(0, int(max_age_ms))
        except (TypeError, ValueError, OverflowError):
            limit_ms = 2000
        now_mono = self._clock()
        now_wall = self._wall_clock()
        with self._lock:
            link_age_ms = (
                None
                if self._last_receive_at_monotonic is None
                else max(0.0, (now_mono - self._last_receive_at_monotonic) * 1000.0)
            )
            records = {
                name: dict(self._parameters[name])
                for name in BUILTIN_MOTION_PARAMETERS
                if name in self._parameters
            }
        result: dict[str, Any] = {
            "available": False,
            "reason": None,
            "expected": list(BUILTIN_MOTION_PARAMETERS),
            "present": sorted(records),
            # X/Z 都曾由当前 Avatar 回传，才说明“移动时有反馈、静止时沉默”这套
            # 语义已经得到证明。/avatar/change 会清空 records，不会错误继承能力。
            "horizontal_feedback_confirmed": all(
                name in records for name in ("VelocityX", "VelocityZ")
            ),
            "link_age_ms": None if link_age_ms is None else round(link_age_ms, 1),
            "value_age_ms": None,
            "speed_mps": None,
            "horizontal_speed_mps": None,
            "vertical_speed_mps": None,
            # 原始轴值与派生比值。hypot 会丢掉方向，而「撞墙」和「畅通」的区别
            # 恰恰只在方向里：VRChat 的角色控制器把移动投影到墙面上，所以斜撞
            # 墙时前进分量塌陷、侧滑分量抬起，速度模长却未必小。实测确认这两轴
            # 是 avatar 本地系（转 90° 后仍是 Z 主导），因此无需先按 HMD yaw 旋转。
            "velocity_x": None,
            "velocity_z": None,
            "forward_ratio": None,
            "slip_ratio": None,
            "angular_speed": None,
            # AngularY 和 VelocityX/Z 各有各的回传时机，共用一个 value_age_ms 会让
            # 「这一拍转过没有」误判成「这一段一直在转」。单独给它一个年龄，读的人
            # 才能判断手里这个角速度是不是本次采样窗口里的新包。
            "angular_age_ms": None,
            "grounded": None,
            "upright": None,
        }
        if not self.config.enabled:
            result["reason"] = "osc_disabled"
            return result
        if link_age_ms is None:
            result["reason"] = "no_feedback_received"
            return result

        axes: dict[str, float] = {}
        newest_received: float | None = None
        newest_received_mono: float | None = None
        for name in _VELOCITY_AXIS_PARAMETERS:
            record = records.get(name)
            if record is None:
                continue
            value = _numeric(record.get("value"))
            if value is None:
                continue
            axes[name] = value
            # 水平移动反馈只能由 X/Z 刷新；跳跃产生的新 VelocityY 不能给一条旧的
            # 水平速度续命，否则贴墙下落会被误读成仍在向前走。
            if name in {"VelocityX", "VelocityZ"}:
                received = _numeric(record.get("received_at_unix"))
                if received is not None and (newest_received is None or received > newest_received):
                    newest_received = received
                received_mono = _numeric(record.get("received_at_monotonic"))
                if received_mono is not None and (
                    newest_received_mono is None or received_mono > newest_received_mono
                ):
                    newest_received_mono = received_mono
        if not axes:
            # 参数名可能不对，也可能 avatar 根本没配。两者都不是「速度为零」。
            result["reason"] = "velocity_parameters_absent"
            return result
        if "VelocityX" not in axes and "VelocityZ" not in axes:
            result["reason"] = "horizontal_velocity_parameters_absent"
            return result

        vx = axes.get("VelocityX", 0.0)
        vy = axes.get("VelocityY", 0.0)
        vz = axes.get("VelocityZ", 0.0)
        horizontal = math.hypot(vx, vz)
        speed = math.sqrt(horizontal * horizontal + vy * vy)

        if newest_received_mono is not None:
            value_age_ms = max(0.0, (now_mono - newest_received_mono) * 1000.0)
        else:
            # 兼容进程内可能由旧测试/适配器注入的历史记录。
            value_age_ms = (
                None if newest_received is None else max(0.0, (now_wall - newest_received) * 1000.0)
            )
        result["value_age_ms"] = None if value_age_ms is None else round(value_age_ms, 1)
        # VelocityX/Z 只在移动时回传，所以任何旧速度（包括旧的 0）都只是历史样本。
        # 不能用其他 OSC 参数的活跃度替它续命，也不能把静止沉默伪造成实时零速度。
        # limit_ms = max(0, int(max_age_ms))（:927）明确允许 0，语义是"任何历史样本
        # 都不算数"，与 docstring 的承诺一致；写成 `(limit_ms and ...)` 会把 0 当成
        # "不检查"，反而收到任意旧的速度值且 available=True。
        if value_age_ms is None or limit_ms <= 0 or value_age_ms > limit_ms:
            result["reason"] = "velocity_feedback_quiet"
            return result

        result["available"] = True
        result["horizontal_speed_mps"] = round(horizontal, 4)
        result["vertical_speed_mps"] = round(vy, 4)
        result["speed_mps"] = round(speed, 4)
        result["velocity_x"] = round(vx, 4)
        result["velocity_z"] = round(vz, 4)
        # 比值按水平模长归一，不含 Y：贴着墙下滑时 Y 很大，算进分母会把
        # 「前进被挡住」稀释成看起来还在走。静止时分母无意义，留 None 而不是
        # 0.0——0.0 会被读成「正对着墙」，那是完全不同的结论。
        if horizontal > _RESTING_SPEED_MPS:
            result["forward_ratio"] = round(vz / horizontal, 4)
            result["slip_ratio"] = round(vx / horizontal, 4)
        angular_record = records.get("AngularY") or {}
        angular = _numeric(angular_record.get("value"))
        if angular is not None:
            result["angular_speed"] = round(angular, 4)
            angular_mono = _numeric(angular_record.get("received_at_monotonic"))
            if angular_mono is not None:
                result["angular_age_ms"] = round(
                    max(0.0, (now_mono - angular_mono) * 1000.0), 1
                )
            else:
                angular_wall = _numeric(angular_record.get("received_at_unix"))
                if angular_wall is not None:
                    result["angular_age_ms"] = round(
                        max(0.0, (now_wall - angular_wall) * 1000.0), 1
                    )
        upright = _numeric((records.get("Upright") or {}).get("value"))
        if upright is not None:
            result["upright"] = round(upright, 4)
        grounded = (records.get("Grounded") or {}).get("value")
        if isinstance(grounded, bool):
            result["grounded"] = grounded
        return result

    def motion_history(self, *, limit: int = 512) -> list[dict[str, float]]:
        """返回带 OSC 接收单调时间的速度样本，供视觉帧对齐。"""
        try:
            size = max(1, min(512, int(limit)))
        except (TypeError, ValueError, OverflowError):
            size = 512
        with self._lock:
            return [dict(item) for item in list(self._motion_history)[-size:]]

    def vertical_history(self, *, limit: int = 512) -> list[dict[str, Any]]:
        """VelocityY / Grounded 的接收样本（单调时钟）。每条是收到其中一个参数那一刻两者的最新值，
        ``source`` 标明这条是谁触发的。"""
        try:
            size = max(1, min(512, int(limit)))
        except (TypeError, ValueError, OverflowError):
            size = 512
        with self._lock:
            return [dict(item) for item in list(self._vertical_history)[-size:]]

    def param_history(self, *, limit: int = 1024) -> list[dict[str, Any]]:
        """RECORDED_AVATAR_PARAMETERS、/avatar/eyeheight* 和 avatar 切换的逐条原始样本（单调时钟）。

        每条 ``{"seq", "timestamp", "name", "value"}``；``seq`` 严格递增，消费方按它去重。"""
        try:
            size = max(1, min(1024, int(limit)))
        except (TypeError, ValueError, OverflowError):
            size = 1024
        with self._lock:
            return [dict(item) for item in list(self._param_history)[-size:]]

    def avatar_scale_snapshot(self, query: bool = False) -> dict[str, Any]:
        """录制开始时的缓存值：缩放参数变化驱动、不改就不重发，只靠 param_history 会缺开头。

        只含已经收到过的键；``None`` 不代表 0。``query=True`` 且缓存里没有眼高时，
        向 VRChat 的 OSCQuery 直接 GET ``/avatar/eyeheight``（插件刚启动、没改过缩放时缓存是空的），
        取到就写进 ``/avatar/eyeheight`` 并标 ``eyeheight_via = "oscquery"``。"""
        with self._lock:
            out: dict[str, Any] = {"avatar_id": self._avatar_id}
            for name in RECORDED_AVATAR_PARAMETERS:
                rec = self._parameters.get(name)
                if rec is not None:
                    out[name] = rec.get("value")
            for address in _AVATAR_EYEHEIGHT_ADDRESSES:
                rec = self._avatar_values.get(address)
                if rec is not None:
                    out[address] = rec.get("value")
        if query and out.get("EyeHeightAsMeters") is None and out.get("/avatar/eyeheight") is None:
            port = vrchat_oscquery_port()
            value = None if port is None else _numeric(oscquery_value(port, "/avatar/eyeheight"))
            if value is not None:
                out["/avatar/eyeheight"] = value
                out["eyeheight_via"] = "oscquery"
        return out

    def awareness(self) -> dict[str, Any]:
        with self._lock:
            parameters = {
                name: dict(self._parameters[name])
                for name in self.config.awareness_parameters
                if name in self._parameters
            }
            detected = self._last_receive_at_monotonic is not None
            avatar_id = self._avatar_id
        motion = self.motion_feedback()
        # 内置移动参数已经由 ``motion`` 汇总；再在摘要里逐个列出来只会把真正需要
        # 人读的动作状态参数淹掉。
        summary_parameters = {
            name: record
            for name, record in parameters.items()
            if name not in BUILTIN_MOTION_PARAMETERS
        }
        if not self.config.enabled:
            summary = "VRChat OSC 已禁用。"
        elif not detected:
            summary = "尚未收到 VRChat OSC 回传；发送状态不能证明 VRChat 已接收。"
        elif summary_parameters:
            values = "、".join(f"{name}={record['value']}" for name, record in summary_parameters.items())
            summary = f"已收到 VRChat OSC；动作参数：{values}。"
        else:
            summary = "已收到 VRChat OSC，但尚无配置的动作状态参数。"
        if motion["available"]:
            summary += f"实测水平速度 {motion['horizontal_speed_mps']} m/s。"
        elif detected and self.config.enabled:
            summary += "VRChat 未回传内置移动参数，无法确认自己是否真的在移动。"
        return {
            "enabled": self.config.enabled,
            "connection": "detected" if detected else "unknown",
            "avatar_id": avatar_id,
            "parameters": parameters,
            "motion": motion,
            "summary": summary,
            "pose_feedback_available": False,
            "pickup_confirmation_available": False,
        }


__all__ = [
    "BUILTIN_MOTION_PARAMETERS",
    "MAX_OSC_PACKET_BYTES",
    "OscProtocolError",
    "VrchatOscBridge",
    "decode_osc_packet",
    "encode_osc_message",
    "normalize_parameter_value",
    "validate_parameter_name",
]
