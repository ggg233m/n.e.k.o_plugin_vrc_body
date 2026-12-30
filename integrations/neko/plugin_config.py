"""N.E.K.O 桥接配置。只校验连接、聊天转发和插件实际使用的工具参数。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name, {})
    return value if isinstance(value, Mapping) else {}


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
class PluginConfig:
    backend: BackendConnectionConfig = BackendConnectionConfig()
    chatbox_relay: ChatboxRelayConfig = ChatboxRelayConfig()
    frame_max_per_minute: int = 10
    default_duration_ms: int = 600
    max_action_duration_ms: int = 5000
    input_primary: str = "anyadance"
    input_pulse_ms: int = 100
    osc_enabled: bool = True

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "PluginConfig":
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
        if "\x00" in backend_token:
            raise ValueError("backend.token contains NUL")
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

        # 保留旧清单中工具参数的键名。动作执行前的最终校验由服务负责。
        primary = str(_section(root, "input").get("primary", "anyadance")).strip().lower() or "anyadance"
        if primary not in {"anyadance", "osc"}:
            raise ValueError("input.primary must be anyadance or osc")
        maximum = _bounded_int(
            _section(root, "safety").get("max_action_duration_ms"), cls.max_action_duration_ms,
            minimum=100, maximum=30000, name="safety.max_action_duration_ms",
        )
        return cls(
            backend=backend_config,
            chatbox_relay=chatbox_relay_config,
            frame_max_per_minute=_bounded_int(
                _section(root, "vision").get("frame_max_per_minute"), cls.frame_max_per_minute,
                minimum=0, maximum=60, name="vision.frame_max_per_minute",
            ),
            default_duration_ms=_bounded_int(
                _section(root, "motion").get("default_duration_ms"), cls.default_duration_ms,
                minimum=100, maximum=maximum, name="motion.default_duration_ms",
            ),
            max_action_duration_ms=maximum,
            input_primary=primary,
            osc_enabled=_boolean(
                _section(root, "vrchat_osc").get("enabled"), cls.osc_enabled, name="vrchat_osc.enabled",
            ),
            input_pulse_ms=_bounded_int(
                _section(root, "vrchat_osc").get("input_pulse_ms"), cls.input_pulse_ms,
                minimum=20, maximum=1000, name="vrchat_osc.input_pulse_ms",
            ),
        )
