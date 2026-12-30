"""为轻量插件外壳提供本机回环 IPC 客户端和兼容代理。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import base64
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen


class BackendUnavailable(RuntimeError):
    """独立后端当前不可访问。"""

    status_code: int | None = None


class BackendRejected(BackendUnavailable):
    """后端已响应，但拒绝了请求（通常是 4xx schema/lifecycle 错误）。"""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _parse_backend_url(url: str) -> tuple[str, str, int, str]:
    parsed = urlparse(str(url or "").strip())
    scheme = (parsed.scheme or "http").lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"unsupported backend URL scheme: {scheme!r}")
    host = (parsed.hostname or "").strip()
    if not host:
        raise ValueError(f"backend URL missing host: {url!r}")
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80
    if not (1 <= int(port) <= 65535):
        raise ValueError(f"invalid backend URL port: {port!r}")
    base_path = (parsed.path or "").rstrip("/")
    return scheme, host, int(port), base_path


@dataclass(frozen=True)
class RemoteOscConfig:
    enabled: bool = True
    input_pulse_ms: int = 100


class BackendClient:
    """连接独立运行或本机托管的身体后端服务。

    - ``external`` 模式（推荐解耦形态）：仅作为纯 HTTP 客户端连接到已经独立运行
      的后端（如 ``http://127.0.0.1:48912``），不拉起子进程、不在插件退出时关闭
      后端，且支持后端任意先后启停自动重连。
    - ``managed`` 模式（兼容旧行为）：由客户端自行拉起并托管一个本地后端子进程。
    """

    def __init__(
        self,
        config_data: Mapping[str, Any],
        config_dir: str | Path,
        *,
        state_dir: str | Path | None = None,
        logger: Any = None,
    ) -> None:
        self.config_data = dict(config_data)
        self.config_dir = str(config_dir)
        # 安装目录只读：往里写运行时文件会让宿主的打包元数据校验失配，重启时
        # 被迫改走隔离扫描 worker。详见 BackendService.__init__ 的注释。
        self.state_dir = str(state_dir) if state_dir is not None else str(config_dir)
        self.logger = logger

        backend_raw = self.config_data.get("backend")
        backend_cfg = backend_raw if isinstance(backend_raw, Mapping) else {}
        env_mode = os.environ.get("NEKO_VRC_BODY_BACKEND_MODE", "").strip().lower()
        env_url = os.environ.get("NEKO_VRC_BODY_BACKEND_URL", "").strip()
        env_token = os.environ.get("NEKO_VRC_BODY_BACKEND_TOKEN", "").strip()

        cfg_mode = str(backend_cfg.get("mode") or "").strip().lower()
        cfg_url = str(backend_cfg.get("url") or "").strip()
        cfg_token = str(backend_cfg.get("token") or "").strip()
        try:
            raw_health_timeout = float(backend_cfg.get("health_timeout_s", 1.5))
        except (TypeError, ValueError):
            raw_health_timeout = 1.5
        self.health_timeout_s = min(15.0, max(0.2, raw_health_timeout))

        if env_mode in {"external", "managed"}:
            resolved_mode = env_mode
        elif env_url:
            resolved_mode = "external"
        elif cfg_mode in {"external", "managed"}:
            resolved_mode = cfg_mode
        elif cfg_url:
            resolved_mode = "external"
        else:
            # 保持空配置单元测试的托管子进程默认语义不变；实际插件通过 plugin.toml
            # 里的 [backend] mode="external" 走完全解耦路径。
            resolved_mode = "managed"

        self.mode: str = resolved_mode
        self.external: bool = resolved_mode == "external"
        self.scheme: str = "http"
        self.host: str = "127.0.0.1"
        self.base_path: str = ""
        self.port: int = 0
        self.token: str = ""
        self._last_health_ok: bool = False

        if self.external:
            resolved_url = env_url or cfg_url or "http://127.0.0.1:48912"
            resolved_token = env_token or cfg_token or "dev"
            self.scheme, self.host, self.port, self.base_path = _parse_backend_url(resolved_url)
            self.token = resolved_token

        self.process: subprocess.Popen[Any] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None
        # 宿主插件会频繁发送控制命令。为快速路径保留一个本地 HTTP/1.1 连接，
        # 避免每次 OSC/动作请求都重新进行 TCP 握手。
        self._fast_connection: http.client.HTTPConnection | None = None
        osc = self.config_data.get("vrchat_osc")
        osc_mapping = osc if isinstance(osc, Mapping) else {}
        raw_enabled = osc_mapping.get("enabled", True)
        enabled = raw_enabled if isinstance(raw_enabled, bool) else True
        try:
            input_pulse_ms = int(osc_mapping.get("input_pulse_ms", 100) or 100)
        except (TypeError, ValueError, OverflowError):
            input_pulse_ms = 100
        self.osc_config = RemoteOscConfig(
            enabled=enabled,
            input_pulse_ms=min(1000, max(20, input_pulse_ms)),
        )
        self.scheduler = RemoteScheduler(self)
        self.osc = RemoteOsc(self)
        self.controller_input = RemoteControllerInput(self)
        self.autonomy = RemoteAutonomy(self)
        self.driver_log = RemoteDriverLog(self)
        self.vmc_idle = RemoteVmcIdle(self)
        self.host_vmc = RemoteHostVmc(self)
        self.vision = RemoteVision(self)
        self.navmesh = RemoteNavmesh(self)
        self.ardy = RemoteArdy(self)
        self.executive = RemoteExecutive(self)
        self._request_lock = threading.RLock()

    @property
    def base_url(self) -> str:
        if not self.port:
            return ""
        return f"{self.scheme}://{self.host}:{self.port}{self.base_path}"

    def connection_info(self) -> dict[str, Any]:
        proc = self.process
        managed_pid = proc.pid if (proc is not None and proc.poll() is None) else None
        return {
            "mode": self.mode,
            "external": self.external,
            "url": self.base_url,
            "host": self.host,
            "port": self.port,
            "reachable": bool(self._last_health_ok),
            "managed_pid": managed_pid,
        }

    def start(self, *, timeout_s: float = 10.0, _retry: int = 0) -> None:
        if self.external:
            # 外部独立后端模式：绝不拉起子进程；做一次非阻断健康探测，即使后端尚未启动
            # 也保留客户端与代理绑定，等后端启动或重启后自动连通。
            probe_timeout = min(max(0.2, float(self.health_timeout_s)), max(0.2, float(timeout_s)))
            try:
                response = self.request("GET", "/health", timeout_s=probe_timeout)
                self._last_health_ok = bool(response.get("ok") is True)
                if self.logger is not None:
                    self.logger.info(
                        "Connected to external AnyaDance backend at %s (ok=%s)",
                        self.base_url,
                        self._last_health_ok,
                    )
            except Exception as exc:
                self._last_health_ok = False
                if self.logger is not None:
                    self.logger.warning(
                        "External AnyaDance backend not ready yet at %s (%s); will auto-connect once online",
                        self.base_url,
                        exc,
                    )
            return

        if self.process is not None and self.process.poll() is None:
            return
        self.scheme = "http"
        self.host = "127.0.0.1"
        self.base_path = ""
        self.port = _free_loopback_port()
        self.token = base64.urlsafe_b64encode(os.urandom(24)).decode("ascii")
        encoded_config = base64.urlsafe_b64encode(
            json.dumps(self.config_data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        # 旧全量包仍支持托管启动。独立桥接包不携带运行时。
        project_dir = Path(__file__).resolve().parent
        backend_dir = project_dir / "backend"
        if not (backend_dir / "process.py").is_file():
            raise BackendUnavailable("轻量插件需要已独立启动的 VRC Body，请使用 external 模式")
        env = os.environ.copy()
        package_parent = str(project_dir.parent)
        old_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = package_parent if not old_pythonpath else package_parent + os.pathsep + old_pythonpath
        command = [
            sys.executable,
            str(backend_dir / "process.py"),
            "--host=127.0.0.1",
            f"--port={self.port}",
            # ``urlsafe_b64encode`` 可能合法地以 ``-`` 开头。使用
            # ``--name=value`` 形式传参，避免 argparse 把这类令牌/配置内容
            # 误当成另一个选项。
            f"--token={self.token}",
            f"--config-dir={self.config_dir}",
            f"--state-dir={self.state_dir}",
            f"--config-json={encoded_config}",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            command,
            cwd=project_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
        stderr = self.process.stderr
        if stderr is not None:
            self._stderr_lines.clear()
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(stderr,),
                name="neko-backend-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
        deadline = time.monotonic() + max(1.0, timeout_s)
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                break
            try:
                response = self.request("GET", "/health", timeout_s=0.5)
                if response.get("ok") is True:
                    self._last_health_ok = True
                    return
            except Exception as exc:
                last_error = exc
            time.sleep(0.1)
        process = self.process
        self.process = None
        # 读取错误管道前先终止仍在运行的子进程；否则启动超时时读取活动管道
        # 可能永久阻塞。
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        stderr_thread = self._stderr_thread
        if stderr_thread is not None:
            stderr_thread.join(timeout=1.0)
        self._stderr_thread = None
        # Popen 不会替调用方关闭 PIPE；启动失败时也要显式释放读取端，避免
        # 重试或测试结束后留下 BufferedReader 警告。
        if process is not None and process.stderr is not None:
            try:
                process.stderr.close()
            except OSError:
                pass
        child_error = "".join(self._stderr_lines).strip()
        detail = child_error or str(last_error or "process exited")
        # Windows 可能在探测和子进程绑定之间暂时占用临时端口；使用新端口重试，
        # 避免瞬时竞争导致插件启动失败。
        if _retry < 2 and ("10013" in detail or "10048" in detail or "address" in detail.lower()):
            self.port = 0
            self.token = ""
            return self.start(timeout_s=timeout_s, _retry=_retry + 1)
        raise BackendUnavailable(f"backend did not become ready: {detail[:500]}")

    def _drain_stderr(self, stream: Any) -> None:
        try:
            for raw_line in iter(stream.readline, b""):
                self._stderr_lines.append(raw_line.decode("utf-8", errors="replace"))
        except (OSError, ValueError):
            return

    def stop(self) -> None:
        if self.external:
            # 解耦约束：插件关闭或重载时只释放本侧连接，绝不向外部独立后端发 /shutdown。
            self._close_fast_connection()
            self._last_health_ok = False
            return
        process = self.process
        self.process = None
        if process is None:
            self._close_fast_connection()
            return
        try:
            if process.poll() is None:
                try:
                    self.request("POST", "/shutdown", {}, timeout_s=1.0)
                except Exception:
                    process.terminate()
                # /shutdown 是「先回包、再拆卸」：后端的拆卸链给 LAS2 收尾留了 3 s 上限，
                # 再加 HTTP 收尾，实测 ~3.5 s。这里给到 8 s 才不会在真正优雅退出的路上
                # 抢先 TerminateProcess —— 那样虽然进程也没了，但录制/共享内存收尾全丢。
                # （后端自身另有 20 s 硬时限看门狗兜底，不会无限等。）
                try:
                    process.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
            stderr_thread = self._stderr_thread
            if stderr_thread is not None:
                stderr_thread.join(timeout=1.0)
            self._stderr_thread = None
            if process.stderr is not None:
                try:
                    process.stderr.close()
                except OSError:
                    pass
        finally:
            self._close_fast_connection()
            self.port = 0
            self.token = ""

    def _close_fast_connection(self) -> None:
        connection = self._fast_connection
        self._fast_connection = None
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass

    def fast_request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 1.0,
    ) -> dict[str, Any]:
        """通过复用连接发送低延迟本地请求。

        普通 ``request`` 方法刻意保留基于 urllib 的行为，以兼容旧调用和诊断。
        控制面调用方使用本方法，使重复的 OSC/动作命令无需重新连接回环 HTTP
        服务。过期的 keep-alive 套接字会重试一次。
        """
        if not self.port or not self.token:
            raise BackendUnavailable("backend is not started")
        body = None if payload is None else json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
            "X-Neko-Backend-Token": self.token,
        }
        with self._request_lock:
            for attempt in range(2):
                try:
                    connection = self._fast_connection
                    if connection is None:
                        conn_cls = (
                            http.client.HTTPSConnection
                            if self.scheme == "https"
                            else http.client.HTTPConnection
                        )
                        connection = conn_cls(
                            self.host,
                            self.port,
                            timeout=timeout_s,
                        )
                        self._fast_connection = connection
                    else:
                        connection.timeout = timeout_s
                    connection.request(method, f"{self.base_path}{path}", body=body, headers=headers)
                    response = connection.getresponse()
                    raw = response.read()
                    try:
                        value = json.loads(raw.decode("utf-8"))
                    except (UnicodeError, ValueError) as exc:
                        raise BackendUnavailable("backend returned invalid JSON") from exc
                    if not isinstance(value, dict):
                        raise BackendUnavailable("backend returned a non-object response")
                    if response.status >= 400:
                        message = value.get("error") or f"HTTP {response.status}"
                        if response.status in {400, 422}:
                            raise BackendRejected(str(message), status_code=response.status)
                        raise BackendUnavailable(str(message))
                    if "error" in value and len(value) == 1:
                        raise BackendUnavailable(str(value["error"]))
                    self._last_health_ok = True
                    return value
                except BackendUnavailable:
                    raise
                except BackendRejected:
                    raise
                except (
                    OSError,
                    TimeoutError,
                    http.client.HTTPException,
                ) as exc:
                    self._close_fast_connection()
                    if attempt == 0:
                        continue
                    raise BackendUnavailable(str(exc)) from exc
        raise BackendUnavailable("fast backend request failed")

    def semantic_express(self, params: Mapping[str, Any]) -> dict[str, Any]:
        try:
            # 并发通道：实时 [m: ...] 内联动作标签不得被每秒一次的面板上下文轮询阻塞。
            return self.request("POST", "/semantic_express", params, concurrent=True)
        except BackendUnavailable as exc:
            return {
                "accepted": False,
                "action_id": None,
                "state": "backend_unavailable",
                "normalized_params": dict(params),
                "reason": str(exc),
                "safety_state": "fault",
            }

    def list_clips(self) -> dict[str, Any]:
        try:
            return self.request("POST", "/clips/list", {})
        except BackendUnavailable as exc:
            return {"clips": [], "invalid_clips": [], "reason": str(exc)}

    def catalog(self) -> dict[str, Any]:
        """兼容 Hosted UI 目录接口的名称。"""
        return self.list_clips()

    def request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 3.0,
        concurrent: bool = False,
    ) -> dict[str, Any]:
        port, token = self.port, self.token
        if not port or not token:
            raise BackendUnavailable("backend is not started")
        body = None if payload is None else json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
        request = Request(
            f"{self.scheme}://{self.host}:{port}{self.base_path}{path}",
            data=body,
            method=method,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "X-Neko-Backend-Token": token,
            },
        )
        lock_ctx = None if concurrent else self._request_lock
        if lock_ctx is not None:
            lock_ctx.acquire()
        try:
            try:
                with urlopen(request, timeout=timeout_s) as response:
                    value = json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                try:
                    detail = json.loads(exc.read().decode("utf-8"))
                    message = detail.get("error") if isinstance(detail, dict) else None
                except (OSError, ValueError, UnicodeError):
                    message = None
                status_code: int | None
                try:
                    status_code = int(exc.code)
                except (AttributeError, TypeError, ValueError, OverflowError):
                    status_code = None
                # 400/422 是后端返回的结构化 schema/生命周期错误。认证、路由和
                # 速率限制失败仍走 unavailable 路径，避免调用方把它们误标成坏观测。
                if status_code in {400, 422}:
                    raise BackendRejected(
                        message or str(exc),
                        status_code=status_code,
                    ) from exc
                raise BackendUnavailable(message or str(exc)) from exc
            except (OSError, URLError, TimeoutError) as exc:
                raise BackendUnavailable(str(exc)) from exc
        finally:
            if lock_ctx is not None:
                lock_ctx.release()
        if not isinstance(value, dict):
            raise BackendUnavailable("backend returned a non-object response")
        if "error" in value and len(value) == 1:
            raise BackendUnavailable(str(value["error"]))
        self._last_health_ok = True
        return value


def _control_request(
    client: Any,
    method: str,
    path: str,
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """客户端提供持久控制通道时，优先使用该通道。"""
    fast_request = getattr(client, "fast_request", None)
    if callable(fast_request):
        return fast_request(method, path, payload)
    return client.request(method, path, payload)


class RemoteScheduler:
    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def submit(
        self,
        kind: str,
        params: Mapping[str, Any] | None = None,
        *,
        preconditions: Any = None,
    ) -> dict[str, Any]:
        normalized = {
            str(key): value
            for key, value in dict(params or {}).items()
            if key != "_clip"
        }
        try:
            payload: dict[str, Any] = {"kind": kind, "params": normalized}
            if preconditions is not None:
                # 保留原 JSON 类型，让后端严格 schema 统一生成结构化拒绝；
                # 在客户端 list(...) 会让标量异常逃出动作结果协议。
                payload["preconditions"] = preconditions
            return _control_request(self.client, "POST", "/action", payload)
        except BackendUnavailable as exc:
            return {
                "accepted": False,
                "action_id": None,
                "state": "backend_unavailable",
                "normalized_params": normalized,
                "reason": str(exc),
                "safety_state": "fault",
            }

    def snapshot(self) -> dict[str, Any]:
        try:
            response = self.client.request("GET", "/snapshot")
            body = dict(response.get("body", {}))
            if "control_latency" in response:
                body["control_latency"] = response["control_latency"]
            return body
        except BackendUnavailable:
            return {
                "state": "backend_unavailable",
                "safety_state": "fault",
                "output_enabled": False,
                "current_action": None,
                "queue_length": 0,
                "awareness": {
                    "motion": None,
                    "previous_action": None,
                    "transition": None,
                    "pose": {},
                    "summary": "独立后端不可用，身体状态未知。",
                },
                "control_latency": {
                    "count": 0,
                    "last_operation": None,
                    "last_latency_ms": None,
                    "max_latency_ms": 0.0,
                    "by_operation": {},
                },
            }

    def shutdown(self) -> None:
        self.client.stop()


class RemoteOsc:
    def __init__(self, client: BackendClient) -> None:
        self.client = client
        self.config = client.osc_config

    @property
    def thread_alive(self) -> bool:
        return self.client.process is not None and self.client.process.poll() is None

    def snapshot(self, include_parameters: bool = True) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/snapshot").get("vrchat_osc", {})
        except BackendUnavailable as exc:
            return {"enabled": self.config.enabled, "connection": "unknown", "last_error": str(exc)}

    def awareness(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/awareness").get("vrchat_osc", {})
        except BackendUnavailable as exc:
            return {
                "enabled": self.config.enabled,
                "connection": "unknown",
                "summary": str(exc),
                "parameters": {},
                "motion": {"available": False, "reason": "backend_unavailable"},
                "pose_feedback_available": False,
                "pickup_confirmation_available": False,
            }

    def send_parameter(self, name: str, value: Any) -> tuple[bool, str | None]:
        try:
            result = _control_request(self.client, "POST", "/osc/parameter", {"name": name, "value": value})
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)

    def pulse_input(self, action: str, side: str, hold_ms: int) -> tuple[bool, str | None]:
        try:
            result = _control_request(
                self.client,
                "POST",
                "/osc/input",
                {"action": action, "side": side, "hold_ms": hold_ms},
            )
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)

    def set_locomotion(self, vertical: float, horizontal: float, duration_ms: int) -> tuple[bool, str | None]:
        try:
            result = _control_request(
                self.client,
                "POST",
                "/osc/locomotion",
                {
                    "vertical": vertical,
                    "horizontal": horizontal,
                    "duration_ms": duration_ms,
                },
            )
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)

    def set_turn(self, horizontal: float, duration_ms: int) -> tuple[bool, str | None]:
        try:
            result = _control_request(
                self.client,
                "POST",
                "/osc/turn",
                {"horizontal": horizontal, "duration_ms": duration_ms},
            )
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)

    def stop_movement(self) -> tuple[bool, str | None]:
        try:
            result = _control_request(self.client, "POST", "/osc/stop_movement", {})
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)

    def batch(self, commands: list[Mapping[str, Any]]) -> dict[str, Any]:
        try:
            return _control_request(self.client, "POST", "/osc/batch", {"commands": commands})
        except BackendUnavailable as exc:
            return {"accepted": False, "results": [], "reason": str(exc)}

    def send_chatbox(self, text: str, immediate: bool = True) -> tuple[bool, str | None]:
        try:
            result = _control_request(
                self.client,
                "POST",
                "/osc/chatbox",
                {"text": text, "immediate": immediate},
            )
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)

    def cancel_scheduled_inputs(self, *, release: bool = True) -> None:
        try:
            _control_request(self.client, "POST", "/osc/cancel", {})
        except BackendUnavailable:
            return


class RemoteControllerInput:
    """AnyaDance 虚拟 Index 控制器输入的快速 IPC 代理。"""

    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def snapshot(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/snapshot").get("body", {}).get("controller_input", {})
        except BackendUnavailable as exc:
            return {"mode": "unknown", "axes": {}, "buttons": {}, "error": str(exc)}

    def set_axes(self, side: str, x: float, y: float, duration_ms: int) -> tuple[bool, str | None]:
        try:
            result = _control_request(
                self.client,
                "POST",
                "/input/axes",
                {"side": side, "x": x, "y": y, "duration_ms": duration_ms},
            )
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)

    def set_button(
        self,
        side: str,
        button: str,
        pressed: bool = True,
        hold_ms: int = 100,
        value: float = 1.0,
    ) -> tuple[bool, str | None]:
        try:
            result = _control_request(
                self.client,
                "POST",
                "/input/button",
                {
                    "side": side,
                    "button": button,
                    "pressed": pressed,
                    "hold_ms": hold_ms,
                    "value": value,
                },
            )
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)

    def release(self, side: str = "all") -> tuple[bool, str | None]:
        try:
            result = _control_request(self.client, "POST", "/input/release", {"side": side})
            return bool(result.get("accepted")), result.get("reason")
        except BackendUnavailable as exc:
            return False, str(exc)


class RemoteAutonomy:
    """授权与目标代理；启用授权必须显式执行。"""

    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def snapshot(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/autonomy")
        except BackendUnavailable as exc:
            return {"state": "disarmed", "armed": False, "reason": str(exc)}

    def arm(self, ttl_s: float | None = None) -> dict[str, Any]:
        try:
            payload = {} if ttl_s is None else {"ttl_s": ttl_s}
            return _control_request(self.client, "POST", "/autonomy/arm", payload)
        except BackendUnavailable as exc:
            return {"accepted": False, "reason": str(exc), **self.snapshot()}

    def disarm(self, reason: str = "manual_disarm") -> dict[str, Any]:
        try:
            return _control_request(self.client, "POST", "/autonomy/disarm", {"reason": reason})
        except BackendUnavailable as exc:
            return {"accepted": False, "reason": str(exc), **self.snapshot()}

    def goal(
        self,
        text: str,
        kind: str = "explore",
        target_id: str | None = None,
        selector: Mapping[str, Any] | None = None,
        constraints: Mapping[str, Any] | None = None,
        based_on_revision: int | None = None,
        target_ref: str | None = None,
        frame_revision: int | None = None,
    ) -> dict[str, Any]:
        try:
            payload = {"text": text, "kind": kind}
            if target_id:
                payload["target_id"] = target_id
            if selector is not None:
                payload["selector"] = dict(selector)
            if constraints is not None:
                payload["constraints"] = dict(constraints)
            if based_on_revision is not None:
                payload["based_on_revision"] = int(based_on_revision)
            if target_ref:
                payload["target_ref"] = str(target_ref)
            if frame_revision is not None:
                payload["frame_revision"] = int(frame_revision)
            return _control_request(self.client, "POST", "/autonomy/goal", payload)
        except BackendUnavailable as exc:
            return {"accepted": False, "reason": str(exc), **self.snapshot()}

    def wander_step(
        self,
        direction: str,
        route_request_id: str | None,
    ) -> dict[str, Any]:
        """提交主 LLM 已看图选择的单段方向；人物目标不在此协议中。"""
        try:
            return _control_request(
                self.client,
                "POST",
                "/autonomy/wander-step",
                {
                    "direction": str(direction),
                    "route_request_id": str(route_request_id or ""),
                },
            )
        except BackendUnavailable as exc:
            return {"accepted": False, "reason": str(exc), **self.snapshot()}

    def intent(
        self,
        action: str,
        *,
        text: str | None = None,
        target_id: str | None = None,
        target_type: str = "npc",
        target_label: str | None = None,
        min_confidence: float = 0.25,
        constraints: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """供普通插件 Agent 使用的单步安全入口；不会绕过手动 arm。"""
        try:
            payload: dict[str, Any] = {
                "action": str(action),
                "target_type": str(target_type),
                "min_confidence": float(min_confidence),
            }
            if text:
                payload["text"] = str(text)
            if target_id:
                payload["target_id"] = str(target_id)
            if target_label:
                payload["target_label"] = str(target_label)
            if constraints is not None:
                payload["constraints"] = dict(constraints)
            return _control_request(self.client, "POST", "/autonomy/intent", payload)
        except BackendUnavailable as exc:
            return {"accepted": False, "reason": str(exc), **self.snapshot()}

    def stop(self, reason: str = "autonomy_stop") -> dict[str, Any]:
        try:
            return _control_request(self.client, "POST", "/autonomy/stop", {"reason": reason})
        except BackendUnavailable as exc:
            return {"accepted": False, "reason": str(exc), **self.snapshot()}


class RemoteDriverLog:
    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def snapshot(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/snapshot").get("driver_log", {})
        except BackendUnavailable as exc:
            return {"enabled": False, "connection": "unknown", "last_error": str(exc)}


class RemoteVmcIdle:
    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def snapshot(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/snapshot").get("idle_relay", {})
        except BackendUnavailable as exc:
            return {"enabled": False, "connection": "unknown", "last_error": str(exc)}

    def recalibrate(
        self,
        reason: str = "panel_recalibrate",
        *,
        accept_current_pose: bool = False,
    ) -> dict[str, Any]:
        """重新锁定静止基准；默认等宿主的权威 T Pose。"""
        try:
            return _control_request(
                self.client,
                "POST",
                "/vmc/recalibrate",
                {
                    "reason": str(reason or "panel_recalibrate"),
                    "accept_current_pose": bool(accept_current_pose),
                },
            )
        except BackendUnavailable as exc:
            return {
                "accepted": False,
                "mode": "none",
                "reason": str(exc),
                "calibration": {},
            }


class RemoteHostVmc:
    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def snapshot(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/snapshot").get("host_vmc", {})
        except BackendUnavailable as exc:
            return {"managed": False, "active": False, "last_error": str(exc)}


class RemoteVision:
    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def snapshot(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/snapshot").get("world", {})
        except BackendUnavailable as exc:
            return {"available": False, "uncertainties": ["backend_unavailable"], "error": str(exc)}

    def perception(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/perception")
        except BackendUnavailable as exc:
            return {"world": self.snapshot(), "worker": {"enabled": False, "error": str(exc)}}

    def start(self) -> dict[str, Any]:
        """使用新的 FrameSource 启动或重启采集 worker。"""
        try:
            return _control_request(self.client, "POST", "/vision/start", {})
        except BackendUnavailable as exc:
            return {
                "accepted": False,
                "started": False,
                "running": False,
                "reason": str(exc),
                "worker": {"enabled": False, "running": False, "reason": "backend_unavailable"},
            }

    def stop(self, reason: str = "manual_stop") -> dict[str, Any]:
        """停止采集并释放底层操作系统采集句柄。"""
        try:
            return _control_request(
                self.client,
                "POST",
                "/vision/stop",
                {"reason": str(reason or "manual_stop")},
            )
        except BackendUnavailable as exc:
            return {
                "accepted": False,
                "stopped": False,
                "running": False,
                "reason": str(exc),
                "worker": {"enabled": False, "running": False, "reason": "backend_unavailable"},
            }

    def delta(self, after_revision: int = 0, *, wait_ms: int = 250, limit: int = 16) -> dict[str, Any]:
        try:
            return self.client.request(
                "GET",
                f"/world/delta?after_revision={int(after_revision)}&wait_ms={int(wait_ms)}&limit={int(limit)}",
                timeout_s=max(1.0, min(5.0, wait_ms / 1000.0 + 1.0)),
            )
        except BackendUnavailable as exc:
            return {
                "revision": int(after_revision),
                "after_revision": int(after_revision),
                "changed": False,
                "coalesced": False,
                "world": {"available": False, "uncertainties": ["backend_unavailable"]},
                "navigation": {"status": "unknown", "safe_navigation": False},
                "social": {"status": "unknown", "players_persisted": False, "chat_persisted": False},
                "uncertainty": ["backend_unavailable"],
                "journal": {
                    "storage": "memory_bounded",
                    "persistent": False,
                    "after_revision": int(after_revision),
                    "through_revision": int(after_revision),
                    "truncated": False,
                    "has_more": False,
                    "entries": [],
                },
                "changes": {"entities": [], "events": [], "removed_entity_ids": [], "removed_entity_count": 0},
                "error": str(exc),
            }

    def frame(self, *, max_age_ms: int = 3000, overlay: bool = False) -> dict[str, Any]:
        """取最近一帧的 base64 JPEG，只用于让 agent 看画面。

        后端不可用、采集已停止或缓存过期时返回 ``available=false`` 并说明原因，
        不返回旧画面——过期的画面比没有画面更危险，agent 会拿它当现在。

        ``overlay=True`` 叠加检测框，用于对照检测器与画面本身；叠框不改变这条
        路径的性质，画面结论仍然只是低置信视觉猜测。
        """
        try:
            query = f"/vision/frame?max_age_ms={int(max_age_ms)}"
            if overlay:
                query += "&overlay=1"
            return self.client.request("GET", query)
        except BackendUnavailable as exc:
            return {
                "available": False,
                "capture_active": False,
                "reason": "backend_unavailable",
                "error": str(exc),
            }

    def semantic_request(self, after_request_id: str | None = None) -> dict[str, Any]:
        """读取主 LLM 尚未消费的被动语义任务，不触发模型推理。"""
        try:
            query = "/semantic/request"
            if after_request_id:
                query += f"?after_request_id={quote(str(after_request_id)[:128], safe='')}"
            return self.client.request("GET", query)
        except BackendUnavailable as exc:
            return {
                "available": False,
                "reason": "backend_unavailable",
                "error": str(exc),
            }

    def semantic_commit(
        self,
        request_id: str,
        frame_revision: int,
        entities: list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """把当前宿主多模态 LLM 的分类提交给精确 revision。"""
        try:
            return self.client.request(
                "POST",
                "/semantic/commit",
                {
                    "request_id": str(request_id),
                    "frame_revision": int(frame_revision),
                    "entities": [dict(item) for item in entities],
                },
            )
        except BackendUnavailable as exc:
            return {"accepted": False, "reason": str(exc)}

    def ingest(
        self,
        observation: Mapping[str, Any],
        *,
        ack_only: bool = False,
    ) -> dict[str, Any]:
        """向后端发布一批观测；生命周期删除与事件可在同一批次提交。

        这是传输接缝，不在插件侧运行 detector，也不对观测做宽松重写；
        后端会统一执行实体 ID、来源和时间戳校验。
        """
        if not isinstance(observation, Mapping):
            return {
                "accepted": False,
                "reason_code": "invalid_world_observation",
                "reason": "observation must be an object",
            }
        payload = dict(observation)
        if ack_only:
            payload["ack_only"] = True
        try:
            return self.client.request("POST", "/world/ingest", payload)
        except BackendRejected as exc:
            if exc.status_code not in {400, 422}:
                return {
                    "accepted": False,
                    "reason_code": "backend_unavailable",
                    "reason": str(exc),
                    "status_code": exc.status_code,
                }
            return {
                "accepted": False,
                "reason_code": "invalid_world_observation",
                "reason": str(exc),
                "status_code": exc.status_code,
            }
        except BackendUnavailable as exc:
            return {
                "accepted": False,
                "reason_code": "backend_unavailable",
                "reason": str(exc),
            }
        except (TypeError, ValueError, OverflowError) as exc:
            return {
                "accepted": False,
                "reason_code": "invalid_world_observation",
                "reason": f"invalid observation: {exc}"[:500],
            }


class RemoteNavmesh:
    """NavMesh / 语义建图 / 3D SoM / 社交跟随的纯薄 HTTP 转发代理（所有核心逻辑均在后端）。"""

    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def status(self, *, include_grid: bool = False, annotate: bool = False) -> dict[str, Any]:
        qs: dict[str, str] = {}
        if include_grid:
            qs["grid"] = "1"
        if annotate:
            qs["annotate"] = "1"
        path = "/worldmodel/navmesh/status" + (f"?{urlencode(qs)}" if qs else "")
        try:
            return self.client.request("GET", path, timeout_s=5.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "running": False, "reason": "backend_unavailable", "error": str(exc)}

    def brief(
        self,
        *,
        since_static_rev: str | None = None,
        since_entity_seq: int = 0,
        since_event_seq: int = 0,
        with_image: str = "none",
        query: str | None = None,
        refresh: bool = False,
        include_history: bool = True,
        max_width: int = 640,
    ) -> dict[str, Any]:
        qs: dict[str, str] = {
            "since_entity_seq": str(max(0, int(since_entity_seq))),
            "since_event_seq": str(max(0, int(since_event_seq))),
            "with_image": str(with_image or "none"),
            "history": "1" if include_history else "0",
            "max_width": str(max(240, min(1280, int(max_width)))),
        }
        if since_static_rev:
            qs["since_static_rev"] = str(since_static_rev)
        if query:
            qs["q"] = str(query)
        if refresh:
            qs["refresh"] = "1"
        try:
            return self.client.request(
                "GET",
                f"/worldmodel/navmesh/brief?{urlencode(qs)}",
                timeout_s=10.0,
                concurrent=True,
            )
        except BackendUnavailable as exc:
            return {"ok": False, "available": False, "reason": "backend_unavailable", "error": str(exc)}

    def act(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        body = dict(payload)
        try:
            wait_s = max(0.0, min(90.0, float(body.get("wait_s") or 0.0)))
        except (TypeError, ValueError):
            wait_s = 0.0
        # wait_s > 0 会在后端事件长轮询等待，必须走 concurrent=True 避免阻塞插件侧急停/状态查询
        try:
            return self.client.request(
                "POST",
                "/worldmodel/navmesh/act",
                body,
                timeout_s=max(10.0, wait_s + 10.0),
                concurrent=True,
            )
        except BackendUnavailable as exc:
            return {"ok": False, "reason": "backend_unavailable", "error": str(exc)}

    def follow(
        self,
        *,
        target: str | None = None,
        stop_dist_m: float = 1.6,
        resume_dist_m: float | None = None,
        max_lost_s: float = 12.0,
        approach_once: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "target": target,
            "stop_dist_m": float(stop_dist_m),
            "max_lost_s": float(max_lost_s),
            "approach_once": bool(approach_once),
        }
        if resume_dist_m is not None:
            body["resume_dist_m"] = float(resume_dist_m)
        try:
            return self.client.request("POST", "/worldmodel/navmesh/follow", body, timeout_s=5.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "reason": "backend_unavailable", "error": str(exc)}

    def events(self, *, since: int = 0, wait_s: float = 0.0, kinds: str | None = None) -> dict[str, Any]:
        w_s = max(0.0, min(30.0, float(wait_s)))
        qs: dict[str, str] = {"since": str(max(0, int(since))), "wait_s": f"{w_s:.2f}"}
        if kinds:
            qs["kinds"] = str(kinds)
        try:
            return self.client.request(
                "GET",
                f"/worldmodel/navmesh/events?{urlencode(qs)}",
                timeout_s=max(5.0, w_s + 5.0),
                concurrent=True,
            )
        except BackendUnavailable as exc:
            return {"ok": False, "events": [], "reason": "backend_unavailable", "error": str(exc)}

    def cancel(self) -> dict[str, Any]:
        try:
            return self.client.request("POST", "/worldmodel/navmesh/cancel", {}, timeout_s=3.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "reason": "backend_unavailable", "error": str(exc)}


class RemoteArdy:
    """ARDY 生成式动作桥接的薄外壳回环代理。"""

    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def status(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/ardy/status", timeout_s=3.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"enabled": False, "state": "backend_unavailable", "error": str(exc)}

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        try:
            return self.client.request("POST", "/ardy/mode", {"enabled": bool(enabled)}, timeout_s=3.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "reason": "backend_unavailable", "error": str(exc)}

    def set_prompt(self, prompt: str | None, *, duration_s: float = 4.0, immediate: bool = True) -> dict[str, Any]:
        try:
            return self.client.request(
                "POST",
                "/ardy/prompt",
                {"prompt": prompt, "duration_s": float(duration_s), "immediate": bool(immediate)},
                timeout_s=3.0,
                concurrent=True,
            )
        except BackendUnavailable as exc:
            return {"ok": False, "accepted": False, "reason": "backend_unavailable", "error": str(exc)}

    def reset(self) -> dict[str, Any]:
        try:
            return self.client.request("POST", "/ardy/reset", {}, timeout_s=3.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "reason": "backend_unavailable", "error": str(exc)}


class RemoteExecutive:
    """中层具身行动大脑与共享黑板的薄外壳代理。"""

    def __init__(self, client: BackendClient) -> None:
        self.client = client

    def status(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/executive/status", timeout_s=3.0, concurrent=True)
        except BackendUnavailable as exc:
            return {
                "enabled": False,
                "configured": False,
                "running": False,
                "reason": "backend_unavailable",
                "error": str(exc),
            }

    def blackboard(self) -> dict[str, Any]:
        try:
            return self.client.request("GET", "/blackboard", timeout_s=2.5, concurrent=True)
        except BackendUnavailable as exc:
            return {"goal_epoch": 0, "body_brief": "", "error": str(exc)}

    def submit_goal(
        self,
        intent: str,
        *,
        priority: str = "normal",
        source: str = "neko",
        context_hint: str = "",
        max_steps: int | None = None,
        recall_query: str = "",
        recall_target: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "intent": str(intent or ""),
            "priority": str(priority or "normal"),
            "source": str(source or "neko"),
            "context_hint": str(context_hint or ""),
        }
        if max_steps is not None:
            body["max_steps"] = int(max_steps)
        if str(recall_query or "").strip():
            body["recall_query"] = str(recall_query).strip()[:96]
        if isinstance(recall_target, Mapping) and recall_target:
            body["recall_target"] = dict(recall_target)
        try:
            return self.client.request("POST", "/executive/goal", body, timeout_s=2.5, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "accepted": False, "reason": "backend_unavailable", "error": str(exc)}

    def episodes(self, *, query: str = "", limit: int = 12) -> dict[str, Any]:
        params = f"?limit={max(1, min(64, int(limit)))}"
        if str(query or "").strip():
            from urllib.parse import quote
            params += f"&q={quote(str(query).strip()[:96])}"
        try:
            return self.client.request("GET", f"/executive/episodes{params}", timeout_s=2.5, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "episodes": [], "reason": "backend_unavailable", "error": str(exc)}

    def record_episode(
        self,
        summary_zh: str,
        *,
        kind: str = "user_note",
        place_label: str = "",
        actors: tuple[str, ...] | list[str] = (),
        salience: float = 0.72,
    ) -> dict[str, Any]:
        body = {
            "summary_zh": str(summary_zh or "")[:140],
            "kind": str(kind or "user_note"),
            "place_label": str(place_label or "")[:48],
            "actors": [str(a)[:48] for a in actors[:6]],
            "salience": float(salience),
        }
        try:
            return self.client.request("POST", "/executive/episodes", body, timeout_s=2.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "reason": "backend_unavailable", "error": str(exc)}

    def stop(self, reason: str = "user_stop") -> dict[str, Any]:
        try:
            return self.client.request(
                "POST",
                "/executive/stop",
                {"reason": str(reason or "user_stop")},
                timeout_s=2.5,
                concurrent=True,
            )
        except BackendUnavailable as exc:
            return {"ok": False, "stopped": False, "reason": "backend_unavailable", "error": str(exc)}

    def update_config(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        try:
            return self.client.request("POST", "/executive/config", dict(updates), timeout_s=3.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "reason": "backend_unavailable", "error": str(exc)}

    def set_speech_state(
        self,
        *,
        user_speaking: bool | None = None,
        avatar_speaking: bool | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if user_speaking is not None:
            body["user_speaking"] = bool(user_speaking)
        if avatar_speaking is not None:
            body["avatar_speaking"] = bool(avatar_speaking)
        try:
            return self.client.request("POST", "/executive/speech_state", body, timeout_s=2.0, concurrent=True)
        except BackendUnavailable as exc:
            return {"ok": False, "reason": "backend_unavailable", "error": str(exc)}


class BackendEventStream:
    """纯 stdlib SSE 后台订阅器，替代薄插件高频状态轮询。"""

    def __init__(
        self,
        client: BackendClient,
        on_event: Any,
        *,
        logger: Any = None,
    ) -> None:
        self.client = client
        self._on_event = on_event
        self.logger = logger
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._conn: http.client.HTTPConnection | None = None
        self._connected: bool = False
        self._cursor: int = 0
        self._received_count: int = 0
        self._reconnect_count: int = 0
        self._last_error: str | None = None
        self._last_event_unix: float | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="vrc-backend-sse",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            conn = self._conn
            self._conn = None
            self._connected = False
        if conn is not None:
            try:
                sock = getattr(conn, "sock", None)
                if sock is not None:
                    sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": "sse",
                "running": bool(self._thread is not None and self._thread.is_alive()),
                "connected": self._connected,
                "cursor": self._cursor,
                "received_count": self._received_count,
                "reconnect_count": self._reconnect_count,
                "last_event_unix": self._last_event_unix,
                "last_error": self._last_error,
            }

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            if not self.client.port:
                self._stop.wait(timeout=0.5)
                continue
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection(self.client.host, self.client.port, timeout=25.0)
                with self._lock:
                    self._conn = conn
                    cursor = self._cursor
                path = f"{self.client.base_path}/events/stream?cursor={cursor}"
                headers = {
                    "X-Neko-Backend-Token": self.client.token,
                    "Accept": "text/event-stream",
                    "Cache-Control": "no-cache",
                }
                if cursor > 0:
                    headers["Last-Event-ID"] = str(cursor)
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"sse_http_{resp.status}")
                with self._lock:
                    self._connected = True
                    self._last_error = None
                backoff = 0.5
                self._consume_stream(resp)
            except Exception as exc:  # noqa: BLE001
                if not self._stop.is_set():
                    with self._lock:
                        self._connected = False
                        self._reconnect_count += 1
                        self._last_error = f"{type(exc).__name__}: {exc}"[:160]
            finally:
                with self._lock:
                    if self._conn is conn:
                        self._conn = None
                    self._connected = False
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:  # noqa: BLE001
                        pass
            if not self._stop.is_set():
                self._stop.wait(timeout=backoff)
                backoff = min(4.0, backoff * 2.0)

    def _consume_stream(self, resp: http.client.HTTPResponse) -> None:
        ev_name = "message"
        ev_id: int | None = None
        data_lines: list[str] = []
        while not self._stop.is_set():
            raw = resp.readline()
            if not raw:
                return
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                if data_lines:
                    raw_data = "\n".join(data_lines)
                    data_lines.clear()
                    try:
                        parsed = json.loads(raw_data)
                    except json.JSONDecodeError:
                        parsed = None
                    if isinstance(parsed, dict):
                        with self._lock:
                            if ev_id is not None and ev_id > self._cursor:
                                self._cursor = ev_id
                            elif isinstance(parsed.get("cursor"), int) and parsed["cursor"] > self._cursor:
                                self._cursor = parsed["cursor"]
                            self._received_count += 1
                            self._last_event_unix = time.time()
                        try:
                            self._on_event(ev_name, parsed)
                        except Exception as exc:  # noqa: BLE001
                            if self.logger is not None:
                                self.logger.warning("SSE callback failed: %s", exc)
                ev_name = "message"
                ev_id = None
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                ev_name = line[6:].strip() or "message"
            elif line.startswith("id:"):
                try:
                    ev_id = int(line[3:].strip())
                except ValueError:
                    ev_id = None
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))


__all__ = [
    "BackendClient",
    "BackendEventStream",
    "BackendRejected",
    "BackendUnavailable",
    "RemoteArdy",
    "RemoteExecutive",
    "RemoteNavmesh",
]
