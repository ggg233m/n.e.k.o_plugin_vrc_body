"""N.E.K.O 连接配置和旧全量包的托管适配。通信与事件订阅由通用 SDK 提供。"""

from __future__ import annotations

from collections import deque
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Mapping

# 兼容已有插件代码使用的导入路径。
from .vrc_body_sdk import (
    BackendClient as _SdkClient,
    BackendUnavailable as BackendUnavailable,
    BackendRejected as BackendRejected,
    RemoteOscConfig as RemoteOscConfig,
    RemoteScheduler as RemoteScheduler,
    RemoteOsc as RemoteOsc,
    RemoteControllerInput as RemoteControllerInput,
    RemoteAutonomy as RemoteAutonomy,
    RemoteDriverLog as RemoteDriverLog,
    RemoteVmcIdle as RemoteVmcIdle,
    RemoteHostVmc as RemoteHostVmc,
    RemoteVision as RemoteVision,
    RemoteNavmesh as RemoteNavmesh,
    RemoteArdy as RemoteArdy,
    RemoteExecutive as RemoteExecutive,
    BackendEventStream as BackendEventStream,
)


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class BackendClient(_SdkClient):
    """读取宿主配置，按需管理旧版全量包自带的子进程。"""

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

        if env_mode in {"external", "managed"}:
            resolved_mode = env_mode
        elif env_url:
            resolved_mode = "external"
        elif cfg_mode in {"external", "managed"}:
            resolved_mode = cfg_mode
        elif cfg_url:
            resolved_mode = "external"
        else:
            # 无连接配置的旧全量包沿用托管模式。轻量插件在清单里显式选择 external。
            resolved_mode = "managed"

        osc = self.config_data.get("vrchat_osc")
        osc_mapping = osc if isinstance(osc, Mapping) else {}
        raw_enabled = osc_mapping.get("enabled", True)
        enabled = raw_enabled if isinstance(raw_enabled, bool) else True
        try:
            input_pulse_ms = int(osc_mapping.get("input_pulse_ms", 100) or 100)
        except (TypeError, ValueError, OverflowError):
            input_pulse_ms = 100
        external = resolved_mode == "external"
        url = env_url or cfg_url or "http://127.0.0.1:48912"
        super().__init__(
            url=url if external else "http://127.0.0.1:48912",
            token=(env_token or cfg_token or "dev") if external else "",
            source="neko",
            health_timeout_s=raw_health_timeout,
            osc_config=RemoteOscConfig(
                enabled=enabled,
                input_pulse_ms=min(1000, max(20, input_pulse_ms)),
            ),
            logger=logger,
        )
        self.mode = resolved_mode
        self.external = external
        if not external:
            self.port = 0
        self.process: subprocess.Popen[Any] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None

    @property
    def managed_pid(self) -> int | None:
        proc = self.process
        return proc.pid if proc is not None and proc.poll() is None else None

    def start(self, *, timeout_s: float = 10.0, _retry: int = 0) -> None:
        if self.external:
            return super().start(timeout_s=timeout_s)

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
            raise BackendUnavailable("轻量插件需要已独立启动的 VRChat Embody，请使用 external 模式")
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
            return super().stop()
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
            super().stop()
            self.port = 0
            self.token = ""
