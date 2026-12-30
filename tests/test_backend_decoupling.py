from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from unittest.mock import patch

from tests import _bootstrap
from sdk.python import vrc_body_sdk as sdk
from neko_anyadance_body.body_client import BackendClient
from neko_anyadance_body.backend.process import standalone_config_path
from neko_anyadance_body.plugin_config import BackendConnectionConfig, PluginConfig
from neko_anyadance_body.backend.config import BodyConfig, VisionConfig, VmcIdleConfig

ROOT = Path(__file__).resolve().parents[1]


def _load_sync_shell():
    spec = importlib.util.spec_from_file_location("sync_shell", ROOT / "packaging" / "sync_shell.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BodyConfigTests(unittest.TestCase):
    def test_body_ignores_bridge_sections_but_still_validates_motion(self) -> None:
        bridge = {"backend": {"url": "invalid"}, "chatbox_relay": {"max_chars": -1}}
        parsed = BodyConfig.from_mapping(bridge)
        self.assertEqual(parsed, BodyConfig.from_mapping({}))
        self.assertFalse(hasattr(parsed, "backend"))
        self.assertFalse(hasattr(parsed, "chatbox_relay"))
        self.assertFalse(parsed.vmc_idle.manage_host_output)
        self.assertEqual(VmcIdleConfig().manage_host_output, parsed.vmc_idle.manage_host_output)
        self.assertEqual(VisionConfig().semantic_backend, parsed.vision.semantic_backend)
        self.assertEqual(parsed.vision.semantic_backend, "none")
        self.assertFalse(hasattr(PluginConfig.from_mapping({}), "vision"))
        with self.assertRaisesRegex(ValueError, "backend.url"):
            PluginConfig.from_mapping(bridge)
        with self.assertRaisesRegex(ValueError, "chatbox_relay"):
            PluginConfig.from_mapping({"chatbox_relay": bridge["chatbox_relay"]})
        with self.assertRaisesRegex(ValueError, "motion.default_duration_ms"):
            BodyConfig.from_mapping({**bridge, "motion": {"default_duration_ms": -1}})

    def test_bridge_validates_its_options_without_parsing_runtime_settings(self) -> None:
        # 服务器才负责解析硬件和导航参数。错误的旧值不能让桥接端退回默认地址。
        raw = {
            "backend": {"url": "http://127.0.0.1:41000"},
            "navmesh": {"unknown": True},
            "vision": {"local_backend": "invalid", "frame_max_per_minute": 0},
            "motion": {"default_duration_ms": 333},
            "safety": {"max_action_duration_ms": 900},
            "input": {"primary": "osc"},
            "vrchat_osc": {"input_pulse_ms": 250},
        }
        parsed = PluginConfig.from_mapping(raw)
        self.assertEqual(parsed.backend.url, "http://127.0.0.1:41000")
        self.assertEqual(parsed.frame_max_per_minute, 0)
        self.assertEqual(parsed.default_duration_ms, 333)
        self.assertEqual(parsed.max_action_duration_ms, 900)
        self.assertEqual(parsed.input_primary, "osc")
        self.assertEqual(parsed.input_pulse_ms, 250)
        self.assertFalse(issubclass(PluginConfig, BodyConfig))
        for section, key, value in (
            ("input", "primary", "unknown"),
            ("vision", "frame_max_per_minute", 61),
            ("motion", "default_duration_ms", 901),
            ("vrchat_osc", "input_pulse_ms", 1),
            ("safety", "max_action_duration_ms", 30001),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                PluginConfig.from_mapping({**raw, section: {key: value}})

    def test_independent_defaults_and_legacy_opt_in(self) -> None:
        data = tomllib.loads((ROOT / "body.toml").read_text(encoding="utf-8"))
        self.assertFalse({"plugin", "plugin_runtime", "backend", "chatbox_relay"} & data.keys())
        cfg = BodyConfig.from_mapping(data)
        self.assertTrue(cfg.vmc_idle.enabled)
        self.assertFalse(cfg.vmc_idle.manage_host_output)
        self.assertEqual(cfg.vision.semantic_backend, "none")
        self.assertTrue(cfg.autonomy.manual_arm)
        self.assertEqual(cfg.rate_hz, 120)
        manifest = tomllib.loads((_bootstrap.PLUGIN_ROOT / "plugin.toml").read_text(encoding="utf-8"))
        self.assertTrue(BodyConfig.from_mapping({"vmc_idle": {"manage_host_output": True}}).vmc_idle.manage_host_output)
        self.assertEqual(PluginConfig.from_mapping(manifest).backend.mode, "external")
        self.assertFalse((ROOT / "plugin.toml").exists())
        self.assertFalse((ROOT / "__init__.py").exists())

    def test_only_missing_body_file_can_fall_back_to_old_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "body.toml"):
                standalone_config_path(root)
            legacy = root / "plugin.toml"
            legacy.write_text("[plugin]", encoding="utf-8")
            self.assertEqual(standalone_config_path(root), legacy)
            body = root / "body.toml"
            body.write_text("[invalid", encoding="utf-8")
            self.assertEqual(standalone_config_path(root), body)


class _MockExternalBackend:
    """Minimal loopback HTTP server mimicking standalone backend/process.py."""

    def __init__(self, *, token: str = "dev") -> None:
        self.token = token
        self.requests: list[tuple[str, str, dict | None]] = []
        self.shutdown_called = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def _auth_ok(self) -> bool:
                return self.headers.get("X-Neko-Backend-Token") == outer.token

            def _send(self, status: int, body: dict) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if not self._auth_ok():
                    self._send(401, {"error": "unauthorized"})
                    return
                outer.requests.append(("GET", self.path, None))
                if self.path == "/health":
                    self._send(200, {"ok": True})
                    return
                self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:
                if not self._auth_ok():
                    self._send(401, {"error": "unauthorized"})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                data = json.loads(raw.decode("utf-8")) if raw else {}
                outer.requests.append(("POST", self.path, data))
                if self.path == "/shutdown":
                    outer.shutdown_called = True
                    self._send(200, {"ok": True})
                    return
                if self.path == "/semantic_express":
                    self._send(200, {
                        "accepted": True,
                        "source": "ardy",
                        "motion_prompt": data.get("motion_prompt"),
                    })
                    return
                self._send(200, {"ok": True})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class PythonSdkTests(unittest.TestCase):
    def test_ipv6_navmesh_osc_and_disconnect(self):
        client = sdk.BackendClient("http://[::1]:48912/body", token="test")
        self.assertEqual(client.base_url, "http://[::1]:48912/body")
        with patch.object(sdk, "urlopen") as get:
            get.return_value.__enter__.return_value.read.return_value = b'{"running":true}'
            self.assertTrue(client.navmesh.status(include_grid=True, annotate=True)["running"])
            self.assertEqual(get.call_args.args[0].full_url, client.base_url + "/worldmodel/navmesh?grid=1&annotate=1")
            get.return_value.__enter__.return_value.read.return_value = b'{"vrchat_osc":{"thread_alive":true}}'
            self.assertTrue(client.osc.thread_alive)
            self.assertTrue(client.connection_info()["reachable"])
            get.side_effect = ConnectionRefusedError()
            self.assertFalse(client.osc.thread_alive)
            self.assertFalse(client.connection_info()["reachable"])
        client._last_health_ok = True
        with patch("http.client.HTTPConnection", side_effect=ConnectionRefusedError()):
            with self.assertRaises(sdk.BackendUnavailable):
                client.fast_request("GET", "/snapshot")
        self.assertFalse(client.connection_info()["reachable"])

    def test_empty_token_preserves_config_and_accepts_environment(self):
        for mode in ("managed", "external"):
            raw = {"backend": {"mode": mode, "token": "", "url": "http://localhost:41001"}}
            self.assertEqual(PluginConfig.from_mapping(raw).backend.url, "http://localhost:41001")
        with patch.dict("os.environ", {"NEKO_VRC_BODY_BACKEND_TOKEN": "from-env"}):
            self.assertEqual(BackendClient(raw, ROOT).token, "from-env")
        with self.assertRaises(ValueError):
            PluginConfig.from_mapping({"vrchat_osc": {"enabled": "bad"}})

    def test_sdk_imports_without_site_packages_or_project_root(self) -> None:
        # 子进程只拿到待分发的模块，避免测试用的包别名掩盖跨目录依赖。
        with tempfile.TemporaryDirectory() as tmp:
            module = Path(tmp) / "vrc_body_sdk.py"
            module.write_bytes((ROOT / "sdk/python/vrc_body_sdk.py").read_bytes())
            subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-c",
                 "import sys; sys.path.insert(0, sys.argv[1]); "
                 "from vrc_body_sdk import BackendClient, BackendEventStream; "
                 "BackendClient(token='test')", tmp],
                cwd=tmp, check=True, timeout=10,
            )

    def test_sse_resume_cursor_handles_rollback_and_interrupted_replay(self):
        from io import BytesIO

        stream = sdk.BackendEventStream(sdk.BackendClient(token="test"), lambda *_: None)
        stream._cursor = 5000
        for current, resume in ((2, 0), (32, 8)):
            snapshot = {"instance_id": "new", "cursor": current, "resume_cursor": resume}
            stream._consume_stream(BytesIO(f"event: snapshot\nid: {current}\ndata: {json.dumps(snapshot)}\n\n".encode()))
            self.assertEqual(stream.snapshot()["cursor"], resume)

    def test_https_sse_preserves_scheme_and_base_path(self) -> None:
        client = sdk.BackendClient("https://example.invalid/body/", token="test")
        stream = sdk.BackendEventStream(client, lambda *_: None)
        with patch("http.client.HTTPSConnection") as secure, patch("http.client.HTTPConnection") as plain:
            response = secure.return_value.getresponse.return_value
            response.status = 200
            # 连接到模拟的流末尾后停止，禁止第二轮重连。
            response.readline.return_value = b""
            with patch.object(stream._stop, "wait", side_effect=lambda **_: stream.stop()):
                stream._run()
            plain.assert_not_called()
            secure.assert_called_once_with("example.invalid", 443, timeout=25.0)
            self.assertEqual(secure.return_value.request.call_args.args[1], "/body/events/stream?cursor=0")

    def test_sdk_ignores_plugin_environment_and_does_not_stop_shared_backend(self) -> None:
        backend = _MockExternalBackend(token="only-sdk")
        backend.start()
        self.addCleanup(backend.stop)
        with patch.dict("os.environ", {
            "NEKO_VRC_BODY_BACKEND_MODE": "managed",
            "NEKO_VRC_BODY_BACKEND_URL": "http://127.0.0.1:1",
            "NEKO_VRC_BODY_BACKEND_TOKEN": "wrong",
        }):
            client = sdk.BackendClient(backend.url, token=backend.token)
            self.addCleanup(client.stop)
            self.assertEqual(backend.requests, [])
            client.start()
            self.assertTrue(client.connection_info()["reachable"])
            self.assertIsNone(client.managed_pid)
            self.assertTrue(client.fast_request("GET", "/health")["ok"])
            client.stop()
            self.assertFalse(backend.shutdown_called)
            self.assertTrue(client.request("GET", "/health")["ok"])

    def test_executive_source_is_chosen_by_client_or_call(self) -> None:
        backend = _MockExternalBackend()
        backend.start()
        self.addCleanup(backend.stop)
        with patch.dict("os.environ", {}, clear=True):
            plugin = BackendClient({"backend": {"url": backend.url, "token": backend.token}}, ROOT)
        for client, default in (
            (sdk.BackendClient(backend.url, token=backend.token), "python"),
            (sdk.BackendClient(backend.url, token=backend.token, source="demo"), "demo"),
            (plugin, "neko"),
        ):
            self.addCleanup(client.stop)
            for override in (None, "manual"):
                with self.subTest(default=default, override=override):
                    self.assertTrue(client.executive.submit_goal("test", source=override)["ok"])
                    method, path, body = backend.requests[-1]
                    self.assertEqual((method, path), ("POST", "/executive/goal"))
                    self.assertEqual(body["source"], override or default)

    def test_plugin_sdk_copy_matches_source_and_stale_export_is_blocked(self) -> None:
        mod = _load_sync_shell()
        mod.sync_sdk(ROOT, check=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / mod.SDK_MODULE
            source.parent.mkdir(parents=True)
            source.write_text("# SDK 测试模块\n", encoding="utf-8")
            (root / mod.PLUGIN_DIR).mkdir(parents=True)
            mod.sync_sdk(root)
            mod.sync_sdk(root, check=True)
            source.write_text("# 更新后的 SDK\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "--sync-sdk"):
                mod.export_shell(root, root / "out")
            mod.sync_sdk(root)
            mod.sync_sdk(root, check=True)


class BackendDecouplingTests(unittest.TestCase):
    def test_plugin_config_parses_backend_section_and_validates(self) -> None:
        default_cfg = PluginConfig.from_mapping({})
        self.assertEqual(default_cfg.backend, BackendConnectionConfig())
        self.assertEqual(default_cfg.backend.mode, "external")
        self.assertEqual(default_cfg.backend.url, "http://127.0.0.1:48912")

        custom = PluginConfig.from_mapping({
            "backend": {
                "mode": "external",
                "url": "http://127.0.0.1:49000/",
                "token": "tok-123",
                "health_timeout_s": 2.5,
            }
        })
        self.assertEqual(custom.backend.url, "http://127.0.0.1:49000")
        self.assertEqual(custom.backend.token, "tok-123")
        self.assertEqual(custom.backend.health_timeout_s, 2.5)

        with self.assertRaisesRegex(ValueError, "backend.mode"):
            PluginConfig.from_mapping({"backend": {"mode": "bogus"}})
        with self.assertRaisesRegex(ValueError, "backend.url"):
            PluginConfig.from_mapping({"backend": {"url": "ftp://127.0.0.1:48912"}})

    def test_external_mode_never_spawns_or_kills_backend_and_auto_reconnects(self) -> None:
        backend = _MockExternalBackend(token="secret-dev")
        backend.start()
        try:
            with patch("neko_anyadance_body.body_client.subprocess.Popen", side_effect=AssertionError("must not spawn")):
                client = BackendClient(
                    {"backend": {"mode": "external", "url": backend.url, "token": "secret-dev"}},
                    ROOT,
                )
                self.assertTrue(client.external)
                client.start()
                info = client.connection_info()
                self.assertEqual(info["mode"], "external")
                self.assertTrue(info["reachable"])
                self.assertIsNone(info["managed_pid"])

                res = client.semantic_express({
                    "intent": "custom",
                    "motion_prompt": "wave left hand gently",
                    "source": "inline_motion_tag",
                })
                self.assertTrue(res["accepted"])
                self.assertEqual(res["motion_prompt"], "wave left hand gently")

                # Stopping the plugin shell must NEVER call /shutdown on external backend.
                client.stop()
                self.assertFalse(backend.shutdown_called)
                # Port/token remain bound so the shell stays decoupled and re-usable.
                self.assertEqual(client.port, backend.port)
                self.assertEqual(client.token, "secret-dev")
        finally:
            backend.stop()

    def test_external_mode_starts_cleanly_before_backend_is_online_and_recovers(self) -> None:
        # Reserve an offline port first, then bring up a backend on that exact port later.
        probe_backend = _MockExternalBackend(token="dev")
        port = probe_backend.port
        url = probe_backend.url

        with patch("neko_anyadance_body.body_client.subprocess.Popen", side_effect=AssertionError("must not spawn")):
            # Close before start so port is unreachable initially.
            probe_backend._server.server_close()

            client = BackendClient(
                {"backend": {"mode": "external", "url": url, "token": "dev", "health_timeout_s": 0.3}},
                ROOT,
            )
            # Must NOT raise even though backend is currently offline.
            client.start()
            self.assertFalse(client.connection_info()["reachable"])

            # Start a real external backend on a live port via env override test.
            live = _MockExternalBackend(token="env-tok")
            live.start()
            try:
                with patch.dict(
                    "os.environ",
                    {
                        "NEKO_VRC_BODY_BACKEND_MODE": "external",
                        "NEKO_VRC_BODY_BACKEND_URL": live.url,
                        "NEKO_VRC_BODY_BACKEND_TOKEN": "env-tok",
                    },
                    clear=False,
                ):
                    env_client = BackendClient({}, ROOT)
                    self.assertTrue(env_client.external)
                    self.assertEqual(env_client.port, live.port)
                    self.assertEqual(env_client.token, "env-tok")
                    env_client.start()
                    self.assertTrue(env_client.connection_info()["reachable"])
                    env_client.stop()
            finally:
                live.stop()

    def test_independent_plugin_export_overrides_only_connection_fields(self) -> None:
        mod = _load_sync_shell()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            dest = Path(tmp) / "export"
            mod.export_shell(ROOT, source)
            original = (source / "plugin.toml").read_bytes()
            url = "http://127.0.0.1:49000"
            token = 'custom"token\\test'
            mod.export_shell(source, dest, url=url, token=token)
            expected = tomllib.loads(original.decode("utf-8"))
            expected["backend"].update(url=url, token=token)
            self.assertEqual(tomllib.loads((dest / "plugin.toml").read_text("utf-8")), expected)
            self.assertEqual((source / "plugin.toml").read_bytes(), original)
            for overlap in (source, source.parent, source / "nested"):
                with self.subTest(overlap=overlap), self.assertRaisesRegex(ValueError, "重叠"):
                    mod.export_shell(source, overlap)
            self.assertEqual((source / "plugin.toml").read_bytes(), original)

    def test_sync_shell_exports_pure_stdlib_thin_plugin_shell(self) -> None:
        mod = _load_sync_shell()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "neko_anyadance_body"
            summary = mod.export_shell(
                ROOT,
                dest,
                url="http://127.0.0.1:48912",
                token="dev",
            )
            self.assertEqual(summary["backend_mode"], "external")
            self.assertEqual(summary["backend_url"], "http://127.0.0.1:48912")
            self.assertEqual(summary["py_files"], sum(name.endswith(".py") for name in mod.SHELL_FILES))
            manifest = tomllib.loads((dest / "plugin.toml").read_text(encoding="utf-8"))
            source = tomllib.loads((_bootstrap.PLUGIN_ROOT / "plugin.toml").read_text(encoding="utf-8"))
            self.assertEqual(source["plugin"], manifest["plugin"])
            self.assertEqual(source["plugin_runtime"], manifest["plugin_runtime"])
            self.assertEqual(PluginConfig.from_mapping(source), PluginConfig.from_mapping(manifest))
            self.assertEqual(set(manifest["vision"]), {"frame_max_per_minute"})
            for section in ("anyadance", "vmc_idle", "body_profile", "navmesh", "driver_log", "clips"):
                self.assertNotIn(section, manifest)
            for old_name in ("behavior", "config", "motion", "model", "osc", "protocol"):
                self.assertFalse((dest / f"{old_name}.py").exists())
            self.assertFalse((dest / "models").exists())
            self.assertFalse((dest / "vendor").exists())
            self.assertTrue((dest / "body_client.py").is_file())
            self.assertFalse((dest / "backend").exists())
            self.assertTrue((dest / "motion_tag_relay.py").is_file())
            self.assertTrue((dest / "ui" / "panel.tsx").is_file())
            self.assertLess(summary["total_bytes"], 2 * 1024 * 1024)
            # 旧目录残留与导入越界都要在打包前被拦住。
            (dest / "osc.py").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "osc.py"):
                mod.verify_shell_isolation(dest)
            (dest / "osc.py").unlink()
            with (dest / "__init__.py").open("a", encoding="utf-8") as entry:
                entry.write("\nfrom .backend.config import BodyConfig\n")
            with self.assertRaisesRegex(RuntimeError, "backend.config"):
                mod.verify_shell_isolation(dest)


if __name__ == "__main__":
    unittest.main()
