from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import tomllib
import unittest
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.body_client import BackendClient
from neko_anyadance_body.backend.process import standalone_config_path
from neko_anyadance_body.plugin_config import BackendConnectionConfig, PluginConfig
from neko_anyadance_body.backend.config import BodyConfig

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
