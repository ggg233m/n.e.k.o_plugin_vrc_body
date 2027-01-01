"""隔离宿主 SDK，运行真实插件的事件回调与世界轮询。"""
import asyncio
import importlib.util
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tests import _bootstrap


def _plugin():
    def decorator(**kwargs):
        return lambda fn: fn

    sdk = SimpleNamespace(
        NekoPluginBase=object, neko_plugin=lambda cls: cls, Ok=dict, Err=dict,
        lifecycle=decorator, llm_tool=decorator, plugin_entry=decorator,
        ui=SimpleNamespace(context=decorator, action=decorator),
    )
    spec = importlib.util.spec_from_file_location(
        "neko_anyadance_body._test_entry", str(_bootstrap.PLUGIN_ROOT / "__init__.py"),
        submodule_search_locations=None,
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"plugin.sdk.plugin": sdk}):
        spec.loader.exec_module(module)
    cls = module.NekoAnyadanceBodyPlugin
    plugin = cls.__new__(cls)
    plugin.push_message = Mock()
    return plugin


def test_speech_epoch_only_resets_on_backend_restart():
    plugin = _plugin()
    plugin._reset_live_state(None)
    plugin._on_backend_sse_event("snapshot", {"instance_id": "a", "goal_epoch": 55})
    event = {"tier": "speak_worthy", "epoch": 1, "payload": {"text": "已到达"}}
    plugin._on_backend_sse_event("snapshot", {"instance_id": "a", "goal_epoch": 0})
    plugin._on_backend_sse_event("message", event)
    plugin.push_message.assert_not_called()
    plugin._on_backend_sse_event("snapshot", {"instance_id": "b", "goal_epoch": 0})
    plugin._on_backend_sse_event("message", event)
    plugin.push_message.assert_called_once()


def test_world_restarts_at_zero_without_losing_first_outcome():
    plugin = _plugin()
    plugin._world_bridge_stop = threading.Event()
    plugin._world_instance_id = "old"
    plugin._world_bridge_revision = 99
    plugin._world_bridge_navigation_outcome_sequence = 45
    plugin._llm_consumed_revision = plugin._llm_pending_revision = 98
    plugin._semantic_request_id = "old-task"
    calls = []
    kwargs_seen = []

    def delta(rev, **kwargs):
        calls.append(rev)
        kwargs_seen.append(kwargs)
        return {
            "instance_id": "new", "revision": 1, "capture_active": True,
            "navigation": {"behavior": {"outcome_sequence": 1, "last_outcome": {"reason": "depart_complete"}}},
        }

    plugin._fetch_frame_image_part = AsyncMock(return_value=None)
    plugin._fetch_semantic_request_parts = AsyncMock(return_value=(None, [], None, None, False))
    plugin.push_message.side_effect = lambda **kwargs: plugin._world_bridge_stop.set()
    plugin._vision = SimpleNamespace(delta=delta)
    asyncio.run(asyncio.wait_for(plugin._world_context_loop_run(), timeout=2))
    assert calls == [99, 0]
    assert kwargs_seen[0] == {"wait_ms": 250, "limit": 16, "compact": True}
    assert plugin._world_bridge_revision == 1
    assert plugin._world_bridge_navigation_outcome_sequence == 1
    plugin.push_message.assert_called_once()
    assert plugin.push_message.call_args.kwargs["source"] == "neko_anyadance_body.navigation"
    assert plugin._llm_consumed_revision == plugin._llm_pending_revision == 0
    assert plugin._semantic_request_id is None

def test_reload_rebinds_stream_and_relays_to_new_client(tmp_path):
    plugin = _plugin()
    namespace = plugin.on_startup.__globals__
    old_client, old_stream, old_chat, old_motion = (Mock() for _ in range(4))
    plugin._backend_client = old_client
    plugin._sse_stream = old_stream
    plugin._chatbox_relay = old_chat
    plugin._motion_tag_relay = old_motion
    plugin._world_bridge_thread = None
    plugin.logger = Mock()
    plugin.config_dir = tmp_path
    plugin.data_path = lambda: tmp_path
    plugin._raw_config = {}
    plugin._load_config = AsyncMock(return_value=namespace["PluginConfig"]())
    plugin._start_world_context_bridge = Mock()
    plugin._register_agent_entries = Mock()
    plugin._inject_ai_instructions = Mock()
    plugin._start_llm_tool_reassert_loop = Mock()
    client, stream, chat, motion = (Mock() for _ in range(4))
    client.return_value.connection_info.return_value = {"mode": "external", "reachable": True}
    with patch.dict(namespace, {
        "BackendClient": client, "BackendEventStream": stream,
        "ChatboxRelay": chat, "MotionTagRelay": motion,
    }):
        asyncio.run(plugin.on_startup())
    for old in (old_stream, old_chat, old_motion, old_client):
        old.stop.assert_called_once()
    assert stream.call_args.args[0] is client.return_value
    for bound in (stream, chat, motion):
        bound.return_value.start.assert_called_once()

def test_reload_discards_inflight_world_poll():
    plugin = _plugin()
    plugin._world_bridge_thread = None
    plugin._world_bridge_task = None
    plugin._world_bridge_stop = threading.Event()
    plugin.logger = Mock()
    waiting = threading.Event()
    cancelled = threading.Event()

    async def pending():
        waiting.set()
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()

    plugin._vision = Mock()
    plugin._world_context_loop_run = pending
    plugin._start_world_context_bridge(reset_cursor=True)
    assert waiting.wait(2)
    asyncio.run(plugin._stop_world_context_bridge())
    assert cancelled.is_set()
    assert plugin._world_bridge_thread is None
    assert plugin._world_bridge_task is None


def test_llm_tool_watch_start_returns_before_probe_and_probes_in_worker_thread():
    import time
    plugin = _plugin()
    plugin.logger = Mock()
    plugin._llm_tool_watch_thread = None
    plugin._llm_tool_watch_stop = threading.Event()
    entered = threading.Event()
    release = threading.Event()
    seen = []

    def fake_watch_once(*, initial=False, stop=None):
        seen.append((threading.current_thread().name, initial))
        entered.set()
        release.wait(3.0)
        return 0

    plugin._llm_tool_watch_once = fake_watch_once
    try:
        started = time.monotonic()
        plugin._start_llm_tool_reassert_loop()
        elapsed = time.monotonic() - started
        assert elapsed < 0.2, "启动路径不得同步等待首次探测"
        assert entered.wait(2.0)
        assert seen[0] == ("anyadance.llm_tool_watch", True)
        assert plugin._llm_tool_watch_thread.daemon is True
    finally:
        release.set()
        asyncio.run(plugin._stop_llm_tool_reassert_loop())
    assert plugin._llm_tool_watch_thread is None


def test_llm_tool_watch_restart_uses_fresh_stop_event():
    plugin = _plugin()
    plugin.logger = Mock()
    plugin._llm_tool_watch_thread = None
    plugin._llm_tool_watch_stop = threading.Event()
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def first_watch(*, initial=False, stop=None):
        calls.append((initial, stop, threading.get_ident()))
        entered.set()
        release.wait(3.0)
        return 0

    plugin._llm_tool_watch_once = first_watch
    plugin._start_llm_tool_reassert_loop()
    try:
        assert entered.wait(2.0)
        old_thread = plugin._llm_tool_watch_thread
        old_stop = plugin._llm_tool_watch_stop
        assert calls[0][0] is True and calls[0][1] is old_stop
        release.set()
        asyncio.run(plugin._stop_llm_tool_reassert_loop())
        assert old_stop.is_set()
        assert plugin._llm_tool_watch_thread is None

        second_entered = threading.Event()

        def second_watch(*, initial=False, stop=None):
            calls.append((initial, stop, threading.get_ident()))
            second_entered.set()
            return 0

        plugin._llm_tool_watch_once = second_watch
        plugin._start_llm_tool_reassert_loop()
        assert second_entered.wait(2.0)
        assert plugin._llm_tool_watch_stop is not old_stop
        assert not plugin._llm_tool_watch_stop.is_set()
        assert calls[-1][0] is True
        assert calls[-1][1] is plugin._llm_tool_watch_stop
        assert calls[-1][2] != threading.get_ident()
        if old_thread is not None:
            assert calls[-1][2] != old_thread.ident
    finally:
        release.set()
        asyncio.run(plugin._stop_llm_tool_reassert_loop())
    assert plugin._llm_tool_watch_stop.is_set()


def test_llm_tool_watch_once_skips_reassert_when_stop_set_during_probe():
    plugin = _plugin()
    plugin._llm_tools = {"probe": SimpleNamespace(name="probe")}
    plugin._reassert_llm_tools = Mock()
    stop = threading.Event()

    def registry_names():
        stop.set()
        return set()

    plugin._host_tool_registry_names = registry_names
    assert plugin._llm_tool_watch_once(initial=True, stop=stop) == 0
    plugin._reassert_llm_tools.assert_not_called()


def test_llm_tool_watch_once_skips_probe_and_reassert_when_stopped():
    plugin = _plugin()
    plugin._llm_tools = {"probe": SimpleNamespace(name="probe")}
    plugin._host_tool_registry_names = Mock(return_value=set())
    plugin._reassert_llm_tools = Mock()
    stop = threading.Event()
    stop.set()
    assert plugin._llm_tool_watch_once(stop=stop) == 0
    plugin._host_tool_registry_names.assert_not_called()
    plugin._reassert_llm_tools.assert_not_called()


def test_llm_tool_watch_once_reasserts_only_when_host_lost_tools():
    plugin = _plugin()
    plugin._llm_tools = {"probe": SimpleNamespace(name="probe")}
    plugin._host_tool_registry_names = Mock(return_value=set())
    plugin._reassert_llm_tools = Mock(return_value=1)
    plugin.logger = Mock()
    stop = threading.Event()
    assert plugin._llm_tool_watch_once(initial=True, stop=stop) == 1
    plugin._host_tool_registry_names.assert_called_once_with()
    plugin._reassert_llm_tools.assert_called_once_with()
    plugin._host_tool_registry_names.reset_mock()
    plugin._reassert_llm_tools.reset_mock()
    plugin._host_tool_registry_names.return_value = {"probe"}
    assert plugin._llm_tool_watch_once(stop=stop) == 0
    plugin._reassert_llm_tools.assert_not_called()
