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

    def delta(rev, **kwargs):
        calls.append(rev)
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
