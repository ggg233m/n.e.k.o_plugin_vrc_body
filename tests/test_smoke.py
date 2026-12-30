from __future__ import annotations

import ast
from pathlib import Path
import re
import tomllib
import unittest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body import tool_defs
from neko_anyadance_body.backend.config import BodyConfig
from neko_anyadance_body.instructions import BODY_AI_INSTRUCTIONS
from neko_anyadance_body.backend.motion import GESTURE_NAMES
from neko_anyadance_body.backend.behavior import EXPRESSION_INTENTS


ROOT = Path(__file__).resolve().parents[1]


class PluginSmokeTests(unittest.TestCase):
    def test_manifest_and_entry_class_match(self) -> None:
        with (_bootstrap.PLUGIN_ROOT / "plugin.toml").open("rb") as handle:
            manifest = tomllib.load(handle)
        plugin = manifest["plugin"]
        self.assertEqual(plugin["id"], "neko_anyadance_body")
        self.assertEqual(plugin["entry"], "plugin.plugins.neko_anyadance_body:NekoAnyadanceBodyPlugin")
        self.assertFalse(manifest["plugin_runtime"]["auto_start"])
        self.assertEqual(manifest["plugin_runtime"]["timeout"], 60.0)
        self.assertNotIn("vmc_idle", manifest)
        self.assertEqual(manifest["backend"]["mode"], "external")
        self.assertTrue((_bootstrap.PLUGIN_ROOT / plugin["ui"]["panel"][0]["entry"]).is_file())

        tree = ast.parse((_bootstrap.PLUGIN_ROOT / "__init__.py").read_text(encoding="utf-8"))
        classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        self.assertIn("NekoAnyadanceBodyPlugin", classes)

    def test_runtime_dependencies_are_bounded_and_exclude_onnxruntime(self) -> None:
        with (ROOT / "pyproject.toml").open("rb") as handle:
            project = tomllib.load(handle)["project"]
        for requirement in project["dependencies"]:
            spec = requirement.split(";", 1)[0]
            # 宿主已钉 onnxruntime；声明就会被 vendor，同进程两份 DLL 互相打架。
            self.assertFalse(spec.strip().lower().startswith("onnxruntime"), requirement)
            self.assertIn("<", spec, f"{requirement} 缺上界")

    def test_all_tool_definition_modules_execute(self) -> None:
        self.assertEqual(tool_defs.BODY_STATUS["name"], "body_status")
        self.assertEqual(tool_defs.BODY_VRCHAT_INPUT["name"], "body_vrchat_input")
        self.assertEqual(tool_defs.WORLD_OBSERVE["name"], "world_observe")
        self.assertEqual(tool_defs.VRC_VISION_START["name"], "vrc_vision_start")
        self.assertEqual(tool_defs.VRC_VISION_STOP["name"], "vrc_vision_stop")
        self.assertEqual(tool_defs.BODY_EXPRESS["name"], "body_express")
        reach_preconditions = tool_defs.BODY_REACH_AND_GRAB["parameters"]["properties"]["preconditions"]
        self.assertEqual(reach_preconditions["maxItems"], 16)
        condition_kinds = set(
            reach_preconditions["items"]["properties"]["kind"]["enum"]
        )
        self.assertEqual(
            condition_kinds,
            {"world_available", "entity_visible", "event_recent"},
        )
        self.assertIn("idle", tool_defs.BODY_EXPRESS["parameters"]["properties"]["intent"]["enum"])
        stop_properties = tool_defs.BODY_STOP["parameters"]["properties"]
        self.assertIn("unfreeze", stop_properties["scope"]["enum"])
        # 来源只给插件内部用，故意不进 Schema：声明出来等于给模型一个把自己锁死的
        # 按钮（填 "panel" 就再也解不开），还白占一份上下文。实现里它叫 _source，
        # 共用派发体会把下划线开头的 arguments 剥掉，所以两条路都填不进来。
        self.assertNotIn("source", stop_properties)
        self.assertEqual(tool_defs.BODY_GOAL["name"], "body_goal")
        self.assertEqual(tool_defs.BODY_LOOK["name"], "body_look")
        self.assertIn("body_goal", BODY_AI_INSTRUCTIONS)
        self.assertIn("body_stop", BODY_AI_INSTRUCTIONS)
        self.assertIn("body_turn", BODY_AI_INSTRUCTIONS)
        self.assertIn("body_look", BODY_AI_INSTRUCTIONS)
        self.assertIn("accepted=true", BODY_AI_INSTRUCTIONS)
        self.assertIn("overlay.candidates", tool_defs.VRC_VISION_FRAME["description"])
        goal_properties = tool_defs.VRC_AUTONOMY_GOAL["parameters"]["properties"]
        self.assertIn("target_ref", goal_properties)
        self.assertIn("frame_revision", goal_properties)
        self.assertIn("后端", goal_properties["target_ref"]["description"] + tool_defs.VRC_AUTONOMY_GOAL["description"])
        self.assertIn("selector", goal_properties)
        self.assertIn("constraints", goal_properties)
        self.assertIn("approach_observe", goal_properties["kind"]["enum"])
        self.assertIn("depart", goal_properties["kind"]["enum"])
        self.assertIn("wander", goal_properties["kind"]["enum"])
        self.assertIn("observe_seconds", goal_properties["constraints"]["properties"])
        self.assertIn("turn_deg", goal_properties["constraints"]["properties"])
        self.assertIn("direction_scores", goal_properties["constraints"]["properties"])
        self.assertIn("导航器不会自行选择", tool_defs.VRC_AUTONOMY_GOAL["description"])
        self.assertIn("based_on_revision", goal_properties)
        wander_step = tool_defs.VRC_WANDER_STEP
        self.assertEqual(wander_step["name"], "vrc_wander_step")
        self.assertEqual(
            set(wander_step["parameters"]["properties"]),
            {"direction"},
        )
        self.assertEqual(
            set(wander_step["parameters"]["properties"]["direction"]["enum"]),
            {"left", "forward", "right"},
        )
        self.assertIn("不接受 target_id", wander_step["description"])
        declared_gestures = tool_defs.BODY_GESTURE["parameters"]["properties"]["name"]["enum"]
        self.assertEqual(set(declared_gestures), set(GESTURE_NAMES))
        intents = tool_defs.BODY_EXPRESS["parameters"]["properties"]["intent"]["enum"]
        self.assertEqual(set(intents), set(EXPRESSION_INTENTS))

    def test_instructions_never_name_a_tool_the_main_model_cannot_call(self) -> None:
        # 注入的规则和工具 Schema 抢同一份注意力预算，而主模型只能看到 @llm_tool
        # 那一张表。规则里提一个它没有的工具名，就是在诱导它去调一个调不到的工具
        # ——这正是「tool 调用不积极」的成因之一，所以用测试钉住。
        source = (_bootstrap.PLUGIN_ROOT / "__init__.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        live: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                if "llm_tool" not in ast.unparse(decorator.func):
                    continue
                # 实际写法是 @llm_tool(**BODY_GESTURE)，也兼容 tool_defs.X 形式。
                for name in re.findall(r"(?:tool_defs\.)?\b([A-Z][A-Z_]{3,})\b", ast.unparse(decorator)):
                    definition = getattr(tool_defs, name, None)
                    if isinstance(definition, dict) and definition.get("name"):
                        live.add(str(definition["name"]))
        self.assertTrue(live, "未能解析出任何 @llm_tool 工具，测试本身失效了")

        # 面板与 Agent 专属的命令也是「主模型没有的工具」。
        all_tools = {
            value["name"]
            for key, value in vars(tool_defs).items()
            if key.isupper() and isinstance(value, dict) and isinstance(value.get("name"), str)
        }
        stripped = sorted(all_tools - live)
        mentioned = [name for name in stripped if re.search(rf"(?<![a-z_]){re.escape(name)}(?![a-z_])", BODY_AI_INSTRUCTIONS)]
        self.assertEqual(mentioned, [], f"instructions.py 提到了主模型调不到的工具：{mentioned}")

        # 反向：收口后的 5 个高层工具必须全部被规则覆盖，且低层导航工具不再直接暴露给主对话模型。
        self.assertEqual(live, {"body_goal", "body_stop", "body_turn", "body_look", "body_chatbox"})
        for required in ("body_goal", "body_stop", "body_turn", "body_look", "body_chatbox"):
            self.assertIn(required, live)
            self.assertIn(required, BODY_AI_INSTRUCTIONS)

    def test_behavior_config_is_bounded(self) -> None:
        config = BodyConfig.from_mapping({
            "behavior": {
                "default_crossfade_ms": 450,
                "protect_full_body_motion": False,
                "prefer_vmd_expressions": False,
                "transition_history_size": 24,
            }
        })
        self.assertEqual(config.behavior.default_crossfade_ms, 450)
        self.assertFalse(config.behavior.protect_full_body_motion)
        self.assertFalse(config.behavior.prefer_vmd_expressions)
        self.assertEqual(config.behavior.transition_history_size, 24)
        with self.assertRaisesRegex(ValueError, "transition_history_size"):
            BodyConfig.from_mapping({"behavior": {"transition_history_size": 2}})

    def test_vision_config_is_disabled_and_bounded_by_default(self) -> None:
        default = BodyConfig.from_mapping({})
        self.assertFalse(default.vision.enabled)
        self.assertEqual(default.vision.source, "none")
        self.assertEqual(default.vision.onnxruntime_cuda, "auto")
        self.assertEqual(default.vision.onnxruntime_cuda_device_id, 0)
        configured = BodyConfig.from_mapping({
            "vision": {
                "enabled": True,
                "source": "external",
                "interval_ms": 50,
                "queue_size": 2,
                "detector_interval_ms": 500,
                "detector_accelerator_interval_ms": 100,
                "onnxruntime_cuda": "disabled",
                "onnxruntime_cuda_device_id": 2,
                "semantic_endpoint": "http://127.0.0.1:8000/v1/chat/completions",
                "semantic_model": "local-vlm",
            }
        })
        self.assertTrue(configured.vision.enabled)
        self.assertEqual(configured.vision.interval_ms, 50)
        self.assertEqual(configured.vision.queue_size, 2)
        self.assertEqual(configured.vision.detector_interval_ms, 500)
        self.assertEqual(configured.vision.detector_accelerator_interval_ms, 100)
        self.assertEqual(configured.vision.onnxruntime_cuda, "disabled")
        self.assertEqual(configured.vision.onnxruntime_cuda_device_id, 2)
        self.assertEqual(
            configured.vision.semantic_endpoint,
            "http://127.0.0.1:8000/v1/chat/completions",
        )
        self.assertEqual(configured.vision.semantic_model, "local-vlm")
        self.assertEqual(configured.vision.lifecycle_watermark_limit, 4096)
        self.assertEqual(configured.vision.monitor_index, -1)
        self.assertEqual(configured.vision.dxcam_device_idx, -1)
        self.assertEqual(configured.vision.dxcam_output_idx, -1)
        self.assertEqual(configured.vision.dxcam_backend, "auto")
        selected = BodyConfig.from_mapping({
            "vision": {
                "monitor_index": 2,
                "dxcam_device_idx": 1,
                "dxcam_output_idx": 0,
                "dxcam_backend": "winrt",
            }
        })
        self.assertEqual(selected.vision.monitor_index, 2)
        self.assertEqual(selected.vision.dxcam_device_idx, 1)
        self.assertEqual(selected.vision.dxcam_output_idx, 0)
        self.assertEqual(selected.vision.dxcam_backend, "winrt")
        inherited = BodyConfig.from_mapping({
            "vision": {"detector_interval_ms": 250}
        })
        self.assertEqual(inherited.vision.detector_accelerator_interval_ms, 250)
        preferred = BodyConfig.from_mapping({
            "vision": {"onnxruntime_cuda": "prefer"}
        })
        self.assertEqual(preferred.vision.onnxruntime_cuda, "prefer")
        with self.assertRaisesRegex(ValueError, "vision.source"):
            BodyConfig.from_mapping({"vision": {"source": "unknown"}})
        with self.assertRaisesRegex(ValueError, "vision.dxcam_backend"):
            BodyConfig.from_mapping({"vision": {"dxcam_backend": "unknown"}})
        with self.assertRaisesRegex(ValueError, "vision.onnxruntime_cuda"):
            BodyConfig.from_mapping({"vision": {"onnxruntime_cuda": "required"}})
        with self.assertRaisesRegex(ValueError, "vision.monitor_index"):
            BodyConfig.from_mapping({"vision": {"monitor_index": -2}})
        with self.assertRaisesRegex(ValueError, "vision.interval_ms"):
            BodyConfig.from_mapping({"vision": {"interval_ms": 5}})
        with self.assertRaisesRegex(ValueError, "vision.lifecycle_watermark_limit"):
            BodyConfig.from_mapping({"vision": {"lifecycle_watermark_limit": 128}})
        with self.assertRaisesRegex(ValueError, "semantic_endpoint"):
            BodyConfig.from_mapping({"vision": {"semantic_endpoint": "file:///tmp/model"}})

    def test_integer_config_values_are_not_silently_truncated(self) -> None:
        with self.assertRaisesRegex(ValueError, "anyadance.port"):
            BodyConfig.from_mapping({"anyadance": {"port": 39570.5}})

    def test_vrchat_osc_config_is_bounded(self) -> None:
        config = BodyConfig.from_mapping({
            "vrchat_osc": {
                "enabled": True,
                "send_port": 9100,
                "listen_port": 9101,
                "input_pulse_ms": 80,
                "awareness_parameters": ["NEKO_Action", "NEKO_Holding"],
            }
        })
        self.assertEqual(config.vrchat_osc.send_port, 9100)
        self.assertEqual(config.vrchat_osc.listen_port, 9101)
        self.assertEqual(config.vrchat_osc.input_pulse_ms, 80)
        self.assertEqual(config.vrchat_osc.awareness_parameters, ("NEKO_Action", "NEKO_Holding"))

        with self.assertRaisesRegex(ValueError, "input_pulse_ms"):
            BodyConfig.from_mapping({"vrchat_osc": {"input_pulse_ms": 5}})

    def test_vmc_idle_config_is_bounded(self) -> None:
        config = BodyConfig.from_mapping({
            "vmc_idle": {
                "enabled": True,
                "listen_port": 39540,
                "stale_after_ms": 750,
            }
        })
        self.assertEqual(config.vmc_idle.listen_port, 39540)
        self.assertEqual(config.vmc_idle.stale_after_ms, 750)
        self.assertFalse(config.vmc_idle.manage_host_output)
        with self.assertRaisesRegex(ValueError, "stale_after_ms"):
            BodyConfig.from_mapping({"vmc_idle": {"stale_after_ms": 20}})

    def test_safety_config_is_bounded(self) -> None:
        config = BodyConfig.from_mapping({
            "safety": {"max_position_abs_m": 30.0, "max_y_m": 25.0}
        })
        self.assertEqual(config.safety.max_position_abs_m, 30.0)
        self.assertEqual(config.safety.max_y_m, 25.0)

        with self.assertRaisesRegex(ValueError, "max_y_m"):
            BodyConfig.from_mapping({"safety": {"max_y_m": 25.1}})
        # Y 轴上限高于全轴位置边界时，.nya 加载器会限制到一个随后被帧校验器
        # 拒绝的数值。
        with self.assertRaisesRegex(ValueError, "max_position_abs_m"):
            BodyConfig.from_mapping({"safety": {"max_y_m": 10.0}})


if __name__ == "__main__":
    unittest.main()
