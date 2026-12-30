"""运行时代码不得依赖 research/（离线工具、录制器；不进安装包）。"""

from __future__ import annotations

import ast
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_RESEARCH_TOP = {"research", "tools", "slam"}
_RECORDER_MODULES = {p.stem for p in (ROOT / "research" / "recorder").glob("*.py")}


def _runtime_files():
    yield from ROOT.glob("*.py")
    yield from (ROOT / "sdk" / "python").glob("*.py")
    yield from (ROOT / "integrations" / "neko").rglob("*.py")
    yield from (ROOT / "backend").rglob("*.py")


def _bad_imports(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            if top in _RESEARCH_TOP or top in _RECORDER_MODULES:
                yield node.lineno, name


class ResearchIsolationTest(unittest.TestCase):
    def test_runtime_does_not_import_research(self):
        hits = [f"{p.relative_to(ROOT)}:{ln} import {n}"
                for p in _runtime_files() for ln, n in _bad_imports(p)]
        self.assertEqual(hits, [])

    def test_main_tests_do_not_depend_on_research(self):
        """主线 tests/ 不得依赖 research/（研究脚本测试统一放在 research/tests/）。"""
        hits: list[str] = []
        self_path = Path(__file__).resolve()
        for path in sorted((ROOT / "tests").rglob("*.py")):
            if path.resolve() == self_path:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] == "research":
                            hits.append(f"{path.relative_to(ROOT)}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    if node.module.split(".")[0] == "research":
                        hits.append(f"{path.relative_to(ROOT)}:{node.lineno} from {node.module}")
                elif (
                    isinstance(node, ast.BinOp)
                    and isinstance(node.op, ast.Div)
                    and isinstance(node.right, ast.Constant)
                    and node.right.value == "research"
                ):
                    hits.append(f"{path.relative_to(ROOT)}:{node.lineno} path / 'research'")
                elif (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value.replace("\\", "/").startswith("research/")
                ):
                    hits.append(f"{path.relative_to(ROOT)}:{node.lineno} str {node.value!r}")
        self.assertEqual(hits, [])

    def test_research_excluded_from_package(self):
        cfg = tomllib.loads((ROOT / "integrations" / "neko" / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn("research", cfg["tool"]["neko"]["build"]["exclude_dirs"])

    def test_no_research_code_left_at_old_locations(self):
        # tools/ 仅允许本机 gitignore 的外部运行时/权重目录（inferzero/llama.cpp），不得再放脚本。
        tools_dir = ROOT / "tools"
        if tools_dir.exists():
            allowed_local_assets = {"inferzero", "llama.cpp", "__pycache__"}
            leftovers = sorted(p.name for p in tools_dir.iterdir() if p.name not in allowed_local_assets)
            self.assertEqual(leftovers, [], f"tools/ 应已并入 research/tools/，发现残留：{leftovers}")
        for old in ("slam", "audit"):
            self.assertFalse((ROOT / old).exists(), f"{old}/ 应已并入 research/")


if __name__ == "__main__":
    unittest.main()
