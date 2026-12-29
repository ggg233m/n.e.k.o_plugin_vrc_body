# -*- coding: utf-8 -*-
"""离线研究脚本测试分组的共享初始化。

研究脚本测试位于 ``research/tests/``，与主线 ``tests/`` 分进程运行
（避免模块级 ``sys.path.insert(..., "research/tools")`` 污染主线测试）：
  - 主线：``pytest``（``pyproject.toml`` 的 ``testpaths = ["tests"]``）
  - 研究：``pytest research/tests``
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

# 必须早于任何 backend 导入：与 tests/conftest.py 保持一致，避免拉起 LAS2 子进程。
os.environ.setdefault("NEKO_LAS_DISABLE", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 预注册 neko_anyadance_body 虚拟包，保证研究测试引用 osc/driver_log 等模块时不依赖 N.E.K.O SDK。
from tests import _bootstrap  # noqa: E402, F401

_RESEARCH_TESTS_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """为 research/tests/ 下收集到的全部用例统一打上 ``research`` 标记。"""
    mark = pytest.mark.research
    for item in items:
        try:
            Path(str(item.path)).resolve().relative_to(_RESEARCH_TESTS_DIR)
        except ValueError:
            continue
        item.add_marker(mark)
