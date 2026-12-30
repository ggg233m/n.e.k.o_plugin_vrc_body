"""在没有宿主 SDK 的测试环境中提供旧全量包的导入布局。"""

from pathlib import Path
import sys
import types

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = PACKAGE_ROOT / "integrations" / "neko"

if "neko_anyadance_body" not in sys.modules:
    package = types.ModuleType("neko_anyadance_body")
    # 插件模块来自独立目录，后端位于仓库根下。隔离测试另行验证两端独立运行。
    package.__path__ = [str(PLUGIN_ROOT), str(PACKAGE_ROOT)]  # type: ignore[attr-defined]
    sys.modules["neko_anyadance_body"] = package
