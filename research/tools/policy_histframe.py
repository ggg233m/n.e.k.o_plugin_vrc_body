"""保留训练脚本的旧导入路径，视觉历史帧间隔由后端统一定义。"""

import sys
from pathlib import Path

# 直接从 research/tools 运行脚本时也能导入项目里的共用定义。
_ROOT = str(Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backend.nav_history import (  # noqa: E402,F401
    HISTORY_FRAME_S, HISTORY_FRAME_STEPS, OBS_GRID_S, describe, history_frame_offset_s,
)
