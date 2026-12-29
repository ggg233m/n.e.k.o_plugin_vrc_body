"""验证绕障后的通行条件和巡航减速边界。"""
import math

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_avoidance import adjust_cruise, can_clear_after_pivot
from neko_anyadance_body.backend.nav_escape import EscapeWait
from neko_anyadance_body.backend.nav_grid import FREE, OCC, GridMeta, NavGrid


def test_pivot_clear_requires_alignment_and_checks_new_obstacles():
    # 无图时按传感器和方向判断，有图后不能在缺少位姿的情况下跳过走廊检查。
    assert can_clear_after_pivot(None, None, None, None)
    assert not can_clear_after_pivot(None, None, None, math.radians(81))
    assert not can_clear_after_pivot(None, None, None, math.nan)
    ng = NavGrid(np.full((50, 50), FREE, np.uint8), GridMeta(0.1, (0.0, 0.0), 1.0))
    pos = (2.0, 2.0)
    assert not can_clear_after_pivot(ng, pos, None, None)
    assert can_clear_after_pivot(ng, pos, 0.0, math.radians(-80))
    ng.grid[ng.to_cell((2.45, 2.0))] = OCC
    assert not can_clear_after_pivot(ng, pos, 0.0, 0.0)


@pytest.mark.parametrize("timeout", [4.0, 6.0])
def test_escape_wait_needs_both_publication_and_keyframe(timeout):
    wait = EscapeWait(since=10.0, updates=4, keyframe=7)
    options = {"timeout": timeout, "reason": "wait"}
    # 旧图重规划和单独更新帧号都不能提前解除等待。
    for updates, kf in [(4, 7), (5, 6)]:
        step = wait.step(10.0 + timeout, updates, kf, **options)
        assert step is not None and step.info["state"] == "wait_map"
        assert step.forward == step.turn_rate == 0.0
    assert wait.step(10.1, 5, 7, **options) is None
    assert wait.step(10.01 + timeout, 4, 6, **options) is None


@pytest.mark.parametrize("remaining, expected", [(None, 0.28), (0.81, 0.28), (0.80, 0.10), (0.35, 0.10)])
def test_cruise_floor_released_when_approaching_goal(remaining, expected):
    info = {}
    forward, turn, bias = adjust_cruise(
        0.4, 0.0, remaining_m=remaining, clearance=(0.85, 2.5, 2.5),
        dyn_stop=0.7, bias_ema=0.2, step_info=info,
    )
    assert forward == pytest.approx(expected)
    assert (turn, bias) == (0.0, 0.1)
    assert info == {"avoid_slow": 0.25}
