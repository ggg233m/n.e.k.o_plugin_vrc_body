"""导航 Rust 路径、回退路径及回环批处理的离线对照。"""
import math
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_mapping, nav_native
from neko_anyadance_body.backend.nav_grid import FREE, GridMeta, NavGrid, build_grid_csr_topology


requires_rust = pytest.mark.skipif(nav_native.STATUS != "ready", reason="未加载导航 Rust 内核")


def test_disabled_kernel_falls_back(monkeypatch):
    monkeypatch.setenv("VRC_NAV_RUST", "off")
    assert nav_native._load() == (None, "disabled")
    monkeypatch.setattr(nav_native, "_lib", None)
    mask = np.eye(7, dtype=bool)
    np.testing.assert_array_equal(nav_mapping._geodesic(mask, (0, 0)),
                                  nav_mapping._geodesic_heapq(mask, (0, 0)))


@requires_rust
def test_invalid_graph_and_unsupported_buffer_fall_back():
    offsets = np.array([0, 1, 1], np.int32)
    cols = np.array([1], np.int32)
    weights = np.ones(1)
    for x, y, z in [(offsets.astype(np.int64), cols, weights),
                    (np.repeat(offsets, 2)[::2], cols, weights),
                    (offsets, cols, weights.astype(np.float32)),
                    (offsets, cols, weights[:0]), (offsets, cols + 1, weights),
                    (offsets, cols, -weights), (offsets, cols, weights * np.nan)]:
        assert nav_native.dijkstra(x, y, z, 0, predecessors=True) is None


@requires_rust
def test_csr_distances_and_predecessors_match_scipy():
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(4108)
    for i in range(40):
        mask = rng.random((27, 36)) > (i % 5) * .16
        if i % 3 == 1:
            mask[:, 14] = False
        rr, _, _, offsets, cols, base = build_grid_csr_topology(mask)
        # 纯几何、对称等距岔路、按目标格计价的有向边均覆盖。
        weights = base if i % 2 == 0 else base * rng.integers(1, 5, size=len(rr))[cols]
        graph = sparse.csr_matrix((weights, cols, offsets), shape=(len(rr), len(rr)))
        start = int(rng.integers(len(rr)))
        expected = sparse.csgraph.dijkstra(graph, indices=start, return_predecessors=True)
        result = nav_native.dijkstra(offsets, cols, weights, start, predecessors=True)
        assert result is not None
        np.testing.assert_array_equal(result[0], expected[0])
        np.testing.assert_array_equal(result[1], expected[1])
        dist, pred = nav_native.dijkstra(offsets, cols, weights, start, predecessors=False)
        assert pred is None
        np.testing.assert_array_equal(dist, expected[0])


@requires_rust
def test_parallel_frontier_and_plan_preserve_forced_start_and_cache():
    pytest.importorskip("scipy.sparse")
    grid = NavGrid(np.full((93, 95), FREE, np.uint8), GridMeta(.1, (0., 0.), 1.))
    grid.build(.2)
    start, goal = (15, 16), (78, 69)
    cost = grid._cost().copy()
    forced = cost.copy()
    forced[start] = np.inf
    forced[30:60, 40] = np.inf
    disconnected = forced.copy()
    disconnected[:, 40] = np.inf

    def paths():
        return (grid._astar_scipy(start, goal, cost, _center_cost=True),
                grid._astar_scipy(start, goal, forced),
                grid._astar_scipy(start, goal, disconnected),
                nav_mapping._geodesic(grid.center, start))

    with patch.object(nav_native, "_lib", None):
        ref = paths()
    assert ref[0] and ref[1] and ref[2] is None
    with patch("scipy.sparse.csgraph.dijkstra", side_effect=AssertionError("意外回退到 SciPy")):
        with ThreadPoolExecutor(max_workers=3) as pool:
            for result in pool.map(lambda _: paths(), range(6)):
                assert result[:3] == ref[:3]
                np.testing.assert_array_equal(result[3], ref[3])


def test_anchor_cache_preserves_order_and_excludes_new_outliers():
    mapper = nav_mapping.KeyframeGridMapper(nav_mapping.MapperConfig())
    empty = np.empty((0, 3))
    for k, x in [(8, -1.), (1, 1.), (5, 100.)]:
        pose = np.eye(4)
        pose[0, 3] = x
        mapper.add_keyframe(k, empty, pose)
    assert mapper.anchor((0., 0.))[0] == 8
    mapper._outlier_keys.add(8)
    assert mapper.anchor((0., 0.))[0] == 1
    mapper.update_poses({5: np.eye(4)})
    assert mapper.anchor((0., 0.))[0] == 5
    mapper._outlier_keys.update({1, 5})
    assert mapper.anchor((0., 0.)) is None


@pytest.mark.parametrize("rays", [False, True])
def test_batch_update_matches_individual_cell_shifts(rays):
    mapper = nav_mapping.KeyframeGridMapper(nav_mapping.MapperConfig(res_m=.125, ray_clear=rays))
    updates = {}
    dirty = set()
    for k in range(1030):
        mapper.add_keyframe(k, np.empty((0, 3)), np.eye(4))
        mapper._applied[k] = ((None, None, None, None, np.zeros(2)), 0, 0)
        mapper._ray_applied[k] = ((None, np.array([.0625, 0.])), 0, 0)
        t = np.eye(4)
        t[0, 3] = [.0625, -.0625, .1875, -.1875, .001][k % 5]
        if k == 512:
            t[0, 3] = math.nan
        elif k == 514:
            t[0, 0] = -1.
            dirty.add(k)
        elif round(t[0, 3] / .125) or (rays and round((t[0, 3] - .0625) / .125)):
            dirty.add(k)
        updates[k] = t
    mapper._dirty.clear()
    version = mapper._ver
    assert mapper.update_poses(updates) == .1875
    assert mapper._dirty == dirty
    assert mapper._ver == version + len(updates) - 1
    assert mapper.skipped_poses == 1
    updates[0][0, 3] = 10.
    assert mapper.pose(0)[0, 3] == .0625
