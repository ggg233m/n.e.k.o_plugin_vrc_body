"""导航必选 Rust 原生内核、与纯 Python 参考真值对照及 orphan 产物分支管理测试。"""
import json
import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from tests import _bootstrap  # noqa: F401
from tests._nav_ref import (
    astar_heapq,
    bow_transform_py,
    build_grid_csr_topology,
    geodesic_heapq,
    ray_veto_py,
    ray_voxels_py,
    scatter_acc_py,
    scatter_ray_py,
)
from neko_anyadance_body.backend import nav_mapping, nav_native
from neko_anyadance_body.backend.nav_bow import BowVocabulary
from neko_anyadance_body.backend.nav_grid import FREE, GridMeta, NavGrid


requires_rust = pytest.mark.skipif(nav_native.STATUS != "ready", reason="未加载导航 Rust 内核")


def _path_cost(path: list[tuple[int, int]], cost_2d: np.ndarray) -> float:
    return sum(
        math.hypot(r1 - r0, c1 - c0) * float(cost_2d[r1, c1])
        for (r0, c0), (r1, c1) in zip(path, path[1:])
    )


def test_missing_native_kernel_raises_clear_error(monkeypatch):
    import io
    from neko_anyadance_body.backend import nav_online, process as backend_process

    monkeypatch.setattr(nav_native, "_lib", None)
    monkeypatch.setattr(nav_native, "STATUS", "not_built")
    with pytest.raises(RuntimeError, match="native_artifacts.py"):
        nav_native.require_lib()
    with pytest.raises(RuntimeError, match="native_artifacts.py"):
        nav_mapping._geodesic(np.eye(5, dtype=bool), (0, 0))
    vocab = BowVocabulary(branching=4, depth=1, seed=0)
    vocab.levels = [np.zeros((1, 4, 256), dtype=np.uint8)]
    with pytest.raises(RuntimeError, match="native_artifacts.py"):
        vocab.transform(np.zeros((3, 32), dtype=np.uint8))

    # 后端启动即提示（不阻塞非导航服务）
    buf = io.StringIO()
    assert backend_process._warn_missing_nav_native(buf) is True
    assert "native_artifacts.py pull" in buf.getvalue()
    assert "native_artifacts.py build" in buf.getvalue()

    # NavMesh start() 入口前置拒绝，不拉起任何采集/建图线程
    nav = nav_online.OnlineNavigator(
        motion_history=lambda: [],
        send_move=lambda _f, _ms: None,
        send_turn=lambda _r: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: "test",
    )
    res = nav.start()
    assert res["ok"] is False and res["started"] is False
    assert res["reason"] == "native_nav_unavailable"
    assert "native_artifacts.py" in res["error"]
    assert nav._threads == []
    assert any("native_artifacts.py" in err for err in res["errors"])

    # 双候选路径仅 mock is_file=True 但实际无文件（stat 抛 FileNotFoundError）时不得崩
    monkeypatch.setattr(nav_native.Path, "is_file", lambda self: True)
    monkeypatch.setattr(
        nav_native.Path, "stat",
        lambda self, *a, **kw: (_ for _ in ()).throw(FileNotFoundError(str(self))),
    )
    monkeypatch.setattr(nav_native.ct, "CDLL", lambda _: object())
    lib_inc, st_inc, _ = nav_native._load()
    assert lib_inc is None and st_inc == "incompatible"


@requires_rust
def test_invalid_graph_and_unsupported_buffer_return_none():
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
def test_parallel_frontier_and_plan_preserve_forced_start_and_thread_safety():
    grid = NavGrid(np.full((93, 95), FREE, np.uint8), GridMeta(.1, (0., 0.), 1.))
    grid.build(.2)
    start, goal = (15, 16), (78, 69)
    cost = grid._cost().copy()
    forced = cost.copy()
    forced[start] = np.inf
    forced[30:60, 40] = np.inf
    disconnected = forced.copy()
    disconnected[:, 40] = np.inf

    ref_p0 = astar_heapq(cost, start, goal)
    ref_p1 = astar_heapq(forced, start, goal)
    ref_p2 = astar_heapq(disconnected, start, goal)
    ref_geo = geodesic_heapq(grid.center, start)
    assert ref_p0 and ref_p1 and ref_p2 is None

    def paths():
        return (grid._astar(start, goal, cost),
                grid._astar(start, goal, forced),
                grid._astar(start, goal, disconnected),
                nav_mapping._geodesic(grid.center, start))

    with patch("scipy.sparse.csgraph.dijkstra", side_effect=AssertionError("不应调用 SciPy")):
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: paths(), range(6)))
    for p0, p1, p2, geo in results:
        assert p0 is not None and p0[0] == start and p0[-1] == goal
        assert p1 is not None and p1[0] == start and p1[-1] == goal
        assert p2 is None
        assert math.isclose(_path_cost(p0, cost), _path_cost(ref_p0, cost), rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(_path_cost(p1, forced), _path_cost(ref_p1, forced), rel_tol=0.0, abs_tol=1e-9)
        np.testing.assert_array_equal(geo, ref_geo)
        # 多线程同输入结果完全确定一致
        assert (p0, p1) == (results[0][0], results[0][1])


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


@requires_rust
def test_rust_grid_geodesic_target_dijkstra_and_erode_match_ref():
    rng = np.random.default_rng(2027)
    grid = np.full((80, 90), FREE, np.uint8)
    grid[20:60, 45] = 0
    grid[40, 45] = FREE
    grid[5:15, 70:85] = 89
    grid[60:75, 10:25] = 89
    ng = NavGrid(grid, GridMeta(0.1, (0.0, 0.0), 0.755))
    ng.build(0.25)

    ref_geo = geodesic_heapq(ng.center, (40, 20))
    got_geo = nav_mapping._geodesic(ng.center, (40, 20))
    np.testing.assert_array_equal(got_geo, ref_geo)

    cost = ng._cost()
    ref_path = astar_heapq(cost, (40, 20), (40, 70))
    got_path = ng._astar((40, 20), (40, 70), cost)
    assert ref_path is not None and got_path is not None
    assert math.isclose(_path_cost(got_path, cost), _path_cost(ref_path, cost), rel_tol=0.0, abs_tol=1e-9)

    # 直接验证 frontier_erode_v2（含 argmin 坐标与可选 grid==FREE 过滤）与 cv2.erode 逐位一致
    geo_raw = rng.uniform(0.0, 50.0, size=(60, 70)).astype(np.float32)
    geo_raw[rng.random((60, 70)) < 0.15] = np.inf
    grid_mask = (rng.random((60, 70)) > 0.25).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    big = float(np.finfo(np.float32).max)
    geo_f = np.where(np.isfinite(geo_raw) & (grid_mask == FREE), geo_raw, np.float32(big))
    ref_er = cv2.erode(geo_f, ker, borderType=cv2.BORDER_CONSTANT, borderValue=big)
    er = rng.integers(0, 60, size=300, dtype=np.int32)
    ec = rng.integers(0, 70, size=300, dtype=np.int32)
    kr, kc = np.nonzero(ker > 0)
    kr_off = (kr - 8).astype(np.int32)
    kc_off = (kc - 8).astype(np.int32)
    got_er, got_r, got_c = nav_native.frontier_erode(geo_raw, er, ec, kr_off, kc_off, big, grid=grid_mask, free_val=FREE)
    np.testing.assert_array_equal(got_er, ref_er[er, ec])
    for i in range(len(er)):
        if got_er[i] < big:
            assert 0 <= got_r[i] < 60 and 0 <= got_c[i] < 70
            assert grid_mask[got_r[i], got_c[i]] == FREE
            assert geo_raw[got_r[i], got_c[i]] == got_er[i]
            # 校验字典序最小 argmin 与窗口扫描完全一致
            r_lo, r_hi = max(0, int(er[i]) - 8), min(60, int(er[i]) + 9)
            c_lo, c_hi = max(0, int(ec[i]) - 8), min(70, int(ec[i]) + 9)
            km = (ker > 0)[r_lo - (int(er[i]) - 8):r_hi - (int(er[i]) - 8),
                           c_lo - (int(ec[i]) - 8):c_hi - (int(ec[i]) - 8)]
            pr, pc = np.nonzero(km & (geo_f[r_lo:r_hi, c_lo:c_hi] == got_er[i]))
            assert (int(got_r[i]), int(got_c[i])) == (int(pr[0]) + r_lo, int(pc[0]) + c_lo)
        else:
            assert got_r[i] == -1 and got_c[i] == -1


@requires_rust
def test_rust_ray_voxels_veto_scatter_and_bow_match_ref():
    from neko_anyadance_body.backend import nav_loop

    rng = np.random.default_rng(7788)
    cfg = nav_mapping.MapperConfig(res_m=0.10, ray_clear=True, hi_bands=True, q_tiers=True)

    # 1a. _ray_voxels 常规稠密包围盒逐位一致
    rxy = rng.uniform(-4.5, 4.5, size=(1800, 2)).astype(np.float32)
    h = rng.uniform(-0.4, 2.2, size=1800).astype(np.float32)
    t = np.array([1.23, -0.77], dtype=np.float64)
    ref_hits, ref_miss = ray_voxels_py(rxy, h, t, 1.73, cfg)
    got_hits, got_miss = nav_mapping._ray_voxels(rxy, h, t, 1.73, cfg)
    np.testing.assert_array_equal(got_hits, ref_hits)
    np.testing.assert_array_equal(got_miss, ref_miss)

    # 1b. _ray_voxels 超大稀疏包围盒（800×800×10 > 1<<22，同时通过 _xy_span_ok）走 Rust 稀疏排序分支
    sparse_rxy = np.array([
        [-40.0, -40.0],
        [40.0, 40.0],
        [2.5, 0.3],
        [2.5, 0.3],
        [-3.0, 1.2],
    ], dtype=np.float32)
    sparse_h = np.array([0.4, 1.8, 0.5, 0.5, 0.0], dtype=np.float32)
    ref_sh, ref_sm = ray_voxels_py(sparse_rxy, sparse_h, t, 1.73, cfg)
    got_sh, got_sm = nav_mapping._ray_voxels(sparse_rxy, sparse_h, t, 1.73, cfg)
    np.testing.assert_array_equal(got_sh, ref_sh)
    np.testing.assert_array_equal(got_sm, ref_sm)

    # 1c. _ray_voxels 动态扩容重试（单帧 miss 数超过初始 131_072 缓冲上限）
    ang = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    heights = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5], dtype=np.float32)
    ring = np.column_stack([np.cos(ang) * 4.8, np.sin(ang) * 4.8]).astype(np.float32)
    dense_rxy = np.vstack([ring for _ in heights])
    dense_h = np.repeat(heights, len(ring))
    cfg_fine = nav_mapping.MapperConfig(res_m=0.02, ray_step_m=0.02, ray_z_m=0.05, ray_stop_m=0.10)
    got_dh, got_dm = nav_mapping._ray_voxels(dense_rxy, dense_h, np.zeros(2), 1.73, cfg_fine)
    assert len(got_dm) > 131_072
    ref_dh, ref_dm = ray_voxels_py(dense_rxy, dense_h, np.zeros(2), 1.73, cfg_fine)
    np.testing.assert_array_equal(got_dh, ref_dh)
    np.testing.assert_array_equal(got_dm, ref_dm)

    # 2a. scatter_acc（val_kind=0/1/2 + 混合 ±1 权重）与 scatter_ray 逐位一致
    for vkind in (0, 1, 2):
        acc0 = np.zeros((40, 50), dtype=np.float64)
        ix_l = [rng.integers(-5, 30, size=120, dtype=np.int32) for _ in range(4)]
        iy_l = [rng.integers(-3, 25, size=120, dtype=np.int32) for _ in range(4)]
        if vkind == 0:
            val_l = None
        elif vkind == 1:
            val_l = [rng.integers(1, 8, size=120, dtype=np.int32) for _ in range(4)]
        else:
            val_l = [rng.uniform(-2.0, 5.0, size=120).astype(np.float64) for _ in range(4)]
        sx_l, sy_l, sg_l = [0, 2, -1, 3], [0, -1, 2, 1], [1.0, -1.0, 1.0, -1.0]
        ref_acc = scatter_acc_py(acc0, -10, -10, ix_l, iy_l, val_l, sx_l, sy_l, sg_l, vkind)
        got_acc = acc0.copy()
        nav_native.scatter_acc(got_acc, -10, -10, ix_l, iy_l, val_l, sx_l, sy_l, sg_l, vkind)
        np.testing.assert_allclose(got_acc, ref_acc, rtol=0.0, atol=1e-12)

    ray_acc0 = np.zeros((6, 20, 25), dtype=np.int32)
    r_arrs = [rng.integers(10, ray_acc0.size - 10, size=300, dtype=np.int32) for _ in range(4)]
    r_offs, r_sgs = [0, 3, -4, 2], [1, -1, 1, -1]
    ref_racc = scatter_ray_py(ray_acc0, r_arrs, r_offs, r_sgs)
    got_racc = ray_acc0.copy()
    nav_native.scatter_ray(got_racc, r_arrs, r_offs, r_sgs)
    np.testing.assert_array_equal(got_racc, ref_racc)

    # 2b. ray_veto（整数/小数 beta，带/不带 walk_line）逐位一致
    acc_o = rng.uniform(0.0, 6.0, size=(24, 30)).astype(np.float64)
    r_hit = rng.integers(0, 4, size=(8, 24, 30), dtype=np.int32)
    r_mis = rng.integers(0, 6, size=(8, 24, 30), dtype=np.int32)
    wline = (rng.random((24, 30)) > 0.7).astype(np.uint8)
    for beta, wl in ((1.0, None), (1.0, wline), (1.5, wline), (2.25, None)):
        got_v = nav_native.ray_veto(acc_o, r_hit, r_mis, wl, 2.5, beta, 2.0)
        ref_v = ray_veto_py(acc_o, r_hit, r_mis, wl, 2.5, beta, 2.0)
        np.testing.assert_array_equal(got_v, ref_v)

    # 2c. Mapper 增量建图 + 回环混合平移 + 旁路延迟分配不变量
    pts_list = [rng.uniform([-0.2, -3.5, -1.8], [4.5, 3.5, 2.5], size=(900, 3)).astype(np.float32) for _ in range(6)]
    poses = {}
    for k in range(6):
        T = np.eye(4)
        T[0, 3] = k * 0.45
        T[1, 3] = math.sin(k) * 0.2
        poses[k] = T
    shifted = {k: T.copy() for k, T in poses.items()}
    for k in (1, 3, 5):
        shifted[k][0, 3] += 0.30
        shifted[k][1, 3] -= 0.20
    m = nav_mapping.KeyframeGridMapper(cfg)
    for k in range(6):
        m.add_keyframe(k, pts_list[k], poses[k], osc_dist_m=float(k))
    m.rasterize()
    assert all(v is None for v in m._aux_arr.values())
    m.update_poses(shifted)
    ng = m.rasterize()
    assert m._aux_arr["_acc_sb_h2"] is None
    sg_light = m.surface_grid(mean_only=True)
    assert m._aux_arr["_acc_sb_h2"] is None
    # 增量混合平移结果必须与直接按新位姿从头重建逐位一致
    m_fresh = nav_mapping.KeyframeGridMapper(cfg)
    for k in range(6):
        m_fresh.add_keyframe(k, pts_list[k], shifted[k], osc_dist_m=float(k))
    ng_fresh = m_fresh.rasterize()
    np.testing.assert_array_equal(ng.grid, ng_fresh.grid)
    np.testing.assert_allclose(sg_light["mean_h"], m_fresh.surface_grid(mean_only=True)["mean_h"], rtol=0.0, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(m._cut_acc(m.coverage_counts()["near"]), m_fresh._cut_acc(m_fresh.coverage_counts()["near"]), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(m.band_grid(), m_fresh.band_grid(), rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(m.surface_grid(mean_only=False)["sd_h"], m_fresh.surface_grid(mean_only=False)["sd_h"], rtol=0.0, atol=1e-9, equal_nan=True)

    # 3. BowVocabulary.transform Rust 与 NumPy 查表真值逐位一致
    des = rng.integers(0, 256, size=(400, 32), dtype=np.uint8)
    vocab = BowVocabulary(branching=8, depth=2, seed=0).train(des, iters=2)
    np.testing.assert_array_equal(vocab.transform(des), bow_transform_py(vocab, des))

    # 4. _match_mutual（Rust nav_match_mutual_v1）与 OpenCV BFMatcher 双向匹配逐位一致（含重复平局与早退）
    q_des = rng.integers(0, 256, size=(120, 32), dtype=np.uint8)
    t_des = np.vstack([q_des[:40], q_des[:2], rng.integers(0, 256, size=(80, 32), dtype=np.uint8)])
    pairs_all = nav_loop._match_mutual(q_des, t_des, 0.8)
    assert len(pairs_all) >= 35
    pairs_early = nav_loop._match_mutual(q_des, t_des, 0.8, min_matches=100)
    assert len(pairs_early) == 0
    assert len(nav_loop._match_mutual(q_des[:1], t_des, 0.8)) == 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    fwd = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(q_des, t_des, k=2)
           if len(m) == 2 and m[0].distance < 0.8 * m[1].distance}
    rev = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(t_des, q_des, k=2)
           if len(m) == 2 and m[0].distance < 0.8 * m[1].distance}
    ref_pairs = np.array([(q, t) for q, t in fwd.items() if rev.get(t) == q], int).reshape(-1, 2)
    np.testing.assert_array_equal(pairs_all, ref_pairs)

    # 5. needs_height_refresh 按需策略：首图放行、无人查看跳过（含回环）、活跃查看按节流/回环/切入请求刷新
    from neko_anyadance_body.backend import nav_map_snapshot
    dummy_res = {"ng": NavGrid(np.full((10, 10), FREE, np.uint8), GridMeta(0.1, (0.0, 0.0), 1.0))}
    dummy_layers = {"bands": np.zeros((4, 10, 10), np.float64)}
    assert nav_map_snapshot.needs_height_refresh(
        dummy_res, None, now_snap=10.0, view_at=-math.inf, snap_at=-math.inf, loop_updated=False, backlogged=False,
    ) is True
    assert nav_map_snapshot.needs_height_refresh(
        dummy_res, dummy_layers, now_snap=50.0, view_at=-math.inf, snap_at=10.0, loop_updated=True, backlogged=False,
    ) is False
    assert nav_map_snapshot.needs_height_refresh(
        dummy_res, dummy_layers, now_snap=50.0, view_at=48.0, snap_at=49.0, loop_updated=False, backlogged=False,
    ) is False
    assert nav_map_snapshot.needs_height_refresh(
        dummy_res, dummy_layers, now_snap=50.0, view_at=48.0, snap_at=49.0, loop_updated=True, backlogged=False,
    ) is True
    assert nav_map_snapshot.needs_height_refresh(
        dummy_res, dummy_layers, now_snap=50.0, view_at=48.0, snap_at=49.0, loop_updated=False, backlogged=True,
        refresh_requested=True,
    ) is True
    assert nav_map_snapshot.needs_height_refresh(
        dummy_res, dummy_layers, now_snap=50.0, view_at=48.0, snap_at=48.0, loop_updated=False, backlogged=False,
    ) is True


def test_native_artifacts_orphan_branch_and_packaging(tmp_path: Path, monkeypatch):
    import importlib.util
    import sys

    na_path = Path(__file__).resolve().parents[1] / "packaging" / "native_artifacts.py"
    spec = importlib.util.spec_from_file_location("_vrc_native_artifacts", na_path)
    assert spec is not None and spec.loader is not None
    na = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = na
    spec.loader.exec_module(na)

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run(["git", "config", "user.name", "tester"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "tester@example.com"], cwd=repo, check=True)

    # 准备假源码树与两版动态库产物
    nav_src = repo / "native" / "nav" / "src"
    nav_src.mkdir(parents=True)
    (repo / "native" / "nav" / "Cargo.toml").write_text("[package]\nname='vrc_nav'\n", encoding="utf-8")
    (nav_src / "lib.rs").write_text("pub fn v() -> i32 { 1 }\n", encoding="utf-8")
    out_dir = repo / "backend" / "_native"
    out_dir.mkdir(parents=True)
    nav_name = na.CRATES["nav"].lib_filename()
    plat = na.platform_tag()

    def _write_fake_stage(payload: bytes):
        lib_p = out_dir / nav_name
        lib_p.write_bytes(payload)
        manifest = {
            "schema": 1,
            "platform": plat,
            "artifacts": {
                "nav": {
                    "crate": "nav",
                    "file": nav_name,
                    "platform": plat,
                    "bytes": len(payload),
                    "sha256": na.file_sha256(lib_p),
                    "source_sha256": na.crate_source_sha256(repo / "native" / "nav"),
                    "required": True,
                },
            },
        }
        (out_dir / na.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    # 连续两次 publish_orphan：历史深度必须始终为 1（0 父提交，不累计二进制历史）
    _write_fake_stage(b"FAKE-DLL-V1" * 64)
    r1 = na.publish_orphan(repo, build=False, push=False)
    _write_fake_stage(b"FAKE-DLL-V2" * 128)
    r2 = na.publish_orphan(repo, build=False, push=False)
    assert r1["commit"] != r2["commit"]

    rev_count = subprocess.check_output(
        ["git", "rev-list", "--count", na.DEFAULT_BRANCH], cwd=repo, text=True,
    ).strip()
    assert rev_count == "1"
    commit_obj = subprocess.check_output(
        ["git", "cat-file", "-p", na.DEFAULT_BRANCH], cwd=repo, text=True,
    )
    assert "\nparent " not in f"\n{commit_obj}"

    # 清空本地 backend/_native，执行 pull_orphan 恢复并核对字节与哈希
    shutil.rmtree(out_dir)
    pulled = na.pull_orphan(repo, fetch=False)
    assert pulled["files"] == [nav_name]
    assert (out_dir / nav_name).read_bytes() == b"FAKE-DLL-V2" * 128
    st = na.status_native(repo)
    assert st["crates"]["nav"]["staged_matches_manifest"] is True
    assert st["crates"]["nav"]["source_matches_manifest"] is True

    # 模拟无 Rust 环境打包暂存：直接从 backend/_native 拷贝进 stage
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    stage_dir = tmp_path / "stage_native"
    staged = na.ensure_packaged_native(repo, stage_dir)
    assert nav_name in staged["copied"] and na.MANIFEST_NAME in staged["copied"]
    assert (stage_dir / nav_name).read_bytes() == b"FAKE-DLL-V2" * 128

    # pre-push 提醒检查与本地钩子安装
    # 1) 尚未推送到远端跟踪引用 -> 产生提醒
    chk_missing = na.check_push(repo)
    assert chk_missing["ok"] is False and chk_missing["warnings"]
    # 2) 本次推送本身包含 native-bin -> 跳过提醒
    chk_self = na.check_push(repo, pushed_refs=[f"refs/heads/{na.DEFAULT_BRANCH}"])
    assert chk_self["ok"] is True and chk_self["skipped"] is True
    # 3) 模拟远端跟踪引用与当前源码一致 -> 静默无提醒
    subprocess.run(["git", "update-ref", f"refs/remotes/origin/{na.DEFAULT_BRANCH}", r2["commit"]], cwd=repo, check=True)
    chk_synced = na.check_push(repo)
    assert chk_synced["ok"] is True and chk_synced["warnings"] == []
    # 4) 修改 Rust 源码后未重编推送 -> 检测到 nav 源码变更提醒
    (nav_src / "lib.rs").write_text("pub fn v() -> i32 { 2 }\n", encoding="utf-8")
    chk_stale = na.check_push(repo)
    assert chk_stale["ok"] is False and any("nav" in w for w in chk_stale["warnings"])
    # 5) 安装钩子（LF 换行、幂等重装、保护自定义钩子）
    installed = na.install_hook(repo)
    hook_path = Path(installed["hook_path"])
    assert hook_path.is_file()
    raw_hook = hook_path.read_bytes()
    assert b"\r\n" not in raw_hook and na.PRE_PUSH_HOOK_MARKER.encode("utf-8") in raw_hook
    assert na.install_hook(repo)["installed"] is True  # 幂等重装
    hook_path.write_text("#!/bin/sh\necho custom\n", encoding="utf-8", newline="\n")
    with pytest.raises(FileExistsError):
        na.install_hook(repo)
    assert na.install_hook(repo, force=True)["installed"] is True


@requires_rust
def test_rust_string_pull_matches_python_ref_and_p2p_gravity_recovers_planar_yaw_offset():
    """验证 Rust nav_string_pull_v1 与 Python 逐点等价，及重力 2 点 PnP 在共面墙 + 137° 偏航偏置下精确收敛。"""
    rng = np.random.default_rng(20270103)
    g = np.full((90, 110), FREE, np.uint8)
    g[15:75, 40] = 0
    g[45:49, 40] = FREE  # 窄门
    g[30:60, 75] = 0
    g[70:85, 75] = 0
    ng = NavGrid(g, GridMeta(0.1, (0.0, 0.0), 0.755))
    ng.build(0.32)
    cost = ng._cost()
    path = ng._astar((20, 15), (65, 95), cost)
    assert path is not None and len(path) > 20

    # 与原 Python 逻辑逐点对照
    passable = ng._passable()
    clr = ng.clearance
    wide_src = max(0.48, float(ng.radius_m) + 0.24)
    wide_pull = max(0.45, float(ng.radius_m) + 0.20)
    n_pts = len(path)
    first_narrow = [n_pts] * n_pts
    nxt = n_pts
    for idx in range(n_pts - 1, -1, -1):
        if float(clr[path[idx]]) < wide_src:
            nxt = idx
        first_narrow[idx] = nxt
    wide_mask = passable & (clr >= wide_pull)
    ref_out, i = [path[0]], 0
    while i < n_pts - 1:
        j = n_pts - 1
        na_i = first_narrow[i]
        while j > i + 1:
            if ng._line_ok(path[i], path[j], passable=(wide_mask if j < na_i else passable)):
                break
            j -= 1
        ref_out.append(path[j])
        i = j

    got_out = ng._string_pull(path)
    assert got_out == ref_out

    # 重力 2 点 4-DoF PnP：严格共面墙（x=3.5m）+ 30% 外点 + 137° 会话间世界偏航偏置（同时含真实俯仰/滚转）
    from backend.nav_loop import M_OPT, KeyframeFeatures, LoopConfig, relative_pose, rotation_angle_deg

    def _rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)

    def _ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)

    def _rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)

    R_a = _rz(0.35) @ _ry(0.11) @ _rx(-0.07)
    R_b_true = _rz(0.75) @ _ry(-0.08) @ _rx(0.09)
    # 模拟跨会话或重生后世界系 yaw 整体旋转了 137°（重力方向不变）
    R_b_measured = _rz(math.radians(137.0)) @ R_b_true
    R_ab_true = R_a.T @ R_b_true
    t_ab_true = np.array([0.85, -0.55, 0.12], dtype=float)
    eye_y = 0.032
    e = np.array([0.0, eye_y, 0.0])
    R_ba_true = R_ab_true.T
    t_ba_true = -R_ba_true @ t_ab_true
    R_opt = M_OPT.T @ R_ba_true
    t_opt = M_OPT.T @ (t_ba_true - e)

    K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    n_in, n_out = 70, 30
    n_tot = n_in + n_out
    ys = rng.uniform(-1.8, 1.8, size=n_tot)
    zs = rng.uniform(-0.9, 0.9, size=n_tot)
    xs = np.full(n_tot, 3.6, dtype=float)  # 严格共面墙！
    P_a = np.column_stack([xs, ys, zs])
    X_opt = P_a @ R_opt.T + t_opt
    uvw = X_opt @ K.T
    uv = uvw[:, :2] / uvw[:, 2:3]
    # 注入 30% 强外点
    uv[n_in:, 0] = rng.uniform(20.0, 620.0, size=n_out)
    uv[n_in:, 1] = rng.uniform(20.0, 460.0, size=n_out)
    # 生成一对一可区分描述子
    des = rng.integers(0, 256, size=(n_tot, 32), dtype=np.uint8)
    kf_a = KeyframeFeatures(np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8),
                            P_a.astype(np.float32), des, K, (640, 480), eye_y)
    kf_b = KeyframeFeatures(uv.astype(np.float32), des, np.zeros((0, 3), np.float32),
                            np.zeros((0, 32), np.uint8), K, (640, 480), eye_y)
    cfg = LoopConfig(min_inliers=50, reproj_px=2.5, min_coverage=0.12)

    # 1) 重力 2 点求解：即便 R_b_measured 偏了 137° 偏航，仍须精确解出真实 (R_ab_true, t_ab_true)
    rel, why = relative_pose(kf_a, kf_b, cfg, R_map=R_a, R_query=R_b_measured)
    assert why == "ok" and rel is not None
    assert rel["inliers"] == n_in
    assert float(np.linalg.norm(rel["t_ab"] - t_ab_true)) < 1e-4
    assert rotation_angle_deg(rel["R_ab"].T @ R_ab_true) < 1e-3

    # 2) 三参调用（无 R_map/R_query）走 SOLVEPNP_SQPNP 兼容路径同样可用
    rel_sq, why_sq = relative_pose(kf_a, kf_b, cfg)
    assert why_sq == "ok" and rel_sq is not None
    assert float(np.linalg.norm(rel_sq["t_ab"] - t_ab_true)) < 1e-3


def test_frontier_unk_heading_axes_occlusion_and_explore_peek_lifecycle(monkeypatch):
    """验证 _frontier_unk_heading 四象限坐标符号（row0=max_y）与实墙遮挡，以及到点 peek 转向生命周期。"""
    from backend.nav_grid import OCC, UNK
    from backend.nav_mapping import (
        Frontier, KeyframeGridMapper, MapperConfig, NavSession, _frontier_unk_heading,
    )

    meta = GridMeta(resolution_m=0.1, origin_xy_m=(-5.0, -5.0), world_scale=1.0)
    # 1) 四象限校验：分别在 +x / +y / -x / -y 放 UNK 块，其余为 FREE
    for label, target_xy, exp_th in [
        ("+x", (2.0, 0.0), 0.0),
        ("+y", (0.0, 2.0), math.pi / 2.0),
        ("-x", (-2.0, 0.0), math.pi),
        ("-y", (0.0, -2.0), -math.pi / 2.0),
    ]:
        g = np.full((100, 100), FREE, dtype=np.uint8)
        ng = NavGrid(g, meta)
        rc = ng.to_cell(target_xy)
        ng.grid[rc[0] - 8:rc[0] + 9, rc[1] - 8:rc[1] + 9] = UNK
        th = _frontier_unk_heading(ng, (0.0, 0.0))
        assert th is not None, label
        err = abs(NavSession._wrap_rad(th - exp_th))
        assert err < math.radians(15.0), f"{label}: got {math.degrees(th):.1f} deg, exp {math.degrees(exp_th):.1f}"

    # 2) UNK 被实墙 OCC 完全遮挡 -> 返回 None，不误导转向墙面
    g_wall = np.full((100, 100), FREE, dtype=np.uint8)
    ng_w = NavGrid(g_wall, meta)
    rc_u = ng_w.to_cell((0.0, 2.5))
    ng_w.grid[rc_u[0] - 10:rc_u[0] + 10, rc_u[1] - 15:rc_u[1] + 15] = UNK
    rc_w = ng_w.to_cell((0.0, 1.0))
    ng_w.grid[rc_w[0] - 1:rc_w[0] + 2, :] = OCC  # 横贯整行的实墙遮挡上方全部 UNK
    assert _frontier_unk_heading(ng_w, (0.0, 0.0)) is None

    # 3) NavSession 到达前沿时侧身背对可见 UNK (+y) -> 先返回 frontier_peek 原地转向，对正后结束进入 frontier_reached
    g_exp = np.full((200, 200), FREE, dtype=np.uint8)
    meta2 = GridMeta(resolution_m=0.1, origin_xy_m=(-10.0, -10.0), world_scale=1.0)
    ng_exp = NavGrid(g_exp, meta2)
    rc_door = ng_exp.to_cell((2.0, 2.0))  # 到达 (2.0, 0.0) 后可见 UNK 在正北 (+y, +90°)
    ng_exp.grid[rc_door[0] - 12:rc_door[0] + 12, rc_door[1] - 12:rc_door[1] + 12] = UNK

    mapper = KeyframeGridMapper(MapperConfig(world_scale=1.0))
    mapper.add_keyframe(0, np.zeros((1, 3), np.float32), np.eye(4, dtype=float))
    mapper.rasterize = lambda extra=None: NavGrid(ng_exp.grid.copy(), meta2)  # type: ignore[method-assign]

    import backend.nav_mapping as _nm
    now = [50.0]
    sess = NavSession(mapper, radius_m=0.25, clock=lambda: now[0], explore_pause_s=0.0)
    monkeypatch.setattr(_nm, "frontiers", lambda *_a, **_kw: [Frontier((2.0, 0.0), 2.0, 1.0)])
    sess.explore()
    sess.on_map_update({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1})

    # 到达 (1.95, 0.0) 时面朝 +x (0°)，但可见 UNK 在 +y (+90°) -> 触发向左转（turn_rate > 0）的 frontier_peek
    out1 = sess.step({"state": "localized", "xy": (1.95, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert out1["state"] == "turning" and out1["reason"] == "frontier_peek"
    assert out1["forward"] == 0.0 and out1["turn_rate"] > 0.0

    # 转向中途模拟增图刷新（看到房间 -> observed_free_m2 增长），应保持 peek 不丢
    sess._last_observed_free_m2 += 3.0
    now[0] += 0.5
    out2 = sess.step({"state": "localized", "xy": (1.95, 0.0), "theta": math.radians(45.0), "sigma_m": 0.1})
    assert out2["state"] == "turning" and out2["reason"] == "frontier_peek"

    # 对正至 +85°（距目标 < 18°）-> 结束 peek，转入 frontier_reached 且因已增图不进 void_bl
    now[0] += 0.5
    out3 = sess.step({"state": "localized", "xy": (1.95, 0.0), "theta": math.radians(85.0), "sigma_m": 0.1})
    assert out3["state"] == "frontier_reached"
    assert len(sess._void_bl) == 0

    # 4) 超时保护：若朝向冻结不转，超过 FRONTIER_PEEK_MAX_S (2.0s) 必须自动退出进入 frontier_reached
    sess.clear_frontier_blacklist()
    sess.explore()
    sess.on_map_update({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1})
    out_t1 = sess.step({"state": "localized", "xy": (1.95, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert out_t1["reason"] == "frontier_peek"
    now[0] += sess.FRONTIER_PEEK_MAX_S + 0.1
    out_t2 = sess.step({"state": "localized", "xy": (1.95, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert out_t2["state"] == "frontier_reached"
