# -*- coding: utf-8 -*-
"""在线增量 3D 语义 OBB 建图引擎（``backend/nav_semantic.py``）单元测试。"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.nav_grid import FREE, OCC, GridMeta, NavGrid, TerrainClass
from backend.nav_obb import PinholeIntrinsics, _project_lvl_points_to_image
from backend.nav_semantic import IncrementalSemanticMap, SemanticConfig


def _pose(
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> np.ndarray:
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    # pitch_up > 0 令相机 +x 抬向 +z（绕 -y）
    Ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = [x, y, z]
    return T


def _make_scene_pts(
    rng: np.random.Generator,
    *,
    floor_z: float = -1.26,
    box_xyz: tuple[float, float, float, float, float, float] | None = (2.0, 2.4, -0.25, 0.25, -1.0, -0.4),
    n_floor: int = 8000,
    n_wall: int = 8000,
    wall_x: float = 3.0,
) -> np.ndarray:
    floor = np.column_stack([
        rng.uniform(0.6, 3.8, n_floor),
        rng.uniform(-2.2, 2.2, n_floor),
        np.full(n_floor, floor_z) + rng.normal(0.0, 0.01, n_floor),
    ])
    wall = np.column_stack([
        np.full(n_wall, wall_x) + rng.normal(0.0, 0.01, n_wall),
        rng.uniform(-2.5, 2.5, n_wall),
        rng.uniform(floor_z + 0.1, 1.0, n_wall),
    ])
    chunks = [floor, wall]
    if box_xyz is not None:
        x0, x1, y0, y1, z0, z1 = box_xyz
        obj = np.column_stack([
            rng.uniform(x0, x1, 2000),
            rng.uniform(y0, y1, 2000),
            rng.uniform(z0, z1, 2000),
        ])
        chunks.append(obj)
    return np.vstack(chunks).astype(np.float32)


def _bbox_for_pts(pts: np.ndarray, intr: PinholeIntrinsics) -> list[float]:
    uv, ok = _project_lvl_points_to_image(pts, intr)
    u, v = uv[ok, 0], uv[ok, 1]
    return [
        float(u.min()) / intr.width * 1000.0,
        float(v.min()) / intr.height * 1000.0,
        float(u.max()) / intr.width * 1000.0,
        float(v.max()) / intr.height * 1000.0,
    ]


def test_gates_in_flight_rollback_refresh_tear_and_ttl() -> None:
    rng = np.random.default_rng(1)
    intr = PinholeIntrinsics(1080, 606, 303.75, 303.75, 540.0, 303.0)
    cfg = SemanticConfig(
        world_scale=1.0,
        default_eye_height_m=1.26,
        min_points_for_vlm=2000,
        min_dist_world_m=1.2,
        min_yaw_deg=35.0,
        revisit_ttl_s=100.0,
        max_revisits_per_min=1.0,
    )
    sm = IncrementalSemanticMap(cfg, session_id="s1")
    pts_ok = _make_scene_pts(rng)
    pts_torn = _make_scene_pts(rng, floor_z=-0.50)

    # 1) refresh 与撕裂帧必拦
    assert sm.try_reserve_keyframe(0, pts_ok, _pose(), refresh=True, now_s=1.0) is None
    assert sm.try_reserve_keyframe(1, pts_torn, _pose(), now_s=1.5) is None
    assert sm.status()["skip_counts"]["refresh"] == 1
    assert sm.status()["skip_counts"]["stereo_tear"] == 1

    # 2) 首帧通过，立刻写入 in-flight；邻近 kf=3 被 in_flight 拦下
    tk2 = sm.try_reserve_keyframe(2, pts_ok, _pose(0.0, 0.0, yaw_deg=0.0), now_s=2.0)
    assert tk2 is not None
    assert sm.status()["tickets_in_flight"] == 1
    assert sm.try_reserve_keyframe(3, pts_ok, _pose(0.2, 0.1, yaw_deg=5.0), now_s=3.0) is None
    assert sm.status()["skip_counts"]["in_flight_nearby"] == 1

    # 3) 超时回滚后 kf=3 可以立刻重新占位
    sm.release_ticket(tk2)
    assert sm.status()["tickets_in_flight"] == 0
    tk3 = sm.try_reserve_keyframe(3, pts_ok, _pose(0.2, 0.1, yaw_deg=5.0), now_s=4.0)
    assert tk3 is not None
    sm.commit_vlm_result(tk3, [], pts_ok, intr, now_s=10.0)

    # 4) TTL 未到期（t=50）被 pose_covered 拦截；到期后（t=120）放行 1 次，同一分钟内第 2 次被限速
    assert sm.try_reserve_keyframe(4, pts_ok, _pose(0.25, 0.1, yaw_deg=4.0), now_s=50.0) is None
    tk5 = sm.try_reserve_keyframe(5, pts_ok, _pose(0.25, 0.1, yaw_deg=4.0), now_s=120.0)
    assert tk5 is not None and tk5.is_revisit is True
    sm.commit_vlm_result(tk5, [], pts_ok, intr, now_s=121.0)
    assert sm.try_reserve_keyframe(6, pts_ok, _pose(0.25, 0.1, yaw_deg=4.0), now_s=230.0) is not None  # 下一个分钟窗口
    # 再在同分钟内请求（使用更近邻但未满 60s）
    assert sm.try_reserve_keyframe(7, pts_ok, _pose(0.25, 0.1, yaw_deg=4.0), now_s=235.0) is None


def test_frustum_novelty_distinguishes_same_face_vs_opposite_face() -> None:
    rng = np.random.default_rng(2)
    cfg = SemanticConfig(
        world_scale=1.0, max_range_world_m=5.0, min_points_for_vlm=2000,
        min_dist_world_m=0.8, min_yaw_deg=25.0, min_novel_ratio=0.35, revisit_ttl_s=None,
    )
    sm = IncrementalSemanticMap(cfg)
    # 一堵在 x=3.0m 的薄墙（y ∈ [-1.5, 1.5]）
    wall_pts = _make_scene_pts(rng, wall_x=3.0, box_xyz=None, n_wall=6000)
    tk0 = sm.try_reserve_keyframe(0, wall_pts, _pose(0.0, 0.0, yaw_deg=0.0), now_s=1.0)
    assert tk0 is not None
    # 后退 1.0m（已超 min_dist=0.8m）仍看同一面墙（同一方向桶 dir_bin=0）→ 视锥新颖度低，被 frustum_covered 拦下
    wall_far = _make_scene_pts(rng, wall_x=4.0, box_xyz=None, n_wall=6000)
    tk_same = sm.try_reserve_keyframe(1, wall_far, _pose(-1.0, 0.0, yaw_deg=0.0), now_s=2.0)
    assert tk_same is None
    assert sm.status()["skip_counts"].get("frustum_covered", 0) >= 1

    # 绕到墙背面 x=6.0m、朝向 180° 看同一堵墙的背面（dir_bin 相反）→ 100% 新视野，放行！
    tk_back = sm.try_reserve_keyframe(2, wall_pts, _pose(6.0, 0.0, yaw_deg=180.0), now_s=3.0)
    assert tk_back is not None and tk_back.novel_ratio >= 0.9


def test_session_reset_drops_stale_commit() -> None:
    rng = np.random.default_rng(3)
    intr = PinholeIntrinsics(1080, 606, 303.75, 303.75, 540.0, 303.0)
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, min_points_for_vlm=1000), session_id="old")
    pts = _make_scene_pts(rng)
    tk = sm.try_reserve_keyframe(0, pts, _pose(), now_s=1.0)
    assert tk is not None
    sm.reset_session("new")
    res = sm.commit_vlm_result(tk, [{"label": "stool", "category": "furniture", "bbox_2d": [400, 400, 600, 700]}], pts, intr, now_s=26.0)
    assert res["accepted"] is False and res["reason"] == "stale_session"
    assert sm.status()["entities"] == 0 and sm.status()["stale_commits"] == 1


def test_loop_closure_snapback_stable_eid_topk_carve_saveload_and_hazards(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    intr = PinholeIntrinsics(1080, 606, 303.75, 303.75, 540.0, 303.0)
    cfg = SemanticConfig(
        world_scale=1.0,
        min_points_for_vlm=1000,
        max_obs_per_entity=3,
        revisit_ttl_s=None,
        carve_grace_s=10.0,
        carve_grace_kfs=5,
        carve_miss_threshold=2,
        carve_clear_margin_m=0.45,
    )
    sm = IncrementalSemanticMap(cfg, session_id="s_loop")

    # 1) kf=0 看到木凳在地图 (2.2, 0.0)；kf=50 因 +2.6m 漂移看到同一木凳在 (4.8, 0.0) → 暂时分裂成 2 个实体
    stool_box = (2.0, 2.4, -0.20, 0.20, -1.0, -0.45)
    pts = _make_scene_pts(rng, box_xyz=stool_box)
    stool_pts = np.column_stack([rng.uniform(2.0, 2.4, 200), rng.uniform(-0.2, 0.2, 200), rng.uniform(-1.0, -0.45, 200)]).astype(np.float32)
    b_stool = _bbox_for_pts(stool_pts, intr)
    lms = [{"label": "wooden stool", "category": "furniture", "bbox_2d": b_stool}]

    tk0 = sm.try_reserve_keyframe(0, pts, _pose(0.0, 0.0), now_s=1.0, skip_novelty_gate=True)
    assert tk0 is not None
    sm.commit_vlm_result(tk0, lms, pts, intr, now_s=2.0)

    tk50 = sm.try_reserve_keyframe(50, pts, _pose(2.6, 0.0), now_s=10.0, skip_novelty_gate=True)
    assert tk50 is not None
    sm.commit_vlm_result(tk50, lms, pts, intr, now_s=11.0)
    assert len(sm.list_landmarks()) == 2
    old_eids = [e["entity_id"] for e in sm.list_landmarks()]

    # 触发回环：把 kf=50 拉回 (0.0, 0.0) → 自动合回 1 个实体，两个旧 ID 均可 resolve，且尺寸不拉胖
    upd = sm.update_poses({0: _pose(0.0, 0.0), 50: _pose(0.0, 0.0)})
    assert upd["rebuilt"] is True
    ents = sm.list_landmarks()
    assert len(ents) == 1
    surv = ents[0]["entity_id"]
    assert ents[0]["size_lwh"][0] == pytest.approx(0.40, abs=0.06)
    for oe in old_eids:
        assert sm.resolve_entity_id(oe) == surv

    # 2) Top-K=3 剪枝：再灌 3 个视角观测，总观测数严格封顶 <= 3
    for idx, kf in enumerate((60, 70, 80), 1):
        tk = sm.try_reserve_keyframe(kf, pts, _pose(1.5 * idx, 0.0), now_s=20.0 + idx, skip_novelty_gate=True)
        assert tk is not None
        sm.commit_vlm_result(tk, lms, pts, intr, now_s=20.5 + idx)
    sm.update_poses({k: _pose(0.0, 0.0) for k in (0, 50, 60, 70, 80)}, force_rebuild=True)
    assert sm.status()["observations"] <= 3 and sm.status()["obs_evicted_topk"] >= 2

    # 3) save/load 无损往返 + 别名保留
    p = tmp_path / "sem.json"
    sm.save(p)
    sm2 = IncrementalSemanticMap.load(p, cfg)
    assert len(sm2.list_landmarks()) == 1
    assert sm2.list_landmarks()[0]["entity_id"] == surv
    for oe in old_eids:
        assert sm2.resolve_entity_id(oe) == surv

    # 4) 动态小道具射线穿透清理：加入一个桌上瓶子（prop），用拿走瓶子的空场景连续扫 2 帧 → 瓶子被移除，家具木凳绝不被删
    bottle_box = (1.6, 1.8, -0.1, 0.1, -0.7, -0.45)
    pts_b = _make_scene_pts(rng, box_xyz=bottle_box, wall_x=3.2)
    b_pts = np.column_stack([rng.uniform(1.6, 1.8, 100), rng.uniform(-0.1, 0.1, 100), rng.uniform(-0.7, -0.45, 100)]).astype(np.float32)
    tk_b = sm2.try_reserve_keyframe(100, pts_b, _pose(0.0, 0.0, yaw_deg=90.0), now_s=50.0, skip_novelty_gate=True)
    assert tk_b is not None
    sm2.commit_vlm_result(tk_b, [{"label": "green bottle", "category": "prop", "bbox_2d": _bbox_for_pts(b_pts, intr)}], pts_b, intr, now_s=51.0)
    assert len(sm2.query_landmark("green bottle")) == 1

    pts_empty = _make_scene_pts(rng, box_xyz=None, wall_x=3.2)
    assert sm2.carve_free_space(120, pts_empty, _pose(0.0, 0.0, yaw_deg=90.0), intr, now_s=80.0) == 0  # 第 1 次未达阈值 2
    assert sm2.carve_free_space(121, pts_empty, _pose(0.0, 0.0, yaw_deg=90.0), intr, now_s=80.2) == 0  # 紧邻帧不重复计数
    # 中途重新看到瓶子（HIT）应清零 miss 计数
    assert sm2.carve_free_space(132, pts_b, _pose(0.0, 0.0, yaw_deg=90.0), intr, now_s=81.0) == 0
    assert sm2.carve_free_space(145, pts_empty, _pose(0.0, 0.0, yaw_deg=90.0), intr, now_s=82.0) == 0  # 清零后的第 1 次
    assert sm2.carve_free_space(160, pts_empty, _pose(0.0, 0.0, yaw_deg=90.0), intr, now_s=83.0) == 1  # 第 2 次移除
    assert len(sm2.query_landmark("green bottle")) == 0
    # 拿空画面扫家具木凳 3 次也不应删除
    for fk in (130, 131, 132):
        assert sm2.carve_free_space(fk, pts_empty, _pose(0.0, 0.0), intr, now_s=90.0) == 0
    assert len(sm2.query_landmark("wooden stool")) == 1

    # 5) stamp_hard_hazards：蓝池刷 OCC + PIT，草坪软地面不刷
    tk_h = sm2.try_reserve_keyframe(150, pts_empty, _pose(0.0, 0.0, yaw_deg=-90.0), now_s=100.0, skip_novelty_gate=True)
    assert tk_h is not None
    sm2.commit_vlm_result(
        tk_h,
        [
            {"label": "glowing blue pool", "category": "hazard_zone", "bbox_2d": [150, 720, 450, 960]},
            {"label": "indoor grass patch", "category": "hazard_zone", "bbox_2d": [550, 720, 850, 960]},
        ],
        pts_empty,
        intr,
        now_s=101.0,
    )
    meta = GridMeta(resolution_m=0.1, origin_xy_m=(-5.0, -5.0), world_scale=1.0)
    grid = NavGrid(np.full((100, 100), FREE, dtype=np.uint8), meta)
    grid.terrain_class = np.full((100, 100), int(TerrainClass.FLAT), dtype=np.uint8)
    grid.terrain_conf = np.ones((100, 100), dtype=np.float32)
    from backend.nav_grid import OCC
    # 默认 hazard_min_kfs=2：单帧未证实的蓝池不刷入 NavGrid
    assert sm2.stamp_hard_hazards(grid) == 0
    # 平地蓝池（无 >=0.35 m 实测落差）：即使 into_grid=True 也绝不写硬墙 OCC，只写软代价 WATER
    stamped = sm2.stamp_hard_hazards(grid, into_grid=True, min_kfs=1)
    assert stamped > 0
    assert int(np.count_nonzero(grid.grid == OCC)) == 0
    assert int(np.count_nonzero(grid.terrain_class == int(TerrainClass.WATER))) == stamped
    pool_ents = sm2.query_landmark("pool")
    grass_ents = sm2.query_landmark("grass")
    assert pool_ents and pool_ents[0]["blocks_nav"] is True
    assert grass_ents and grass_ents[0]["blocks_nav"] is False
    # 仅当实测 3D 落差 <= -0.35 m 且 into_grid=True 时才写硬墙 OCC
    pe = sm2._entities[pool_ents[0]["entity_id"]]
    orig_h = pe.min_height_m
    pe.min_height_m = -0.60
    grid_deep = NavGrid(np.full((100, 100), FREE, dtype=np.uint8), meta)
    assert sm2.stamp_hard_hazards(grid_deep, into_grid=False, min_kfs=1) > 0
    assert int(np.count_nonzero(grid_deep.grid == OCC)) == 0
    assert sm2.stamp_hard_hazards(grid_deep, into_grid=True, min_kfs=1) > 0
    assert int(np.count_nonzero(grid_deep.grid == OCC)) > 0
    pe.min_height_m = orig_h
    # 身体踩过一票否决：walked 经过蓝池中心后永久撤销 blocks_nav，且 save/load 保留
    cx_p, cy_p = pe.center_map_world[0], pe.center_map_world[1]
    grid_w = NavGrid(np.full((100, 100), FREE, dtype=np.uint8), meta)
    assert sm2.stamp_hard_hazards(grid_w, into_grid=True, min_kfs=1, walked=[np.array([[cx_p, cy_p], [cx_p + 0.1, cy_p]])]) == 0
    assert int(np.count_nonzero(grid_w.grid == OCC)) == 0
    assert pe.blocks_nav is False and pe.hazard_level == "soft"
    sp_w = tmp_path / "walked_veto.json"
    sm2.save(sp_w)
    sm3 = IncrementalSemanticMap.load(sp_w)
    assert sm3._entities[pe.entity_id].blocks_nav is False and sm3.status()["hard_hazards"] == 0


def test_semantic_vlm_worker_config_and_online_navigator_wiring(tmp_path: Path) -> None:
    from dataclasses import fields
    import time
    import config as plugin_cfg
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator
    from backend.nav_semantic_vlm import SemanticVlmWorker, encode_rgb_jpeg_data_url, is_dark_frame
    import base64
    import cv2

    # 1) config.NAVMESH_SEMANTIC_KEYS 与 SemanticConfig 字段/类型逐项一致，且默认关闭
    assert SemanticConfig().enabled is False
    names = {f.name for f in fields(SemanticConfig)}
    for k, (kind, _lo, _hi) in plugin_cfg.NAVMESH_SEMANTIC_KEYS.items():
        assert k in names, k
        assert isinstance(getattr(SemanticConfig(), k), kind), k
    assert "world_scale" not in plugin_cfg.NAVMESH_SEMANTIC_KEYS
    assert plugin_cfg.NAVMESH_SEMANTIC_KEYS["max_in_flight"][2] <= 10
    nav_cfg = plugin_cfg.PluginConfig.from_mapping(
        {"navmesh": {"world_scale": 0.9, "semantic": {"enabled": True, "max_in_flight": 4, "revisit_ttl_s": 0.0}}}
    ).navmesh
    oc = OnlineNavConfig.from_plugin(nav_cfg)
    assert oc.semantic.enabled is True and oc.semantic.max_in_flight == 4 and oc.semantic.world_scale == 0.9

    # 2) RGB -> BGR JPEG 编码颜色校验（纯红 RGB=[255,0,0] 解码回 BGR 应 R >> B）+ 暗帧拦截
    red_rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    red_rgb[:, :, 0] = 250
    url = encode_rgb_jpeg_data_url(red_rgb, size_wh=(80, 60), quality=95)
    raw = base64.b64decode(url.split(",", 1)[1])
    dec_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert dec_bgr is not None and float(dec_bgr[:, :, 2].mean()) > 220.0 and float(dec_bgr[:, :, 0].mean()) < 30.0
    assert is_dark_frame(np.zeros((64, 64, 3), dtype=np.uint8)) is True
    assert is_dark_frame(red_rgb) is False

    # 3) Worker 并发硬上限 <= 10 + 异常脱敏 + release_ticket 回滚
    rng = np.random.default_rng(7)
    intr = PinholeIntrinsics(160, 120, 80.0, 80.0, 80.0, 60.0)
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, min_points_for_vlm=500, min_cov_voxels=2), session_id="w1")
    pts = _make_scene_pts(rng, n_floor=1500, n_wall=1500)
    tk = sm.try_reserve_keyframe(0, pts, _pose(), now_s=1.0)
    assert tk is not None
    secret = "sk-secret-do-not-leak-999"

    def _boom(_img: np.ndarray, **_kw: object) -> tuple[str, list[dict[str, object]], dict[str, object]]:
        raise RuntimeError(f"auth failed for {secret}")

    w = SemanticVlmWorker(api_key=secret, max_workers=99, dim_far=False, vlm_fn=_boom)
    assert w.status()["max_workers"] == 10
    assert w.submit(tk, red_rgb, pts, intr, sm) is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and w.status()["calls_err"] == 0:
        time.sleep(0.02)
    wst = w.status()
    assert wst["calls_err"] == 1 and secret not in str(wst["last_error"])
    assert sm.status()["tickets_in_flight"] == 0 and sm.status()["released_tickets"] == 1
    w.shutdown(wait=True)

    # 4) OnlineNavigator 最小离线接线：_begin_semantic -> _commit_keyframe -> VLM 回调 -> goto_landmark -> save -> close_session 保留只读
    class _FakeSensors:
        fx = 303.75
        cx = 540.0
        cy = 303.0
        baseline_m = 0.126
        size = (1080, 606)

        def info(self) -> dict[str, object]:
            return {"size": [1080, 606], "fx": self.fx, "cx": self.cx, "cy": self.cy, "baseline_m": self.baseline_m}

        def open(self) -> dict[str, object]:
            return self.info()

        def hmd_rotation(self) -> np.ndarray | None:
            return None

        def read_stereo(self) -> None:
            return None

        def read_stereo_rgb(self) -> None:
            return None

        def close(self) -> None:
            pass

    stool_box = (2.0, 2.4, -0.20, 0.20, -1.0, -0.45)
    pts_full = _make_scene_pts(rng, box_xyz=stool_box, n_floor=3000, n_wall=3000)
    stool_pts = np.column_stack([rng.uniform(2.0, 2.4, 200), rng.uniform(-0.2, 0.2, 200), rng.uniform(-1.0, -0.45, 200)]).astype(np.float32)
    intr_full = PinholeIntrinsics(1080, 606, 303.75, 303.75, 540.0, 303.0)
    b_stool = _bbox_for_pts(stool_pts, intr_full)
    calls: list[int] = []

    def _mock_vlm(_img: np.ndarray, **_kw: object) -> tuple[str, list[dict[str, object]], dict[str, object]]:
        calls.append(1)
        return (
            "a wooden stool in front of a wall",
            [{"label": "wooden stool", "category": "furniture", "navigable": True, "bbox_2d": b_stool}],
            {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 500}},
        )

    cfg_on = OnlineNavConfig(
        world_scale=1.0,
        stereo_backend="sgbm",
        decoupled=False,
        semantic=SemanticConfig(enabled=False, world_scale=1.0, min_points_for_vlm=1000, revisit_ttl_s=0.0),
    )
    nav = OnlineNavigator(
        motion_history=lambda: (),
        send_move=lambda _f, _ms: None,
        send_turn=lambda _d: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: "manual_disarmed",
        sensors_factory=_FakeSensors,
        cfg=cfg_on,
        record_root=tmp_path / "recs",
        semantic_vlm_fn=_mock_vlm,
    )
    try:
        st0 = nav.start(record=True, semantic=True)
        assert st0["semantic"]["active"] is True
        bright_rgb = np.full((606, 1080, 3), 120, dtype=np.uint8)
        nav._commit_keyframe(
            0, pts_full, _pose(0.0, 0.0, yaw_deg=0.0), None, nav._clock(), "new", None,
            bright_rgb, (bright_rgb, bright_rgb), (bright_rgb[:, :, 0], bright_rgb[:, :, 0]),
            intr=(303.75, 540.0, 303.0, 1080, 606), yaw_rate_dps=0.0,
        )
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and nav.semantic_status()["entities"] < 1:
            time.sleep(0.05)
        st1 = nav.semantic_status()
        assert st1["entities"] == 1 and len(calls) == 1
        assert st1["vlm"]["cost_rmb"] > 0.0
        lms = nav.semantic_landmarks(query="stool")
        assert lms["available"] is True and len(lms["entities"]) == 1
        eid = lms["entities"][0]["entity_id"]
        go = nav.goto_landmark(entity_id=eid)
        assert go["ok"] is True and go["landmark"]["best_kf_id"] == 0
        # 确认默认语义关闭时不会触发
        st_stop = nav.stop()
        assert st_stop["semantic"]["active"] is False and st_stop["semantic"]["entities"] == 1
        saved_p = Path(st_stop["semantic"]["saved_path"])
        assert saved_p.is_file() and saved_p.name == "semantic_obbs.json"
    finally:
        if nav.running:
            nav.stop()


def test_local_clearance_and_live_regression_filters() -> None:
    from backend.nav_obb import classify_hazard_level, classify_obb_mode, is_overhead_label
    from neko_anyadance_body.backend.nav_online import local_clearance

    # 1) 假暗地板误判与高空标签
    assert classify_obb_mode("dark floor zone", "hazard_zone", navigable=False) == "skip_floor"
    assert classify_obb_mode("recessed floor zone", "hazard_zone", navigable=False) == "skip_floor"
    assert classify_hazard_level("dark floor zone", "hazard_zone") == ("soft", False)
    assert is_overhead_label("hanging icicle decorations") is True
    assert is_overhead_label("string lights") is True

    # 2) local_clearance：右侧 1.1 m 有墙、左侧与正前方空旷 -> dr << dl 且 dr << dc
    rng = np.random.default_rng(11)
    right_wall = np.column_stack([
        rng.uniform(1.05, 1.15, 200),
        rng.uniform(-0.85, -0.38, 200),
        rng.uniform(-0.4, 0.5, 200),
    ]).astype(np.float32)
    dc, dl, dr = local_clearance(right_wall, np.eye(3, dtype=np.float32), cam_h=1.26, scale=1.0, ground_tol_m=0.3, top_m=2.0)
    assert 1.0 <= dr <= 1.2 and dl >= 2.7 and dc >= 2.7


def test_mapping_three_fixes_regressions(tmp_path: Path) -> None:
    from dataclasses import replace
    import cv2
    from backend.nav_loop import LoopCloser, LoopConfig
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator, SessionRecorder

    # 1) LoopCloser.add_keyframe(feat=None)（refresh 帧）：保留位姿节点，不匹配也不崩溃
    lc = LoopCloser(LoopConfig(world_scale=0.65))
    assert lc.add_keyframe(0, np.eye(4), 0.0, None) == []
    assert lc.add_keyframe(1, np.eye(4), 0.0, None) == []
    assert np.allclose(lc.pose(1), np.eye(4))
    assert set(lc.poses().keys()) == {0, 1}

    # 2) OnlineNavConfig.__post_init__ 同步 xsession.loop.world_scale
    cfg = OnlineNavConfig(world_scale=0.6474)
    assert cfg.xsession.loop.world_scale == 0.6474
    cfg2 = replace(cfg, world_scale=0.512)
    assert cfg2.xsession.loop.world_scale == 0.512

    # 3) _is_airborne 时间窗（Grounded=False 3s、|vy|>0.5 0.35s、容忍 0.5s 亚拍偏移）
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda *a: None, send_turn=lambda *a: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "off", cfg=cfg,
    )
    assert nav._is_airborne(100.0) is False
    nav._vert_grounded, nav._vert_grounded_at = False, 100.002  # 亚拍略超前
    assert nav._is_airborne(100.0) is True
    assert nav._is_airborne(102.5) is True
    assert nav._is_airborne(103.5) is False  # 超 3.0s 失效防永久锁死
    nav._vert_grounded, nav._vert_grounded_at = True, 104.0
    nav._vert_vy, nav._vert_vy_at = -1.2, 104.0
    assert nav._is_airborne(104.2) is True
    assert nav._is_airborne(104.5) is False

    # 4) SessionRecorder.keyframe copy_images 开关（默认拷贝、False 直接转交且仍写 PNG）
    rdir = tmp_path / "rec"
    rec = SessionRecorder(rdir, max_bytes=10e6, meta={}, images=True)
    try:
        img_l = np.full((16, 16, 3), 123, dtype=np.uint8)
        img_r = np.full((16, 16, 3), 45, dtype=np.uint8)
        pts = np.zeros((10, 3), dtype=np.float32)
        queued: list[Any] = []
        orig_put = rec._q.put
        rec._q.put = lambda item: (queued.append(item), orig_put(item))
        rec.keyframe(0, pts, np.eye(4), np.eye(4), 0.0, None, images=(img_l, img_r), copy_images=False)
        rec.keyframe(1, pts, np.eye(4), np.eye(4), 0.0, None, images=(img_l, img_r), copy_images=True)
        assert queued[0][2][0] is img_l and queued[1][2][0] is not img_l
    finally:
        rec.close(None)
    p0 = rdir / "kf_img" / "000000_L.png"
    assert p0.is_file() and int(cv2.imread(str(p0), cv2.IMREAD_UNCHANGED)[0, 0, 0]) == 123


def test_audit_bugfixes_align_landmark_and_loop_off() -> None:
    import threading
    import time
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    turns: list[float] = []
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda *a: None, send_turn=turns.append,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False, control_hz=10.0),
    )
    assert nav.loops is None
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]

    # 1) goto 到达后 mode=="idle" + _last_step["state"]=="arrived" -> 触发 align_landmark 转向
    nav.session.mode = "idle"
    nav._last_step = {"state": "arrived", "reason": "ok", "forward": 0.0, "turn_rate": 0.0}
    nav._active_landmark = {"label": "sofa", "state": "approaching", "entity_xy_world": [0.0, 2.0], "view_yaw_deg": 90.0}
    nav._control_tick(1.0)
    assert len(turns) == 1 and turns[0] > 0.0
    assert nav._last_step["state"] == "align_landmark"

    # 2) 已在 ±12° 内 -> state 转为 arrived
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": np.deg2rad(85.0), "sigma_m": 0.2}  # type: ignore[method-assign]
    nav._control_tick(1.1)
    assert nav._active_landmark["state"] == "arrived"

    # 3) 非 arrived 回到 idle（如 goal_anchor_lost）-> 标为 aborted，不乱转
    turns.clear()
    nav._last_step = {"state": "following", "reason": "ok", "forward": 0.5, "turn_rate": 0.0}
    nav._active_landmark = {"label": "sofa", "state": "approaching", "entity_xy_world": [0.0, 2.0], "view_yaw_deg": 90.0}
    nav._control_tick(1.2)
    assert turns == [] and nav._active_landmark["state"] == "aborted"

    # 4) _end_semantic 等待 _semantic_reproj_thread 结束
    done = threading.Event()
    th = threading.Thread(target=lambda: (time.sleep(0.05), done.set()), daemon=True)
    th.start()
    nav._semantic_reproj_thread = th
    nav._semantic_last_hazards = (("ent_1",),)
    nav._end_semantic()
    assert done.is_set() and nav._semantic_reproj_thread is None and nav._semantic_last_hazards is None


def _control_tick_with_pose(nav, tick: float) -> None:
    """离线模拟运行态和位姿采样，让最终安全复查与规划使用同一时钟。"""
    nav._has_alive_threads = lambda: True
    nav._clock = lambda: tick
    nav._pose_at = tick
    nav._control_tick(tick)


def test_temp_block_self_clear_stall_reset_and_avoid_hysteresis() -> None:
    from backend.nav_grid import FREE, NavGrid
    from backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    # 1) 走入临时黑块（及其膨胀圈）时自动删块，不自锁
    now = [0.0]
    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    sess = NavSession(m, radius_m=0.32, clock=lambda: now[0])
    sess._blocks = [(1.0, 0.0, 30.0), (5.0, 0.0, 30.0)]
    from backend.nav_grid import GridMeta
    ng = NavGrid(np.full((80, 80), FREE, dtype=np.uint8), GridMeta(resolution_m=0.1, origin_xy_m=(-1.0, -1.0), world_scale=1.0))
    sess._stamp_blocks(ng, here=(1.2, 0.1))
    assert len(sess._blocks) == 1 and sess._blocks[0][0] == 5.0

    # 2) _intent() 清空临时黑块并重置 _scan_budget 与 _block_marked_for
    sess._scan_budget = 0
    sess._block_marked_for = ("stopped", "local_obstacle")
    sess._stuck_key = ("stopped", "local_obstacle")
    sess.goto((2.0, 0.0))
    assert sess._scan_budget == sess.STALL_SCAN_TURNS
    assert sess._block_marked_for is None and sess._stuck_key is None and sess._blocks == []

    # 3) wait_map / blocked 额度用尽时不再往空地上拍假黑块
    sess._last_xy, sess._last_fwd = (0.0, 0.0), (1.0, 0.0)
    sess._scan_budget = 0
    sess._stuck_key, sess._stuck_since = ("blocked", "no_path"), 0.0
    now[0] = sess.STALL_S + 1.0
    sess._stall_scan({"state": "localized", "xy": (0.0, 0.0)}, "blocked", "no_path", {"forward": 0.0, "turn_rate": 0.0})
    assert sess._blocks == []

    # 4) 近距障碍滞回 + 刹停自动转向空旷侧 + 窄通道限速居中
    moves: list[tuple[float, int]] = []
    turns: list[float] = []
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda f, ms: moves.append((f, ms)), send_turn=turns.append,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(radius_m=0.32, stop_ahead_m=0.70, local_avoid=True, control_hz=10.0),
    )
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
    nav.session.mode = "goto"
    nav._stereo_at = 1.0
    nav._near = False
    # 4a) 正前方 0.60 m 遇障、左侧 2.4 m 空旷 -> 刹停且立即左转（+）
    nav._clearance = (0.60, 2.40, 0.60)
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0}
        if local_stop else {"state": "following", "forward": 1.0, "turn_rate": 0.0}
    )
    _control_tick_with_pose(nav, 1.0)
    assert nav._avoid_stopped is True and moves == [] and len(turns) == 1 and turns[0] > 0.0
    # 4b) 仅退出到 0.78 m（< 0.70 + 0.20 滞回带）仍保持停止，不抖动
    turns.clear()
    nav._clearance = (0.78, 2.40, 0.60)
    _control_tick_with_pose(nav, 1.1)
    assert nav._avoid_stopped is True and moves == []
    # 4b2) U 型角落里 dl/dr 突然反转 -> 仍锁死左转（+），绝不中途左右反悔
    turns.clear()
    nav._clearance = (0.60, 0.55, 2.40)
    _control_tick_with_pose(nav, 1.15)
    assert len(turns) == 1 and turns[0] > 0.0
    # 4c) 刚脱困且 PathFollower 要求原地 turning 往回右转 -> 先缓行直行并抑制回转
    turns.clear()
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0}
        if local_stop else {"state": "turning", "forward": 0.0, "turn_rate": -1.5}
    )
    nav._clearance = (1.50, 2.20, 0.90)
    _control_tick_with_pose(nav, 1.2)
    assert nav._avoid_stopped is False and len(moves) == 1 and moves[0][0] >= 0.35 and turns == []
    # 4d) 脱困窗结束后窄道仍限速，前方开阔且侧距未小于 0.62 m 时不偏转。
    moves.clear(); turns.clear()
    nav._stereo_at = 2.5
    nav.session.step = lambda est, local_stop=False: {"state": "following", "forward": 1.0, "turn_rate": 0.0}  # type: ignore[method-assign]
    nav._clearance = (2.50, 0.65, 1.05)
    _control_tick_with_pose(nav, 2.5)
    expected_cap = 0.45 + (1.0 - 0.45) * (1.05 - 0.8) / (1.5 - 0.8)
    assert len(moves) == 1 and math.isclose(moves[0][0], expected_cap, rel_tol=1e-6)
    assert nav._last_step.get("avoid_narrow") is True and turns == []
    nav._clearance = (2.50, 0.62, 1.05)
    _control_tick_with_pose(nav, 2.6)
    assert turns == []
    nav._clearance = (2.50, 0.61, 1.05)
    _control_tick_with_pose(nav, 2.7)
    assert len(turns) == 1 and turns[0] < 0.0
    # 4e) 8 s 内原地连续触发 3 次 stopped -> 进入 10 s 拉锯冷却期，停止 pivot
    nav._reset_avoid()
    nav._est = lambda: {"state": "localized", "xy": (1.0, 1.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0}
        if local_stop else {"state": "following", "forward": 1.0, "turn_rate": 0.0}
    )
    for i in range(3):
        t_s = 10.0 + i * 1.0
        nav._stereo_at = t_s
        nav._clearance = (0.60, 2.40, 0.60)
        _control_tick_with_pose(nav, t_s)
        if i < 2:
            nav._stereo_at = t_s + 0.5
            nav._clearance = (2.00, 2.40, 2.40)
            _control_tick_with_pose(nav, t_s + 0.5)
    assert nav._avoid_osc_cooldown_until > 12.0
    turns.clear()
    nav._stereo_at = 12.1
    nav._clearance = (0.60, 2.40, 0.60)
    _control_tick_with_pose(nav, 12.1)
    assert turns == []


def test_avoidance_smoothness_pivot_gate_turn_weight_and_narrow_ramp() -> None:
    """验证原地转向门控、前方有障碍时的侧向平滑和窄通道线性限速。"""
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    assert OnlineNavConfig().stop_ahead_m == pytest.approx(0.70)

    def _make_nav():
        moves: list[tuple[float, int]] = []
        turns: list[float] = []
        nav = OnlineNavigator(
            motion_history=lambda: [],
            send_move=lambda f, ms: moves.append((f, ms)),
            send_turn=turns.append,
            stop_motion=lambda: None,
            drive_block_reason=lambda: None,
            cfg=OnlineNavConfig(radius_m=0.32, stop_ahead_m=0.70, local_avoid=True, control_hz=10.0),
        )
        nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
        nav.session.mode = "goto"
        nav._near = False
        return nav, moves, turns

    # (a) avoid_pivot 门控：v_cur=1.2 (<1.5) 且 dc=dyn_stop+0.03（滞回带内）触发 pivot 且 forward=0
    nav, moves, turns = _make_nav()
    nav.dr._v = np.array([1.2, 0.0], dtype=float)
    dyn_stop_12 = max(0.70, 0.45 + 0.30 * 1.2)
    nav._avoid_stopped = True
    nav._avoid_pivot_since = 1.0
    nav._avoid_pivot_sign = 1.0
    nav._avoid_pivot_locked = True
    nav._avoid_pivot_used = False
    nav._stereo_at = 1.1
    nav._clearance = (dyn_stop_12 + 0.03, 2.40, 0.60)
    # 即使 step 桩异常返回非零 forward，pivot 分支也必须强制 forward=0（不发 send_move）
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "stopped", "reason": "local_obstacle", "forward": 0.25, "turn_rate": 0.0}
    )
    _control_tick_with_pose(nav, 1.1)
    assert nav._avoid_stopped is True
    assert moves == []
    assert len(turns) == 1 and turns[0] == pytest.approx(45.0 / 10.0)
    assert nav._last_step["avoid_pivot"] == pytest.approx(round(math.radians(45.0), 3))

    # v_cur=1.2 且 dc=dyn_stop+0.10（仍在 0.20 m 滞回带内，但 >= dyn_stop+0.05）-> 不触发 pivot
    nav, moves, turns = _make_nav()
    nav.dr._v = np.array([1.2, 0.0], dtype=float)
    nav._avoid_stopped = True
    nav._avoid_pivot_since = 1.0
    nav._avoid_pivot_sign = 1.0
    nav._avoid_pivot_locked = True
    nav._stereo_at = 1.1
    nav._clearance = (dyn_stop_12 + 0.10, 2.40, 0.60)
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0}
    )
    _control_tick_with_pose(nav, 1.1)
    assert nav._avoid_stopped is True and moves == [] and turns == []

    # v_cur=1.6 (>=1.5) -> 即使 dc=dyn_stop+0.03 也不触发 pivot
    nav, moves, turns = _make_nav()
    nav.dr._v = np.array([1.6, 0.0], dtype=float)
    dyn_stop_16 = max(0.70, 0.45 + 0.30 * 1.6)
    nav._avoid_stopped = True
    nav._avoid_pivot_since = 1.0
    nav._avoid_pivot_sign = 1.0
    nav._avoid_pivot_locked = True
    nav._stereo_at = 1.1
    nav._clearance = (dyn_stop_16 + 0.03, 2.40, 0.60)
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0}
    )
    _control_tick_with_pose(nav, 1.1)
    assert nav._avoid_stopped is True and moves == [] and turns == []

    # stop_ahead_m=0.70 与 0.20 m 释放滞回保持不变
    nav, moves, turns = _make_nav()
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0}
        if local_stop else {"state": "following", "forward": 1.0, "turn_rate": 0.0}
    )
    for t_s, dc, exp_stop in ((1.0, 0.71, False), (1.1, 0.69, True), (1.2, 0.89, True), (1.3, 0.91, False)):
        nav._stereo_at = t_s
        nav._clearance = (dc, 2.40, 2.40)
        _control_tick_with_pose(nav, t_s)
        assert nav._avoid_stopped is exp_stop

    # (b) 前方 2 m 内有障碍时用 0.75 增益，连续两拍按 0.72 / 0.28 平滑。
    nav, moves, turns = _make_nav()
    nav.session.step = lambda est, local_stop=False: {"state": "following", "forward": 1.0, "turn_rate": 0.0}  # type: ignore[method-assign]
    dc, dl, dr = 1.35, 2.00, 1.20
    closeness = (2.0 - dc) / 1.35
    raw_bias = (dl - dr) * closeness
    ema1 = 0.28 * raw_bias
    ema2 = 0.72 * ema1 + 0.28 * raw_bias
    nav._stereo_at = 2.0
    nav._clearance = (dc, dl, dr)
    _control_tick_with_pose(nav, 2.0)
    assert nav._avoid_bias_ema == pytest.approx(ema1)
    assert turns[0] == pytest.approx(math.degrees(ema1 * 0.75) / 10.0)
    nav._stereo_at = 2.1
    _control_tick_with_pose(nav, 2.1)
    assert nav._avoid_bias_ema == pytest.approx(ema2)
    assert turns[1] == pytest.approx(math.degrees(ema2 * 0.75) / 10.0)
    assert nav._last_step["avoid_turn"] == pytest.approx(round(ema2 * 0.75, 3))

    # (c) 窄通道线性限速（1.5 -> 0.8 m 过渡到 0.45），非对称与 NaN 不误限速
    cases = [
        (1.50, 1.50, 1.0, False),
        (2.00, 1.60, 1.0, False),
        (1.15, 1.15, 0.725, True),
        (0.90, 1.15, 0.725, True),
        (0.80, 0.80, 0.45, True),
        (0.50, 0.60, 0.45, True),
        (0.60, 1.80, 1.0, False),
        (1.80, 0.60, 1.0, False),
        (float("nan"), 0.70, 1.0, False),
        (0.70, float("nan"), 1.0, False),
        (float("nan"), float("nan"), 1.0, False),
    ]
    for dl_c, dr_c, exp_fwd, exp_narrow in cases:
        nav, moves, turns = _make_nav()
        nav.session.step = lambda est, local_stop=False: {"state": "following", "forward": 1.0, "turn_rate": 0.0}  # type: ignore[method-assign]
        nav._stereo_at = 3.0
        nav._clearance = (3.0, dl_c, dr_c)
        _control_tick_with_pose(nav, 3.0)
        assert len(moves) == 1 and math.isfinite(moves[0][0])
        assert moves[0][0] == pytest.approx(exp_fwd, rel=1e-6), (dl_c, dr_c, moves[0][0])
        if exp_narrow:
            assert nav._last_step.get("avoid_narrow") is True
        else:
            assert "avoid_narrow" not in nav._last_step

    # 原本速度低于 narrow_cap 时不改写也不打 avoid_narrow 标记
    nav, moves, turns = _make_nav()
    nav.session.step = lambda est, local_stop=False: {"state": "following", "forward": 0.60, "turn_rate": 0.0}  # type: ignore[method-assign]
    nav._stereo_at = 3.0
    nav._clearance = (3.0, 1.15, 1.15)
    _control_tick_with_pose(nav, 3.0)
    assert len(moves) == 1 and moves[0][0] == pytest.approx(0.60)
    assert "avoid_narrow" not in nav._last_step


def test_openvr_frame_timing_rotation_and_read_order() -> None:
    """回归：OpenVRSensors 必须显式填 m_nSize=sizeof(ft)，在 right.copy()+right.flush() 后、map_rgb() 前读
    FrameTiming(0).m_HmdPose；无效/非有限/异常/Map 失败均返回 None 且不残留上一帧旋转。"""
    import ctypes
    from types import SimpleNamespace
    from neko_anyadance_body.backend.nav_online import OpenVRSensors

    class _Mat34(ctypes.Structure):
        _fields_ = [("m", (ctypes.c_float * 4) * 3)]
        def __getitem__(self, idx: int):
            return self.m[idx]

    class _Pose(ctypes.Structure):
        _fields_ = [
            ("mDeviceToAbsoluteTracking", _Mat34),
            ("eTrackingResult", ctypes.c_ulong),
            ("bPoseIsValid", ctypes.c_ubyte),
            ("bDeviceIsConnected", ctypes.c_ubyte),
        ]

    class _FrameTiming(ctypes.Structure):
        _fields_ = [
            ("m_nSize", ctypes.c_ulong),
            ("m_nFrameIndex", ctypes.c_ulong),
            ("m_flSystemTimeInSeconds", ctypes.c_double),
            ("m_HmdPose", _Pose),
        ]

    state = {
        "ok": True,
        "valid": True,
        "connected": True,
        "result": 200,
        "space": 1,
        "idx": 100,
        "ts": 1000.0,
        "mat": np.eye(3, 4, dtype=np.float32),
        "raise": False,
        "sizes": [],
    }
    events: list[str] = []

    def _get_ft(ptr, frames_ago: int) -> bool:
        assert frames_ago == 0
        events.append("getFrameTiming")
        if state["raise"]:
            raise RuntimeError("compositor busy")
        ft = ptr._obj
        state["sizes"].append(int(ft.m_nSize))
        # 模拟 OpenVR 原生契约：未设 m_nSize 直接拒掉
        if int(ft.m_nSize) != ctypes.sizeof(_FrameTiming):
            return False
        ft.m_nFrameIndex = int(state["idx"])
        ft.m_flSystemTimeInSeconds = float(state["ts"])
        ft.m_HmdPose.bDeviceIsConnected = int(bool(state["connected"]))
        ft.m_HmdPose.bPoseIsValid = int(bool(state["valid"]))
        ft.m_HmdPose.eTrackingResult = int(state["result"])
        for i in range(3):
            for j in range(4):
                ft.m_HmdPose.mDeviceToAbsoluteTracking.m[i][j] = float(state["mat"][i, j])
        return bool(state["ok"])

    class _Eye:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.img: np.ndarray | None = np.zeros((4, 4, 3), dtype=np.uint8)
        def copy(self) -> None:
            events.append(f"{self.tag}.copy")
        def flush(self) -> None:
            events.append(f"{self.tag}.flush")
        def map_rgb(self):
            events.append(f"{self.tag}.map")
            return self.img

    now = [10.0]
    s = OpenVRSensors(clock=lambda: now[0])
    s._vr = SimpleNamespace(
        Compositor_FrameTiming=_FrameTiming,
        TrackingUniverseStanding=1,
        TrackingResult_Running_OK=200,
    )
    s._compositor = SimpleNamespace(
        getTrackingSpace=lambda: state["space"],
        function_table=SimpleNamespace(getFrameTiming=_get_ft),
    )
    s._eyes = [_Eye("L"), _Eye("R")]

    # 1) 有效位姿 + 调用顺序：L.copy -> R.copy -> R.flush -> getFrameTiming -> L.map -> R.map
    ang = math.radians(15.0)
    state["mat"] = np.array([
        [math.cos(ang), 0.0, math.sin(ang), 0.0],
        [0.0, 1.0, 0.0, 1.5],
        [-math.sin(ang), 0.0, math.cos(ang), 0.0],
    ], dtype=np.float32)
    pair = s.read_stereo_rgb()
    assert pair is not None
    assert events == ["L.copy", "R.copy", "R.flush", "getFrameTiming", "L.map", "R.map"]
    assert state["sizes"] == [ctypes.sizeof(_FrameTiming)]
    assert s.last_stereo_rotation is not None
    assert np.allclose(s.last_stereo_rotation, state["mat"][:, :3], atol=1e-6)

    # 2) 无效 pose / ok=False / 非有限值 / 异常均返回 None，不复用上一帧
    for mut in (
        {"valid": False},
        {"valid": True, "ok": False},
        {"ok": True, "mat": np.full((3, 4), np.nan, dtype=np.float32)},
        {"mat": np.eye(3, 4, dtype=np.float32), "raise": True},
    ):
        state.update(mut)
        assert s.read_stereo_rgb() is not None
        assert s.last_stereo_rotation is None

    # 3) Map 失败时返回 None 且清空 last_stereo_rotation
    state.update({"raise": False, "ok": True, "valid": True})
    assert s.read_stereo_rgb() is not None and s.last_stereo_rotation is not None
    s._eyes[1].img = None
    assert s.read_stereo_rgb() is None
    assert s.last_stereo_rotation is None


def test_openvr_st9_snapshot_before_downsample_read_order() -> None:
    """ST-9：MirrorEye 暴露 snapshot/downsample 时，两眼先连续 snapshot 再 downsample，
    然后 R.flush -> getFrameTiming -> L.map -> R.map；部分缺失时退回 legacy copy()。"""
    from unittest import mock
    from neko_anyadance_body.backend.nav_online import OpenVRSensors

    events: list[str] = []

    class _SplitEye:
        def __init__(self, tag: str) -> None:
            self.tag = tag
        def snapshot(self) -> None:
            events.append(f"{self.tag}.snapshot")
        def downsample(self) -> None:
            events.append(f"{self.tag}.downsample")
        def copy(self) -> None:
            events.append(f"{self.tag}.copy")
        def flush(self) -> None:
            events.append(f"{self.tag}.flush")
        def map_rgb(self) -> np.ndarray:
            events.append(f"{self.tag}.map")
            return np.zeros((4, 4, 3), dtype=np.uint8)

    class _LegacyEye:
        def __init__(self, tag: str) -> None:
            self.tag = tag
        def copy(self) -> None:
            events.append(f"{self.tag}.copy")
        def flush(self) -> None:
            events.append(f"{self.tag}.flush")
        def map_rgb(self) -> np.ndarray:
            events.append(f"{self.tag}.map")
            return np.zeros((4, 4, 3), dtype=np.uint8)

    rot = np.eye(3, dtype=float)
    s = OpenVRSensors()
    s._eyes = [_SplitEye("L"), _SplitEye("R")]
    with mock.patch.object(s, "_capture_frame_timing_rotation",
                           side_effect=lambda: (events.append("getFrameTiming"), rot)[1]):
        pair = s.read_stereo_rgb()
    assert pair is not None and s.last_stereo_rotation is rot
    assert events == [
        "L.snapshot", "R.snapshot", "L.downsample", "R.downsample",
        "R.flush", "getFrameTiming", "L.map", "R.map",
    ]

    # 单眼缺失拆分接口时退回双目 copy()
    events.clear()
    s._eyes = [_SplitEye("L"), _LegacyEye("R")]
    with mock.patch.object(s, "_capture_frame_timing_rotation",
                           side_effect=lambda: (events.append("getFrameTiming"), None)[1]):
        assert s.read_stereo_rgb() is not None
    assert events == ["L.copy", "R.copy", "R.flush", "getFrameTiming", "L.map", "R.map"]


def test_frame_timing_pose_split_and_fast_turn_loop_gate() -> None:
    """回归：
    1) 感知线程用 FrameTiming 旋转填充双目 job 的 r_img/T_img，同时保留 DeadReckoner 最新 r_ob/T；
    2) |yaw_rate_dps| > kf_defer_dps 或非有限值时，loops.add_keyframe / mem.keyframe / _xs.on_keyframe
       均收到 feat=None，仅 rec 保留原始 feat；正常转速关键帧照常送入。
    """
    import threading
    from types import SimpleNamespace
    from neko_anyadance_body.backend.nav_online import (
        OnlineNavConfig,
        OnlineNavigator,
        hmd_to_base_rotation,
    )

    def _ry(deg: float) -> np.ndarray:
        a = math.radians(deg)
        return np.array([
            [math.cos(a), 0.0, math.sin(a)],
            [0.0, 1.0, 0.0],
            [-math.sin(a), 0.0, math.cos(a)],
        ], dtype=float)

    r_now_hmd = _ry(30.0)
    r_img_hmd = _ry(10.0)
    done_ev = threading.Event()
    nav_holder: list[OnlineNavigator] = []
    t_now = [0.0]

    def _clk() -> float:
        t_now[0] += 0.01
        return t_now[0]

    class _StubSensors:
        fx = 300.0; cx = 16.0; cy = 12.0; baseline_m = 0.126; size = (32, 24)
        def __init__(self) -> None:
            self.last_stereo_rotation: np.ndarray | None = None
            self.calls = 0
        def open(self) -> dict:
            return {"size": [32, 24], "fx": 300.0, "cx": 16.0, "cy": 12.0, "baseline_m": 0.126}
        def hmd_rotation(self) -> np.ndarray:
            return r_now_hmd.copy()
        def read_stereo_rgb(self):
            self.calls += 1
            if self.calls == 1:
                self.last_stereo_rotation = r_img_hmd.copy()
                img = np.zeros((24, 32, 3), dtype=np.uint8)
                return img, img
            done_ev.set()
            if nav_holder:
                nav_holder[0]._stop.set()
            return None
        def read_stereo(self):
            p = self.read_stereo_rgb()
            return None if p is None else (p[0][:, :, 0], p[1][:, :, 0])
        def close(self) -> None:
            pass

    cfg = OnlineNavConfig(decoupled=True, pose_hz=200.0, stereo_period_s=0.005, stereo_prewarm=False,
                          stereo_backend="sgbm")
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda f, ms: None, send_turn=lambda r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=cfg, sensors_factory=_StubSensors, clock=_clk,
    )
    nav_holder.append(nav)
    nav._reset()
    nav._started_at = 0.0
    th = threading.Thread(target=nav._perception_loop, daemon=True)
    th.start()
    assert done_ev.wait(timeout=3.0)
    th.join(timeout=3.0)

    job = nav._stereo_q.get_nowait()
    r_ob_exp = hmd_to_base_rotation(r_now_hmd)
    r_img_exp = hmd_to_base_rotation(r_img_hmd)
    assert nav._pose is not None and np.allclose(nav._pose[:3, :3], r_ob_exp, atol=1e-6)
    assert np.allclose(job[6], r_img_exp, atol=1e-6)
    assert np.allclose(job[12][:3, :3], r_img_exp, atol=1e-6)
    st = nav.status()
    assert st["ft_used"] == 1 and st["ft_fallback"] == 0

    # Part 2: fast_turn gate in _commit_keyframe -> _mapping_loop
    nav2 = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda f, ms: None, send_turn=lambda r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(kf_defer_dps=45.0, stereo_prewarm=False, map_min_interval_s=10.0,
                            world_scale=1.0, kf_still_m=0.1, kf_still_deg=10.0),
    )
    nav2._reset()
    loop_feats: list[tuple[int, object]] = []
    mem_feats: list[tuple[int, object, bool]] = []
    xs_feats: list[tuple[int, object, bool]] = []
    rec_feats: list[tuple[int, object]] = []

    class _FakeLoops:
        def add_keyframe(self, k, T, dist, feat):
            loop_feats.append((k, feat))
            return []
        def pose(self, k):
            return np.eye(4)
        def status(self):
            return {}
        def offset(self):
            return np.zeros(3)

    class _FakeMem:
        cfg = SimpleNamespace(thumb_width=16, pose_flush_s=9999.0)
        def keyframe(self, k, feat, thumb, refresh):
            mem_feats.append((k, feat, bool(refresh)))

    class _FakeXs:
        def on_keyframe(self, k, feat, dist, R_map, refresh):
            xs_feats.append((k, feat, bool(refresh)))
            return []

    class _FakeRec:
        images = False
        img_max_w = 0
        def keyframe(self, k, pts, T, T_map, dist, feat, **kw):
            rec_feats.append((k, feat))
        def line(self, name, payload):
            pass
        def flush(self):
            nav2._stop.set()

    nav2.loops = _FakeLoops()  # type: ignore[assignment]
    nav2._mem = _FakeMem()     # type: ignore[assignment]
    nav2._xs = _FakeXs()       # type: ignore[assignment]
    nav2.recorder = _FakeRec() # type: ignore[assignment]
    nav2._mem_flushed_at = nav2._clock()
    pts = np.zeros((1, 3), dtype=np.float32)
    g = np.zeros((16, 16), dtype=np.uint8)
    f0, f1, f2, f3 = object(), object(), object(), object()
    nav2._commit_keyframe(0, pts, np.eye(4), f0, 1.0, "new", nav2._mem, None, None, (g, g), yaw_rate_dps=20.0)
    nav2._commit_keyframe(1, pts, np.eye(4), f1, 2.0, "new", nav2._mem, None, None, (g, g), yaw_rate_dps=60.0)
    nav2._commit_keyframe(2, pts, np.eye(4), f2, 3.0, "new", nav2._mem, None, None, (g, g), yaw_rate_dps=float("nan"))
    # 相邻位姿在 kf_still_m/kf_still_deg 内，保持 refresh=True；默认 loops 视为上一帧已有特征故传 None
    nav2._commit_keyframe(3, pts, np.eye(4), f3, 4.0, "refresh", nav2._mem, None, None, (g, g), yaw_rate_dps=10.0)
    nav2._mapping_loop()

    assert loop_feats == [(0, f0), (1, None), (2, None), (3, None)]
    assert mem_feats == [(0, f0, False), (1, None, False), (2, None, False), (3, f3, True)]
    assert xs_feats == [(0, f0, False), (1, None, False), (2, None, False), (3, f3, True)]
    assert rec_feats == [(0, f0), (1, f1), (2, f2), (3, f3)]
    assert nav2._kf_refreshed == 1


def test_openvr_frame_timing_guards_and_staleness(monkeypatch: pytest.MonkeyPatch) -> None:
    """FD-1：FrameTiming 追踪系、位姿状态、SO(3)、大纪元偏置、倒退、停滞与 open/close 复位。"""
    import ctypes
    from types import SimpleNamespace
    from neko_anyadance_body.backend import openvr_mirror
    from neko_anyadance_body.backend.nav_online import OpenVRSensors

    class _Mat34(ctypes.Structure):
        _fields_ = [("m", (ctypes.c_float * 4) * 3)]
        def __getitem__(self, idx: int):
            return self.m[idx]

    class _Pose(ctypes.Structure):
        _fields_ = [
            ("mDeviceToAbsoluteTracking", _Mat34),
            ("eTrackingResult", ctypes.c_ulong),
            ("bPoseIsValid", ctypes.c_ubyte),
            ("bDeviceIsConnected", ctypes.c_ubyte),
        ]

    class _FrameTiming(ctypes.Structure):
        _fields_ = [
            ("m_nSize", ctypes.c_ulong),
            ("m_nFrameIndex", ctypes.c_ulong),
            ("m_flSystemTimeInSeconds", ctypes.c_double),
            ("m_HmdPose", _Pose),
        ]

    eye34 = np.eye(3, 4, dtype=np.float32)
    state: dict[str, object] = {
        "ok": True, "connected": True, "valid": True, "result": 200, "space": 1,
        "space_raise": False, "idx": 50, "ts": 694941.0, "mat": eye34.copy(),
    }

    def _get_space() -> int:
        if state["space_raise"]:
            raise RuntimeError("space unavailable")
        return int(state["space"])  # type: ignore[arg-type]

    def _get_ft(ptr, frames_ago: int) -> bool:
        ft = ptr._obj
        if int(ft.m_nSize) != ctypes.sizeof(_FrameTiming):
            return False
        ft.m_nFrameIndex = int(state["idx"])  # type: ignore[arg-type]
        ft.m_flSystemTimeInSeconds = float(state["ts"])  # type: ignore[arg-type]
        ft.m_HmdPose.bDeviceIsConnected = int(bool(state["connected"]))
        ft.m_HmdPose.bPoseIsValid = int(bool(state["valid"]))
        ft.m_HmdPose.eTrackingResult = int(state["result"])  # type: ignore[arg-type]
        mat = state["mat"]
        assert isinstance(mat, np.ndarray)
        for i in range(3):
            for j in range(4):
                ft.m_HmdPose.mDeviceToAbsoluteTracking.m[i][j] = float(mat[i, j])
        return bool(state["ok"])

    fake_vr = SimpleNamespace(
        Compositor_FrameTiming=_FrameTiming,
        TrackingUniverseStanding=1,
        TrackingResult_Running_OK=200,
    )
    fake_comp = SimpleNamespace(
        getTrackingSpace=_get_space,
        function_table=SimpleNamespace(getFrameTiming=_get_ft),
    )
    now = [0.0]
    s = OpenVRSensors(clock=lambda: now[0])
    s._vr = fake_vr
    s._compositor = fake_comp

    # 1) 与 perf_counter 差 +694941 s 的大纪元偏置必须正常通过（严禁跨时钟相减）
    r0 = s._capture_frame_timing_rotation()
    assert r0 is not None and np.allclose(r0, np.eye(3), atol=1e-6)
    base_key = (50, 694941.0)
    assert s._ft_last_key == base_key

    # 2) 脏帧（追踪系、连接/追踪状态、SO(3) 异常、非有限时间戳、倒退）一律拒掉且不覆盖 _ft_last_key
    refl = eye34.copy()
    refl[0, 0] = -1.0
    dirty_cases = [
        {"space": 0, "idx": 999, "ts": 999999.0},
        {"space": 2, "idx": 999, "ts": 999999.0},
        {"space_raise": True, "idx": 999, "ts": 999999.0},
        {"connected": False, "idx": 999, "ts": 999999.0},
        {"result": 101, "idx": 999, "ts": 999999.0},
        {"mat": np.zeros((3, 4), dtype=np.float32), "idx": 999, "ts": 999999.0},
        {"mat": refl, "idx": 999, "ts": 999999.0},
        {"mat": eye34 * 2.0, "idx": 999, "ts": 999999.0},
        {"ts": float("nan"), "idx": 999},
        {"ts": float("inf"), "idx": 999},
        {"ts": float("-inf"), "idx": 999},
        {"idx": 49, "ts": 694942.0},   # 帧号倒退
        {"idx": 51, "ts": 694940.5},   # 时间戳倒退
    ]
    clean_base = dict(state)
    for mut in dirty_cases:
        state.clear()
        state.update(clean_base)
        state.update(mut)
        assert s._capture_frame_timing_rotation() is None, f"should reject {mut}"
        assert s._ft_last_key == base_key, f"dirty frame polluted key: {mut}"

    # 3) (idx, ts) 停滞：<= 0.4 s 通过，> 0.4 s 拒绝，再推进后恢复
    state.clear()
    state.update(clean_base)
    now[0] = 0.25
    assert s._capture_frame_timing_rotation() is not None
    now[0] = 0.4
    assert s._capture_frame_timing_rotation() is not None
    now[0] = 0.401
    assert s._capture_frame_timing_rotation() is None

    state["idx"] = 51
    now[0] = 1.0
    assert s._capture_frame_timing_rotation() is not None
    assert s._ft_last_key == (51, 694941.0)
    assert s._ft_last_advance_at == 1.0
    now[0] = 1.401
    assert s._capture_frame_timing_rotation() is None

    # 4) close() 清空停滞与水位状态，允许重新接受更小的新会话 (idx, ts)
    s.close()
    assert s._ft_last_key is None and s._ft_last_advance_at is None
    s._vr = fake_vr
    s._compositor = fake_comp
    state.update({"idx": 1, "ts": 5.0})
    now[0] = 2.0
    assert s._capture_frame_timing_rotation() is not None
    assert s._ft_last_key == (1, 5.0)

    # 5) open() 同样清空 _ft_last_key / _ft_last_advance_at
    class _StubSys:
        def getEyeToHeadTransform(self, eye: int):
            m = [[0.0] * 4 for _ in range(3)]
            m[0][3] = -0.063 if eye == 0 else 0.063
            return m

    class _StubMirrorEye:
        def __init__(self, comp, dev, ctx, eye, gpu_downscale=None) -> None:
            self.desc = {"Width": 32, "Height": 24}
            self.gpu_size = (32, 24)
        def close(self) -> None:
            pass

    open_vr = SimpleNamespace(
        isHmdPresent=lambda: True,
        isRuntimeInstalled=lambda: True,
        VRApplication_Background=1,
        Eye_Left=0,
        Eye_Right=1,
        k_unMaxTrackedDeviceCount=2,
        TrackedDevicePose_t=_Pose,
        Compositor_FrameTiming=_FrameTiming,
        TrackingUniverseStanding=1,
        TrackingResult_Running_OK=200,
        init=lambda app: _StubSys(),
        VRCompositor=lambda: fake_comp,
        shutdown=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "openvr", open_vr)
    monkeypatch.setattr(openvr_mirror, "create_device", lambda: (None, None))
    monkeypatch.setattr(openvr_mirror, "MirrorEye", _StubMirrorEye)
    monkeypatch.setattr(openvr_mirror, "projection_intrinsics", lambda *a, **kw: (300.0, 300.0, 16.0, 12.0))
    s.open()
    try:
        assert s._ft_last_key is None and s._ft_last_advance_at is None
        state.update({"idx": 0, "ts": 0.5})
        now[0] = 3.0
        assert s._capture_frame_timing_rotation() is not None
    finally:
        s.close()


def test_frame_timing_angle_gate_and_counters() -> None:
    """FD-1：相对 r_ob <= 45° 采用 FrameTiming，> 45° / None / NaN 回退 r_ob，并校验计数暴露。"""
    import threading
    from neko_anyadance_body.backend.nav_online import (
        OnlineNavConfig,
        OnlineNavigator,
        hmd_to_base_rotation,
    )

    def _ry(deg: float) -> np.ndarray:
        a = math.radians(deg)
        return np.array([
            [math.cos(a), 0.0, math.sin(a)],
            [0.0, 1.0, 0.0],
            [-math.sin(a), 0.0, math.cos(a)],
        ], dtype=float)

    r_now_hmd = _ry(30.0)
    r_ob_exp = hmd_to_base_rotation(r_now_hmd)
    cases: list[tuple[np.ndarray | None, bool]] = [
        (_ry(10.0), True),                         # 20° <= 45°
        (_ry(74.0), True),                         # 44° <= 45°
        (_ry(76.0), False),                        # 46° > 45°
        (None, False),                             # None
        (np.full((3, 3), np.nan), False),          # NaN（避免 min/max 吞 NaN）
    ]
    captured: list[tuple[np.ndarray, np.ndarray]] = []
    done_ev = threading.Event()
    nav_holder: list[OnlineNavigator] = []
    t_now = [0.0]

    def _clk() -> float:
        t_now[0] += 0.01
        return t_now[0]

    class _StubSensors:
        fx = 300.0; cx = 16.0; cy = 12.0; baseline_m = 0.126; size = (32, 24)
        def __init__(self) -> None:
            self.last_stereo_rotation: np.ndarray | None = None
            self.idx = 0
        def open(self) -> dict:
            return {"size": [32, 24], "fx": 300.0, "cx": 16.0, "cy": 12.0, "baseline_m": 0.126}
        def hmd_rotation(self) -> np.ndarray:
            return r_now_hmd.copy()
        def _drain(self) -> None:
            if nav_holder:
                while not nav_holder[0]._stereo_q.empty():
                    job = nav_holder[0]._stereo_q.get_nowait()
                    captured.append((job[6].copy(), job[12][:3, :3].copy()))
        def read_stereo_rgb(self):
            self._drain()
            if self.idx < len(cases):
                cand, _ = cases[self.idx]
                self.idx += 1
                self.last_stereo_rotation = None if cand is None else cand.copy()
                img = np.zeros((24, 32, 3), dtype=np.uint8)
                return img, img
            done_ev.set()
            if nav_holder:
                nav_holder[0]._stop.set()
            return None
        def read_stereo(self):
            p = self.read_stereo_rgb()
            return None if p is None else (p[0][:, :, 0], p[1][:, :, 0])
        def close(self) -> None:
            self._drain()

    cfg = OnlineNavConfig(decoupled=True, pose_hz=200.0, stereo_period_s=0.005, stereo_prewarm=False,
                          stereo_backend="sgbm")
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda f, ms: None, send_turn=lambda r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=cfg, sensors_factory=_StubSensors, clock=_clk,
    )
    nav_holder.append(nav)
    nav._reset()
    nav._started_at = 0.0
    th = threading.Thread(target=nav._perception_loop, daemon=True)
    th.start()
    assert done_ev.wait(timeout=3.0)
    th.join(timeout=3.0)
    while not nav._stereo_q.empty():
        job = nav._stereo_q.get_nowait()
        captured.append((job[6].copy(), job[12][:3, :3].copy()))

    assert len(captured) == len(cases)
    for (cand, expect_ft), (r_img, t_rot) in zip(cases, captured):
        exp = hmd_to_base_rotation(cand) if (expect_ft and cand is not None) else r_ob_exp
        assert np.allclose(r_img, exp, atol=1e-6)
        assert np.allclose(t_rot, exp, atol=1e-6)

    st = nav.status()
    assert st["ft_used"] == 2 and st["ft_fallback"] == 3

    tails: list[dict] = []
    class _StubRec:
        keyframes = dropped = bytes = 0
        stopped = None
        images = False
        img_max_w = 0
        def flush(self) -> None: pass
        def close(self, poses) -> None: pass
        def write_meta_tail(self, obj: dict) -> None: tails.append(obj)
        def status(self) -> dict: return {}

    nav.recorder = _StubRec()  # type: ignore[assignment]
    nav._stop_session(0.5)
    assert tails and tails[0]["ft_used"] == 2 and tails[0]["ft_fallback"] == 3

    nav._reset()
    st_reset = nav.status()
    assert st_reset["ft_used"] == 0 and st_reset["ft_fallback"] == 0


def test_openvr_read_stereo_left_none_and_missing_compositor() -> None:
    """FD-7：左眼 map_rgb=None、_compositor/_vr is None 与 read_stereo() 灰度路径。"""
    import ctypes
    from types import SimpleNamespace
    from neko_anyadance_body.backend.nav_online import OpenVRSensors

    class _Mat34(ctypes.Structure):
        _fields_ = [("m", (ctypes.c_float * 4) * 3)]
        def __getitem__(self, idx: int):
            return self.m[idx]

    class _Pose(ctypes.Structure):
        _fields_ = [
            ("mDeviceToAbsoluteTracking", _Mat34),
            ("eTrackingResult", ctypes.c_ulong),
            ("bPoseIsValid", ctypes.c_ubyte),
            ("bDeviceIsConnected", ctypes.c_ubyte),
        ]

    class _FrameTiming(ctypes.Structure):
        _fields_ = [
            ("m_nSize", ctypes.c_ulong),
            ("m_nFrameIndex", ctypes.c_ulong),
            ("m_flSystemTimeInSeconds", ctypes.c_double),
            ("m_HmdPose", _Pose),
        ]

    class _Eye:
        def __init__(self, img: np.ndarray | None) -> None:
            self.img = img
        def copy(self) -> None:
            pass
        def flush(self) -> None:
            pass
        def map_rgb(self):
            return self.img

    def _get_ft(ptr, frames_ago: int) -> bool:
        ft = ptr._obj
        if int(ft.m_nSize) != ctypes.sizeof(_FrameTiming):
            return False
        ft.m_nFrameIndex = 7
        ft.m_flSystemTimeInSeconds = 10.0
        ft.m_HmdPose.bDeviceIsConnected = 1
        ft.m_HmdPose.bPoseIsValid = 1
        ft.m_HmdPose.eTrackingResult = 200
        for i in range(3):
            ft.m_HmdPose.mDeviceToAbsoluteTracking.m[i][i] = 1.0
        return True

    s = OpenVRSensors(clock=lambda: 10.0)
    fake_vr = SimpleNamespace(
        Compositor_FrameTiming=_FrameTiming,
        TrackingUniverseStanding=1,
        TrackingResult_Running_OK=200,
    )
    fake_comp = SimpleNamespace(
        getTrackingSpace=lambda: 1,
        function_table=SimpleNamespace(getFrameTiming=_get_ft),
    )
    s._vr = fake_vr
    s._compositor = fake_comp
    s._eyes = [_Eye(np.full((4, 4, 3), 100, dtype=np.uint8)), _Eye(np.full((4, 4, 3), 200, dtype=np.uint8))]

    # 左眼 map_rgb=None -> 返回 None 且清空 last_stereo_rotation
    assert s.read_stereo_rgb() is not None and s.last_stereo_rotation is not None
    s._eyes[0].img = None
    assert s.read_stereo_rgb() is None
    assert s.last_stereo_rotation is None

    # _compositor is None / _vr is None -> 返回 None，不阻塞读图且不残留旧旋转
    s._eyes[0].img = np.full((4, 4, 3), 100, dtype=np.uint8)
    assert s.read_stereo_rgb() is not None and s.last_stereo_rotation is not None
    s._compositor = None
    assert s._capture_frame_timing_rotation() is None
    assert s.read_stereo_rgb() is not None and s.last_stereo_rotation is None
    s._compositor = fake_comp
    s._vr = None
    assert s._capture_frame_timing_rotation() is None
    s._vr = fake_vr

    # read_stereo() 正常返回双目灰度与旋转；左眼失败返回 None 且清空旋转
    gray_pair = s.read_stereo()
    assert gray_pair is not None
    gl, gr = gray_pair
    assert gl.shape == (4, 4) and gr.shape == (4, 4)
    assert gl.dtype == np.uint8 and gr.dtype == np.uint8
    assert int(gl[0, 0]) == 100 and int(gr[0, 0]) == 200
    assert s.last_stereo_rotation is not None
    s._eyes[0].img = None
    assert s.read_stereo() is None
    assert s.last_stereo_rotation is None


def test_real_openvr_compositor_frame_timing_layout() -> None:
    """FD-7：真实 openvr.Compositor_FrameTiming 结构体大小为 184 字节且关键字段齐备。"""
    import ctypes
    openvr = pytest.importorskip("openvr")

    ft_cls = openvr.Compositor_FrameTiming
    assert ctypes.sizeof(ft_cls) == 184
    field_map = dict(ft_cls._fields_)
    for name in ("m_nSize", "m_nFrameIndex", "m_flSystemTimeInSeconds", "m_HmdPose"):
        assert name in field_map, name
    pose_fields = {name for name, _ in field_map["m_HmdPose"]._fields_}
    for name in ("mDeviceToAbsoluteTracking", "eTrackingResult", "bPoseIsValid", "bDeviceIsConnected"):
        assert name in pose_fields, name
    assert int(ft_cls().m_nSize) == 0


def test_decoupled_false_inline_r_img_and_fast_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """FD-7：decoupled=False 内联路径向近距避障与 _commit_keyframe 传递 r_img/T_img 及 fast_turn。"""
    import threading
    import neko_anyadance_body.backend.nav_online as nav_online
    from neko_anyadance_body.backend.nav_online import (
        OnlineNavConfig,
        OnlineNavigator,
        hmd_to_base_rotation,
    )

    def _ry(deg: float) -> np.ndarray:
        a = math.radians(deg)
        return np.array([
            [math.cos(a), 0.0, math.sin(a)],
            [0.0, 1.0, 0.0],
            [-math.sin(a), 0.0, math.cos(a)],
        ], dtype=float)

    class _FakeMatcher:
        def describe(self) -> dict[str, str]:
            return {"kind": "sgbm"}
        def compute(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
            return np.zeros(left.shape[:2], dtype=np.float32)

    near_rots: list[np.ndarray] = []
    clr_rots: list[np.ndarray] = []
    pose_rots: list[np.ndarray] = []
    nav_holder: list[OnlineNavigator] = []
    done_ev = threading.Event()
    t_now = [0.0]

    def _clk() -> float:
        t_now[0] += 0.01
        return t_now[0]

    def _fake_near(pts, r_img, **_kw):
        near_rots.append(r_img.copy())
        if nav_holder and nav_holder[0]._pose is not None:
            pose_rots.append(nav_holder[0]._pose[:3, :3].copy())
        return False, 0

    def _fake_clr(pts, r_img, **_kw):
        clr_rots.append(r_img.copy())
        return (3.0, 3.0, 3.0)

    monkeypatch.setattr(nav_online, "make_stereo_backend", lambda *_a, **_kw: _FakeMatcher())
    monkeypatch.setattr(nav_online, "stereo_points", lambda *_a, **_kw: np.zeros((1, 3), dtype=np.float32))
    monkeypatch.setattr(nav_online, "near_obstacle", _fake_near)
    monkeypatch.setattr(nav_online, "local_clearance", _fake_clr)

    class _StubSensors:
        fx = 300.0; cx = 16.0; cy = 12.0; baseline_m = 0.126; size = (32, 24)
        def __init__(self) -> None:
            self.last_stereo_rotation: np.ndarray | None = None
            self.hmd_calls = 0
            self.stereo_calls = 0
        def open(self) -> dict[str, object]:
            return {"size": [32, 24], "fx": 300.0, "cx": 16.0, "cy": 12.0, "baseline_m": 0.126}
        def hmd_rotation(self) -> np.ndarray:
            self.hmd_calls += 1
            return _ry(30.0 if self.hmd_calls == 1 else 45.0)
        def read_stereo(self):
            self.stereo_calls += 1
            if self.stereo_calls == 1:
                self.last_stereo_rotation = _ry(10.0)
                g = np.zeros((24, 32), dtype=np.uint8)
                return g, g
            if self.stereo_calls == 2:
                self.last_stereo_rotation = _ry(35.0)
                g = np.zeros((24, 32), dtype=np.uint8)
                return g, g
            done_ev.set()
            if nav_holder:
                nav_holder[0]._stop.set()
            return None
        def close(self) -> None:
            pass

    cfg = OnlineNavConfig(
        decoupled=False, loop_closure=False, pose_hz=200.0, stereo_period_s=0.005,
        stereo_prewarm=False, stereo_backend="sgbm",
        kf_defer_dps=45.0, kf_defer_max_s=0.0, kf_turn_deg=5.0, yaw_jump_dps=9999.0,
    )
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=cfg, sensors_factory=_StubSensors, clock=_clk,
    )
    nav_holder.append(nav)
    nav._reset()
    nav._started_at = 0.0
    th = threading.Thread(target=nav._perception_loop, daemon=True)
    th.start()
    assert done_ev.wait(timeout=3.0)
    th.join(timeout=3.0)

    kf_items = [item for kind, item in nav._pending if kind == "kf"]
    assert len(kf_items) == 2
    assert len(near_rots) == 2 and len(clr_rots) == 2
    r_img0, r_img1 = hmd_to_base_rotation(_ry(10.0)), hmd_to_base_rotation(_ry(35.0))
    r_ob0, r_ob1 = hmd_to_base_rotation(_ry(30.0)), hmd_to_base_rotation(_ry(45.0))
    assert np.allclose(pose_rots[0], r_ob0, atol=1e-6)
    assert np.allclose(pose_rots[1], r_ob1, atol=1e-6)
    assert np.allclose(near_rots[0], r_img0, atol=1e-6) and np.allclose(clr_rots[0], r_img0, atol=1e-6)
    assert np.allclose(near_rots[1], r_img1, atol=1e-6) and np.allclose(clr_rots[1], r_img1, atol=1e-6)
    assert np.allclose(kf_items[0][2][:3, :3], r_img0, atol=1e-6)
    assert np.allclose(kf_items[1][2][:3, :3], r_img1, atol=1e-6)
    assert kf_items[0][10] is False
    assert kf_items[1][10] is True
    st = nav.status()
    assert st["ft_used"] == 2 and st["ft_fallback"] == 0


def test_fast_turn_boundaries_none_fallback_refresh_and_tuples() -> None:
    """FD-7：覆盖 ±inf/负值/精确阈值转速、None 回退、OR-15 refresh 降级、旧 10-tuple 兼容与 _stop_session 11-tuple 补写。"""
    from types import SimpleNamespace
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    cfg = OnlineNavConfig(
        kf_defer_dps=45.0, stereo_prewarm=False, map_min_interval_s=10.0,
        map_max_kf_per_batch=16, world_scale=1.0, kf_still_m=0.1, kf_still_deg=10.0,
    )
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test", cfg=cfg,
    )
    nav._reset()

    loop_feats: list[tuple[int, object]] = []
    mem_calls: list[tuple[int, object, bool]] = []
    xs_calls: list[tuple[int, object, bool]] = []
    rec_feats: list[tuple[int, object]] = []
    rec_events: list[dict[str, object]] = []

    class _FakeLoops:
        def add_keyframe(self, k, T, dist, feat):
            loop_feats.append((k, feat))
            return []
        def pose(self, k):
            return np.eye(4)
        def status(self):
            return {}
        def offset(self):
            return np.zeros(3)

    class _FakeMem:
        cfg = SimpleNamespace(thumb_width=16, pose_flush_s=9999.0)
        def keyframe(self, k, feat, thumb, refresh):
            mem_calls.append((k, feat, bool(refresh)))

    class _FakeXs:
        def on_keyframe(self, k, feat, dist, R_map, refresh):
            xs_calls.append((k, feat, bool(refresh)))
            return []

    class _FakeRec:
        images = False
        img_max_w = 0
        def keyframe(self, k, pts, T, T_map, dist, feat, **kw):
            rec_feats.append((k, feat))
        def line(self, name, payload):
            if name == "events":
                rec_events.append(payload)
        def flush(self):
            nav._stop.set()

    nav.loops = _FakeLoops()   # type: ignore[assignment]
    nav._mem = _FakeMem()      # type: ignore[assignment]
    nav._xs = _FakeXs()        # type: ignore[assignment]
    nav.recorder = _FakeRec()  # type: ignore[assignment]
    nav._mem_flushed_at = nav._clock()
    pts = np.zeros((1, 3), dtype=np.float32)
    g = np.zeros((16, 16), dtype=np.uint8)

    feats = [object() for _ in range(11)]
    # 0..4：精确阈值 == ±45.0、负值 -60.0、+inf、-inf
    rates = [45.0, -45.0, -60.0, float("inf"), float("-inf")]
    for k, r in enumerate(rates):
        nav._commit_keyframe(k, pts, np.eye(4), feats[k], float(k + 1), "new",
                             nav._mem, None, None, (g, g), yaw_rate_dps=r)

    # 5..7：yaw_rate_dps=None 回退 _last_yaw_rate_dps
    for k, last_r in ((5, 80.0), (6, 10.0), (7, float("nan"))):
        nav._last_yaw_rate_dps = last_r
        nav._commit_keyframe(k, pts, np.eye(4), feats[k], float(k + 1), "new",
                             nav._mem, None, None, (g, g), yaw_rate_dps=None)

    # 8：refresh 位姿超出 kf_still_m -> OR-15 降级为 new（refresh=False）
    nav._commit_keyframe(8, pts, _pose(x=2.0), feats[8], 9.0, "refresh",
                         nav._mem, None, None, (g, g), yaw_rate_dps=0.0)
    # 9：refresh 位姿在 kf_still_m 内 -> 保持 refresh=True
    nav._commit_keyframe(9, pts, _pose(x=2.05), feats[9], 10.0, "refresh",
                         nav._mem, None, None, (g, g), yaw_rate_dps=0.0)
    # 10：旧 10-tuple（无 fast_turn 字段）默认 fast_turn=False
    nav._pending.append(("kf", (10, pts, _pose(x=3.0), 0.0, feats[10], 11.0, False, None, None, None)))

    nav._mapping_loop()

    expected_fast = {2, 3, 4, 5, 7}
    for k in range(11):
        exp_mem_feat = None if k in expected_fast else feats[k]
        exp_refresh = (k == 9)
        exp_loop_feat = None if (k in expected_fast or exp_refresh) else feats[k]
        assert loop_feats[k] == (k, exp_loop_feat), f"k={k}"
        assert mem_calls[k] == (k, exp_mem_feat, exp_refresh), f"k={k}"
        assert xs_calls[k] == (k, exp_mem_feat, exp_refresh), f"k={k}"
        assert rec_feats[k] == (k, feats[k]), f"k={k}"
    assert rec_events[8]["refresh"] is False and rec_events[9]["refresh"] is True
    assert nav._kf_refreshed == 1

    # _stop_session 11-tuple backlog 补写（含 sem_payload 非空与 fast_turn=True，仍写入原始 feat）
    nav_stop = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test", cfg=cfg,
    )
    nav_stop._reset()

    class _StopSem:
        cfg = SemanticConfig(auto_save=False)
        session_id = "s_stop"
        def update_poses(self, _poses):
            return {"rebuilt": False}
        def close_session(self):
            self.session_id = "s_stop__closed"
        def status(self):
            return {}

    class _StopLoops:
        def correct(self, T):
            out = T.copy()
            out[0, 3] += 10.0
            return out
        def poses(self):
            return {}

    backlog_kfs: list[tuple[int, np.ndarray, object]] = []
    backlog_events: list[dict[str, object]] = []
    stop_flags = {"flushed": 0, "closed": 0, "tails": 0}

    class _StopRec:
        keyframes = dropped = bytes = 0
        stopped = None
        images = False
        img_max_w = 0
        def keyframe(self, k, pts, T, T_map, dist, feat, **kw):
            backlog_kfs.append((k, T_map.copy(), feat))
        def line(self, name, payload):
            if name == "events":
                backlog_events.append(payload)
        def flush(self):
            stop_flags["flushed"] += 1
        def close(self, poses):
            stop_flags["closed"] += 1
        def write_meta_tail(self, obj):
            stop_flags["tails"] += 1
        def status(self):
            return {}

    nav_stop._semantic = _StopSem()      # type: ignore[assignment]
    nav_stop.loops = _StopLoops()        # type: ignore[assignment]
    nav_stop.recorder = _StopRec()       # type: ignore[assignment]
    rgb = np.full((24, 32, 3), 120, dtype=np.uint8)
    f_blk = object()
    nav_stop._commit_keyframe(
        0, pts, np.eye(4), f_blk, 1.5, "new", None, rgb, None, (g, g),
        intr=(300.0, 16.0, 12.0, 32, 24), yaw_rate_dps=90.0,
    )
    assert len(nav_stop._pending) == 1
    assert len(nav_stop._pending[0][1]) >= 11
    assert nav_stop._pending[0][1][9] is not None and nav_stop._pending[0][1][10] is True
    # 同步验证显式 11-tuple（无新增尾部字段）的 backlog 补写兼容
    f_blk11 = object()
    nav_stop._pending.append(("kf", (
        1, pts, np.eye(4), 0.0, f_blk11, 2.5, False, None, None,
        (rgb.copy(), (300.0, 16.0, 12.0, 32, 24), 75.0), True,
    )))
    assert len(nav_stop._pending[1][1]) == 11

    nav_stop._stop_session(0.5)
    assert nav_stop._pending == []
    assert [row[0] for row in backlog_kfs] == [0, 1]
    assert backlog_kfs[0][1][0, 3] == pytest.approx(10.0)
    assert backlog_kfs[1][1][0, 3] == pytest.approx(10.0)
    assert backlog_kfs[0][2] is f_blk and backlog_kfs[1][2] is f_blk11
    assert [ev["unmapped"] for ev in backlog_events] == ["backlog", "backlog"]
    assert stop_flags == {"flushed": 1, "closed": 1, "tails": 1}


def test_mapping_loop_semantic_payload_and_refresh_skip() -> None:
    """FD-7：_semantic 在 new 帧接收 sem_payload 送检；refresh=True 时（无论是否带 payload）均不送检仅 update_poses。"""
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    cfg = OnlineNavConfig(
        loop_closure=False, stereo_prewarm=False, map_min_interval_s=10.0,
        map_max_kf_per_batch=16, world_scale=1.0, kf_still_m=0.1, kf_still_deg=10.0,
    )
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test", cfg=cfg,
    )
    nav._reset()

    reserved: list[tuple[int, bool, float]] = []
    submitted: list[int] = []
    updated: list[dict[int, np.ndarray]] = []

    class _FakeSem:
        cfg = SemanticConfig(min_luma=10.0, enable_carve=False, auto_save=False)
        def try_reserve_keyframe(self, k, pts, T_sem, *, refresh=False, yaw_rate_dps=0.0):
            reserved.append((k, bool(refresh), float(yaw_rate_dps)))
            return ("ticket", k)
        def release_ticket(self, tk):
            pass
        def update_poses(self, poses):
            updated.append(dict(poses))
            return {"rebuilt": False}

    class _FakeVlm:
        def submit(self, tk, s_rgb, pts, intr_obj, sm, on_committed=None, should_abort=None):
            del should_abort
            submitted.append(int(tk[1]))
            return True

    class _FakeRec:
        images = False
        img_max_w = 0
        def keyframe(self, *a, **kw):
            pass
        def line(self, *a, **kw):
            pass
        def flush(self):
            nav._stop.set()

    nav._semantic = _FakeSem()      # type: ignore[assignment]
    nav._semantic_vlm = _FakeVlm()  # type: ignore[assignment]
    nav.recorder = _FakeRec()       # type: ignore[assignment]

    pts = np.zeros((1, 3), dtype=np.float32)
    g = np.zeros((24, 32), dtype=np.uint8)
    bright = np.full((24, 32, 3), 128, dtype=np.uint8)
    intr = (300.0, 16.0, 12.0, 32, 24)

    # 0：new 帧 -> _commit_keyframe 拷贝图像并打包 sem_payload -> 送检
    nav._commit_keyframe(0, pts, np.eye(4), None, 1.0, "new", None, bright, None, (g, g),
                         intr=intr, yaw_rate_dps=12.5)
    payload0 = nav._pending[0][1][9]
    assert payload0 is not None and payload0[0] is not bright and payload0[1] == intr and payload0[2] == 12.5

    # 1：refresh 帧（原地）-> _commit_keyframe 置 sem_payload=None -> 不送检
    nav._commit_keyframe(1, pts, np.eye(4), None, 2.0, "refresh", None, bright, None, (g, g),
                         intr=intr, yaw_rate_dps=0.0)
    assert nav._pending[1][1][9] is None

    # 2：refresh=True（原地）但直接携带非空 sem_payload -> _mapping_loop 仍拒绝送检，仅 update_poses
    nav._pending.append(("kf", (2, pts, np.eye(4), 0.0, None, 3.0, True, None, None,
                                (bright.copy(), intr, 0.0), False)))

    # 3：旧 10-tuple 携带非空 sem_payload 且 refresh=False -> 正常送检
    nav._pending.append(("kf", (3, pts, _pose(x=2.0), 0.0, None, 4.0, False, None, None,
                                (bright.copy(), intr, 5.0))))

    nav._mapping_loop()

    assert reserved == [(0, False, 12.5), (3, False, 5.0)]
    assert submitted == [0, 3]
    assert [set(u.keys()) for u in updated] == [{1}, {2}]


def test_xsession_on_keyframe_has_new_guard(tmp_path: Path) -> None:
    """FD-2 配套：XSessionTracker.on_keyframe 仅在有新有效特征且量化成功后才删除 k-1。"""
    from types import SimpleNamespace
    from neko_anyadance_body.backend.nav_xsession import XSessionConfig, XSessionTracker

    class _FakeVocab:
        def __init__(self) -> None:
            self.fail = False
        def transform(self, des: np.ndarray) -> np.ndarray:
            if self.fail:
                raise RuntimeError("vocab failed")
            return np.arange(len(des), dtype=np.int32)

    tr = XSessionTracker(XSessionConfig(enabled=False), tmp_path, "s_guard")
    vocab = _FakeVocab()
    tr._vocab = vocab  # type: ignore[assignment]

    f0 = SimpleNamespace(des3d=np.ones((3, 32), dtype=np.uint8))
    assert tr.on_keyframe(0, f0, 0.0, np.eye(3), False) == []
    w0 = tr._words[0].copy()
    assert np.array_equal(w0, np.array([0, 1, 2], dtype=np.int16))

    # feat=None -> 保留 k-1
    assert tr.on_keyframe(1, None, 0.0, np.eye(3), True) == []
    assert 0 in tr._words and np.array_equal(tr._words[0], w0) and 1 not in tr._words

    # 空 des3d -> 保留 k-1
    f_empty = SimpleNamespace(des3d=np.empty((0, 32), dtype=np.uint8))
    assert tr.on_keyframe(1, f_empty, 0.0, np.eye(3), True) == []
    assert 0 in tr._words and np.array_equal(tr._words[0], w0) and 1 not in tr._words

    # transform 失败 -> 保留 k-1
    vocab.fail = True
    f1 = SimpleNamespace(des3d=np.ones((5, 32), dtype=np.uint8))
    assert tr.on_keyframe(1, f1, 0.0, np.eye(3), True) == []
    assert 0 in tr._words and np.array_equal(tr._words[0], w0) and 1 not in tr._words
    vocab.fail = False

    # _vocab is None -> 保留 k-1
    tr._vocab = None
    assert tr.on_keyframe(1, f1, 0.0, np.eye(3), True) == []
    assert 0 in tr._words and np.array_equal(tr._words[0], w0) and 1 not in tr._words

    # 有效 feat -> 替换 k-1 并写入 k
    tr._vocab = vocab  # type: ignore[assignment]
    assert tr.on_keyframe(1, f1, 0.0, np.eye(3), True) == []
    assert 0 not in tr._words and 1 in tr._words
    assert np.array_equal(tr._words[1], np.array([0, 1, 2, 3, 4], dtype=np.int16))


def _make_flat_grid(res_m: float = 0.05, origin: tuple[float, float] = (-2.0, -2.0), size: int = 80) -> NavGrid:
    meta = GridMeta(resolution_m=res_m, origin_xy_m=origin, world_scale=1.0)
    grid = NavGrid(np.full((size, size), FREE, dtype=np.uint8), meta)
    grid.terrain_class = np.full((size, size), int(TerrainClass.FLAT), dtype=np.uint8)
    grid.terrain_conf = np.ones((size, size), dtype=np.float32)
    return grid


def _make_hazard_entity(
    label: str = "glowing blue pool",
    *,
    entity_id: str = "ent_00001",
    x0: float = 0.25,
    x1: float = 0.65,
    y0: float = -0.15,
    y1: float = 0.15,
    min_height_m: float = -0.60,
    obs_ids: list[str] | None = None,
    kf_ids: list[int] | None = None,
    hard_kf_ids: list[int] | None = None,
) -> "SemanticEntity":
    from backend.nav_semantic import SemanticEntity

    fp = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    c8 = [[x, y, -1.86] for x, y in fp] + [[x, y, -1.26] for x, y in fp]
    oids = list(obs_ids) if obs_ids is not None else ["obs_0_1"]
    kids = list(kf_ids) if kf_ids is not None else [0]
    hkids = list(hard_kf_ids) if hard_kf_ids is not None else list(kids)
    return SemanticEntity(
        entity_id=entity_id,
        label=label,
        canonical_family="pool",
        category="hazard_zone",
        hazard_level="hard",
        blocks_nav=True,
        navigable=False,
        fit_mode="floor_patch",
        best_kf_id=kids[0],
        best_obs_id=oids[0],
        obs_ids=oids,
        kf_ids=kids,
        center_map_world=[(x0 + x1) * 0.5, (y0 + y1) * 0.5, -1.56],
        size_lwh=[x1 - x0, y1 - y0, 0.60],
        footprint_map_world=fp,
        corners_8_map_world=c8,
        confidence=0.90,
        last_seen_t=1.0,
        is_overhead=False,
        min_height_m=min_height_m,
        hard_kf_ids=hkids,
    )


def _make_hazard_obs(obs_id: str, kf_id: int, label: str = "glowing blue pool") -> "LocalObservation":
    from backend.nav_semantic import LocalObservation

    fp = [[1.0, -0.5], [2.0, -0.5], [2.0, 0.5], [1.0, 0.5]]
    c8 = [[x, y, -1.30] for x, y in fp] + [[x, y, -1.22] for x, y in fp]
    return LocalObservation(
        obs_id=obs_id,
        kf_id=kf_id,
        frame_yaw_deg=0.0,
        pitch_up_deg=0.0,
        floor_z=-1.26,
        label=label,
        canonical_family="pool",
        category="hazard_zone",
        fit_mode="floor_patch",
        hazard_level="hard",
        blocks_nav=True,
        coverage=0.8,
        quality_score=0.9,
        clipped=False,
        cam_dist_m=1.5,
        created_t=float(kf_id + 1),
        local_corners_lvl_world=c8,
        local_size_lwh=[1.0, 1.0, 0.08],
        local_pts_lvl_world=[],
        local_z_lvl_range=[-1.30, -1.22],
    )


def test_reset_session_clears_walked_cleared_obs_and_keeps_any_semantics() -> None:
    """SM-1 ①：reset_session 清空 _walked_cleared_obs；同会话内保留 any() 一票否决语义。"""
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, max_obs_per_entity=8), session_id="s1")
    sm._poses[0] = _pose()
    sm._observations["obs_0_1"] = _make_hazard_obs("obs_0_1", 0)
    sm.update_poses({0: _pose()}, force_rebuild=True)
    ents = sm.list_landmarks()
    assert len(ents) == 1 and ents[0]["blocks_nav"] is True

    # 踩过一次 -> 撤销 blocks_nav 并记录 obs_0_1
    grid = _make_flat_grid(res_m=0.1, origin=(-1.0, -2.0), size=60)
    assert sm.stamp_hard_hazards(grid, into_grid=True, min_kfs=1, walked=[np.array([[1.5, 0.0], [1.6, 0.0]])]) == 0
    assert "obs_0_1" in sm._walked_cleared_obs
    assert sm.list_landmarks()[0]["blocks_nav"] is False

    # 同一会话内再补 5 条远景/新观测（共 1 踩过 + 5 新）-> any() 仍保留，保持非 blocks_nav
    for k in range(1, 6):
        oid = f"obs_{k}_{k + 1}"
        sm._poses[k] = _pose()
        sm._observations[oid] = _make_hazard_obs(oid, k)
    sm.update_poses({k: _pose() for k in range(6)}, force_rebuild=True)
    ents_same = sm.list_landmarks()
    assert len(ents_same) == 1 and len(ents_same[0]["obs_ids"]) == 6
    assert ents_same[0]["blocks_nav"] is False and ents_same[0]["hazard_level"] == "soft"

    # 重置会话 -> _walked_cleared_obs 被清空，即使新会话复用同一 obs_id 也不泄漏免除状态
    sm.reset_session("s2")
    assert sm._walked_cleared_obs == set()
    sm._poses[0] = _pose()
    sm._observations["obs_0_1"] = _make_hazard_obs("obs_0_1", 0)
    sm.update_poses({0: _pose()}, force_rebuild=True)
    ents_new = sm.list_landmarks()
    assert len(ents_new) == 1 and ents_new[0]["blocks_nav"] is True


@pytest.mark.parametrize(
    "walked_here",
    [
        [np.array([[0.0, 0.0], [0.0, 0.0]])],
        [np.array([[0.0, 0.0]])],
    ],
    ids=["two_point", "single_point"],
)
def test_stamp_hard_hazards_walked_half_m_radius(walked_here: list[np.ndarray]) -> None:
    """SM-1 ②：walked_half_m=0.32 覆盖 0.25 m 处危险区，默认 0.20 不触发；非有限回退 0.20，0.0 不崩溃。"""
    sm_default = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
    sm_default._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", x0=0.25, x1=0.65)
    grid_default = _make_flat_grid(res_m=0.05)
    # 仅关键字参数检查
    with pytest.raises(TypeError):
        sm_default.stamp_hard_hazards(grid_default, True)  # type: ignore[misc]

    stamped_def = sm_default.stamp_hard_hazards(grid_default, into_grid=True, min_kfs=1, walked=walked_here)
    assert stamped_def > 0
    assert int(np.count_nonzero(grid_default.grid == OCC)) == stamped_def
    assert sm_default._entities["ent_1"].blocks_nav is True

    sm_wide = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
    sm_wide._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", x0=0.25, x1=0.65)
    grid_wide = _make_flat_grid(res_m=0.05)
    stamped_wide = sm_wide.stamp_hard_hazards(
        grid_wide, into_grid=True, min_kfs=1, walked=walked_here, walked_half_m=0.32
    )
    assert stamped_wide == 0
    assert int(np.count_nonzero(grid_wide.grid == OCC)) == 0
    assert sm_wide._entities["ent_1"].blocks_nav is False

    # 非有限值（含 -inf）回退 0.20：0.25 m 不触发，0.10 m 触发
    for bad in (float("nan"), float("inf"), float("-inf")):
        sm_far = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
        sm_far._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", x0=0.25, x1=0.65)
        assert sm_far.stamp_hard_hazards(_make_flat_grid(0.05), into_grid=True, min_kfs=1, walked=walked_here, walked_half_m=bad) > 0
        sm_near = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
        sm_near._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", x0=0.10, x1=0.50)
        assert sm_near.stamp_hard_hazards(_make_flat_grid(0.05), into_grid=True, min_kfs=1, walked=walked_here, walked_half_m=bad) == 0

    # walked_half_m=0.0 / 负值钳为 0.0：0.10 m 不触发，但直接踩在中心仍触发
    for zeroish in (0.0, -0.5):
        sm_z = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
        sm_z._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", x0=0.10, x1=0.50)
        assert sm_z.stamp_hard_hazards(_make_flat_grid(0.05), into_grid=True, min_kfs=1, walked=walked_here, walked_half_m=zeroish) > 0
        sm_in = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
        sm_in._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", x0=-0.10, x1=0.30)
        assert sm_in.stamp_hard_hazards(_make_flat_grid(0.05), into_grid=True, min_kfs=1, walked=walked_here, walked_half_m=zeroish) == 0


@pytest.mark.parametrize(
    ("label", "expected_cls"),
    [
        ("water pool", TerrainClass.PIT),
        ("deep pit", TerrainClass.PIT),
        ("Lava", TerrainClass.PIT),
        ("avoid", TerrainClass.OBSTACLE),
        ("cockpit", TerrainClass.OBSTACLE),
        ("hospital", TerrainClass.OBSTACLE),
        ("carpool", TerrainClass.OBSTACLE),
        ("lavatory", TerrainClass.OBSTACLE),
        ("spit", TerrainClass.OBSTACLE),
    ],
)
def test_stamp_hard_hazards_pit_label_word_boundary(label: str, expected_cls: TerrainClass) -> None:
    """SM-1 ③a：_PIT_LABEL_RE 词边界大小写不敏感匹配，避免子串误判为 PIT。"""
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
    sm._entities["ent_1"] = _make_hazard_entity(label=label, entity_id="ent_1", min_height_m=-0.60)
    grid = _make_flat_grid(res_m=0.05)
    stamped = sm.stamp_hard_hazards(grid, into_grid=True, min_kfs=1)
    assert stamped > 0
    assert grid.terrain_class is not None
    other_cls = TerrainClass.OBSTACLE if expected_cls is TerrainClass.PIT else TerrainClass.PIT
    assert int(np.count_nonzero(grid.terrain_class == int(expected_cls))) == stamped
    assert int(np.count_nonzero(grid.terrain_class == int(other_cls))) == 0


def test_navmesh_semantic_keys_hazard_hard_validation_and_passthrough() -> None:
    """SM-1 ③b：NAVMESH_SEMANTIC_KEYS 接收合法 hazard_hard_* 并透传，拒绝越界与错类型。"""
    import config as plugin_cfg
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig

    assert plugin_cfg.NAVMESH_SEMANTIC_KEYS["hazard_hard_block"] == (bool, 0, 1)
    assert plugin_cfg.NAVMESH_SEMANTIC_KEYS["hazard_hard_drop_m"] == (float, 0.0, 5.0)

    # 默认省略保持安全关闭与 0.35 m
    oc_def = OnlineNavConfig.from_plugin(plugin_cfg.PluginConfig.from_mapping({}).navmesh)
    assert oc_def.semantic.hazard_hard_block is False
    assert oc_def.semantic.hazard_hard_drop_m == pytest.approx(0.35)

    for blk, drop in ((True, 0.5), (False, 0.0), (True, 5.0)):
        nav = plugin_cfg.PluginConfig.from_mapping(
            {"navmesh": {"semantic": {"hazard_hard_block": blk, "hazard_hard_drop_m": drop}}}
        ).navmesh
        oc = OnlineNavConfig.from_plugin(nav)
        assert oc.semantic.hazard_hard_block is blk
        assert oc.semantic.hazard_hard_drop_m == pytest.approx(drop)

    for bad_drop in (-0.01, 5.01, float("nan"), float("inf"), float("-inf"), True, "bad"):
        with pytest.raises(ValueError):
            plugin_cfg._navmesh_overrides(
                {"hazard_hard_drop_m": bad_drop},
                plugin_cfg.NAVMESH_SEMANTIC_KEYS,
                prefix="navmesh.semantic",
            )

    for bad_blk in (1, 0, 1.0, "maybe", []):
        with pytest.raises(ValueError):
            plugin_cfg._navmesh_overrides(
                {"hazard_hard_block": bad_blk},
                plugin_cfg.NAVMESH_SEMANTIC_KEYS,
                prefix="navmesh.semantic",
            )


def test_try_reserve_keyframe_rejects_nan_yaw_rate_and_pitch(monkeypatch: pytest.MonkeyPatch) -> None:
    """FD-4：try_reserve_keyframe 遇 NaN/Inf 转速或俯仰角必须拦截而非绕过门控。"""
    import backend.nav_semantic as nav_sem

    rng = np.random.default_rng(42)
    pts_ok = _make_scene_pts(rng)
    sm = IncrementalSemanticMap(
        SemanticConfig(world_scale=1.0, default_eye_height_m=1.26, min_points_for_vlm=2000),
        session_id="s_nan",
    )

    for idx, bad_rate in enumerate((float("nan"), float("inf"), float("-inf"))):
        assert sm.try_reserve_keyframe(idx, pts_ok, _pose(), yaw_rate_dps=bad_rate, now_s=float(idx + 1)) is None
    assert sm.status()["skip_counts"]["fast_turn"] == 3

    with monkeypatch.context() as mp:
        mp.setattr(nav_sem, "_pose_yaw_pitch_deg", lambda _T: (0.0, float("nan")))
        assert sm.try_reserve_keyframe(10, pts_ok, _pose(), yaw_rate_dps=0.0, now_s=11.0) is None
    assert sm.status()["skip_counts"]["pitch"] == 1

    # 同一帧在合法转速与姿态下应正常放行
    assert sm.try_reserve_keyframe(20, pts_ok, _pose(), yaw_rate_dps=0.0, now_s=21.0) is not None


def _make_box_obs(
    obs_id: str,
    kf_id: int,
    *,
    label: str = "wooden stool",
    family: str = "stool",
    category: str = "furniture",
    fit_mode: str = "solid_obb",
    hazard_level: str = "none",
    blocks_nav: bool = False,
    x0: float = 1.6,
    x1: float = 2.0,
    y0: float = -0.2,
    y1: float = 0.2,
    z0: float = -1.20,
    z1: float = -0.70,
    quality_score: float = 0.8,
    created_t: float | None = None,
    pitch_up_deg: float = 0.0,
    roll_ccw_deg: float = 0.0,
) -> "LocalObservation":
    from backend.nav_semantic import LocalObservation

    fp = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    c8 = [[x, y, z0] for x, y in fp] + [[x, y, z1] for x, y in fp]
    return LocalObservation(
        obs_id=obs_id,
        kf_id=kf_id,
        frame_yaw_deg=0.0,
        pitch_up_deg=pitch_up_deg,
        floor_z=-1.26,
        label=label,
        canonical_family=family,
        category=category,
        fit_mode=fit_mode,
        hazard_level=hazard_level,
        blocks_nav=blocks_nav,
        coverage=0.8,
        quality_score=quality_score,
        clipped=False,
        cam_dist_m=max(0.6, math.hypot(0.5 * (x0 + x1), 0.5 * (y0 + y1))),
        created_t=float(kf_id + 1) if created_t is None else created_t,
        local_corners_lvl_world=c8,
        local_size_lwh=[max(0.06, x1 - x0), max(0.06, y1 - y0), max(0.06, z1 - z0)],
        local_pts_lvl_world=[],
        local_z_lvl_range=[z0, z1],
        roll_ccw_deg=roll_ccw_deg,
    )


def test_sm1_hard_kf_count_vs_cluster_taint_and_session_race(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM-1：按硬危险观测本身计数（防 1 帧传染），保留 any()，且 stamp_hard_hazards 校验 _session_id。"""
    import backend.nav_semantic as nav_sem

    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, hazard_min_kfs=2), session_id="s1")
    for k in range(4):
        sm._poses[k] = _pose()
    # 3 帧良性（grass patch）+ 1 帧硬危险（blue pool）合并到同一簇
    sm._observations["obs_0"] = _make_box_obs(
        "obs_0", 0, label="blue pool", family="pool", category="hazard_zone",
        fit_mode="floor_patch", hazard_level="hard", blocks_nav=True,
        x0=1.0, x1=2.0, y0=-0.5, y1=0.5, z0=-1.86, z1=-1.26,
    )
    for k in (1, 2, 3):
        sm._observations[f"obs_{k}"] = _make_box_obs(
            f"obs_{k}", k, label="grass patch", family="pool", category="hazard_zone",
            fit_mode="floor_patch", hazard_level="soft", blocks_nav=False,
            x0=1.0, x1=2.0, y0=-0.5, y1=0.5, z0=-1.86, z1=-1.26,
        )
    sm.update_poses({k: _pose() for k in range(4)}, force_rebuild=True)
    ents = sm.list_landmarks()
    assert len(ents) == 1
    assert len(ents[0]["kf_ids"]) == 4
    assert ents[0]["hard_kf_ids"] == [0]
    assert sm.status()["hard_hazards"] == 0
    assert sm.hazard_fingerprint() == ()
    grid0 = _make_flat_grid(res_m=0.1, origin=(-1.0, -2.0), size=60)
    assert sm.stamp_hard_hazards(grid0, into_grid=True) == 0

    # 加入第 2 帧真正的硬危险观测 -> hard_kf_ids=[0, 4]，通过 hazard_min_kfs=2
    sm._poses[4] = _pose()
    sm._observations["obs_4"] = _make_box_obs(
        "obs_4", 4, label="blue pool", family="pool", category="hazard_zone",
        fit_mode="floor_patch", hazard_level="hard", blocks_nav=True,
        x0=1.0, x1=2.0, y0=-0.5, y1=0.5, z0=-1.86, z1=-1.26,
    )
    sm.update_poses({4: _pose()}, force_rebuild=True)
    ents2 = sm.list_landmarks()
    assert len(ents2) == 1 and ents2[0]["hard_kf_ids"] == [0, 4]
    assert sm.status()["hard_hazards"] == 1
    assert len(sm.hazard_fingerprint()) == 1
    grid1 = _make_flat_grid(res_m=0.1, origin=(-1.0, -2.0), size=60)
    assert sm.stamp_hard_hazards(grid1, into_grid=True) > 0

    # 回退路径：若 merge_map_obbs 未返回 hard_hazard_kf_ids，仍通过 classify_hazard_level 计算
    orig_merge = nav_sem.merge_map_obbs

    def _merge_no_hkf(*args, **kwargs):
        res = orig_merge(*args, **kwargs)
        for m in res:
            m.pop("hard_hazard_kf_ids", None)
        return res

    with monkeypatch.context() as mp:
        mp.setattr(nav_sem, "merge_map_obbs", _merge_no_hkf)
        sm.update_poses({}, force_rebuild=True)
    assert sm.list_landmarks()[0]["hard_kf_ids"] == [0, 4]

    # 显式返回空 hard_hazard_kf_ids 时不误回退
    def _merge_empty_hkf(*args, **kwargs):
        res = orig_merge(*args, **kwargs)
        for m in res:
            m["hard_hazard_kf_ids"] = []
        return res

    with monkeypatch.context() as mp:
        mp.setattr(nav_sem, "merge_map_obbs", _merge_empty_hkf)
        sm.update_poses({}, force_rebuild=True)
    assert sm.list_landmarks()[0]["hard_kf_ids"] == []
    assert sm.status()["hard_hazards"] == 0

    # 恢复并在 walked 踩过后验证 any() 一票否决 + hard_kf_ids 清空
    sm.update_poses({}, force_rebuild=True)
    grid_w = _make_flat_grid(res_m=0.1, origin=(-1.0, -2.0), size=60)
    assert sm.stamp_hard_hazards(grid_w, into_grid=True, walked=[np.array([[1.5, 0.0], [1.6, 0.0]])]) == 0
    ent_cleared = sm.list_landmarks()[0]
    assert ent_cleared["blocks_nav"] is False and ent_cleared["hard_kf_ids"] == []

    # stamp_hard_hazards 两次加锁之间若 _session_id 变化，绝不污染新会话
    sm_r = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, hazard_min_kfs=1), session_id="old")
    sm_r._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", x0=0.0, x1=0.6, y0=-0.3, y1=0.3, obs_ids=["old_obs"], kf_ids=[0])
    grid_r = _make_flat_grid(res_m=0.05)
    orig_wm = grid_r.walked_mask

    def _race_wm(paths, half_m=0.2):
        mask = orig_wm(paths, half_m=half_m)
        sm_r.reset_session("new")
        sm_r._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", x0=0.0, x1=0.6, y0=-0.3, y1=0.3, obs_ids=["new_obs"], kf_ids=[0])
        return mask

    monkeypatch.setattr(grid_r, "walked_mask", _race_wm)
    rev_before = None

    def _wrap_reset(new_sid: str) -> None:
        nonlocal rev_before
        IncrementalSemanticMap.reset_session(sm_r, new_sid)
        rev_before = sm_r.revision

    monkeypatch.setattr(sm_r, "reset_session", _wrap_reset)
    assert sm_r.stamp_hard_hazards(grid_r, into_grid=True, walked=[np.array([[0.2, 0.0], [0.3, 0.0]])]) == 0
    assert sm_r.session_id == "new"
    assert sm_r._walked_cleared_obs == set()
    assert sm_r._entities["ent_1"].blocks_nav is True
    assert sm_r.revision == rev_before


def test_sm4_co_exclude_survives_topk_eviction_and_resets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SM-4：同帧互斥对在 Top-K 淘汰共现观测后仍保留并传给 merge_map_obbs；close 保留供落盘，reset 清空。"""
    import backend.nav_semantic as nav_sem

    seen_co: list[set[tuple[str, str]]] = []
    orig_merge = nav_sem.merge_map_obbs

    def _spy_merge(*args, **kwargs):
        co = kwargs.get("co_exclude")
        seen_co.append(set(co) if co is not None else set())
        return orig_merge(*args, **kwargs)

    monkeypatch.setattr(nav_sem, "merge_map_obbs", _spy_merge)

    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, max_obs_per_entity=1), session_id="s_co")
    sm._poses[10] = _pose()
    sm._poses[20] = _pose()
    # 同帧 kf=10 两个独立木凳（无重叠）
    sm._observations["obs_10_a"] = _make_box_obs(
        "obs_10_a", 10, x0=1.6, x1=2.0, y0=-0.65, y1=-0.25, quality_score=0.5,
    )
    sm._observations["obs_10_b"] = _make_box_obs(
        "obs_10_b", 10, x0=1.6, x1=2.0, y0=0.25, y1=0.65, quality_score=0.9,
    )
    sm.update_poses({}, force_rebuild=True)
    assert len(sm.list_landmarks()) == 2
    assert ("obs_10_a", "obs_10_b") in sm._co_exclude

    # 在 kf=20 对凳子 A 加入更高质量观测 obs_20_a -> Top-K=1 淘汰 obs_10_a，互斥关系须传播到 obs_20_a
    sm._observations["obs_20_a"] = _make_box_obs(
        "obs_20_a", 20, x0=1.62, x1=2.02, y0=-0.62, y1=-0.22, quality_score=1.5,
    )
    sm.update_poses({}, force_rebuild=True)
    assert "obs_10_a" not in sm._observations
    assert "obs_20_a" in sm._observations and "obs_10_b" in sm._observations
    assert len(sm.list_landmarks()) == 2
    assert ("obs_10_b", "obs_20_a") in sm._co_exclude
    # 已淘汰的 obs_10_a 不得残留在 _co_exclude 中
    assert all("obs_10_a" not in pair for pair in sm._co_exclude)

    # 再次重建（把 obs_20_a 移到 obs_10_b 的 gap_xy <= 0.55m 内）-> 仍传给 merge_map_obbs 且保持 2 个实体
    sm._observations["obs_20_a"] = _make_box_obs(
        "obs_20_a", 20, x0=1.6, x1=2.0, y0=-0.35, y1=0.05, quality_score=1.5,
    )
    sm.update_poses({}, force_rebuild=True)
    assert ("obs_10_b", "obs_20_a") in seen_co[-1]
    assert all(oa < ob for oa, ob in seen_co[-1])
    assert len(sm.list_landmarks()) == 2

    # save/load 保留 co_exclude
    sp = tmp_path / "co.json"
    sm.save(sp)
    sm2 = IncrementalSemanticMap.load(sp, sm.cfg)
    assert ("obs_10_b", "obs_20_a") in sm2._co_exclude
    assert len(sm2.list_landmarks()) == 2

    # close_session 保留 _co_exclude 供 close-then-save 落盘，reset_session 清空
    sm2.close_session()
    assert ("obs_10_b", "obs_20_a") in sm2._co_exclude
    assert len(sm2.list_landmarks()) == 2
    sp_closed = tmp_path / "co_closed.json"
    sm2.save(sp_closed)
    sm3 = IncrementalSemanticMap.load(sp_closed, sm.cfg)
    assert ("obs_10_b", "obs_20_a") in sm3._co_exclude
    assert len(sm3.list_landmarks()) == 2
    sm.reset_session("s_co2")
    assert sm._co_exclude == set()


def test_sm8_roll_extraction_passthrough_gate_and_range_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SM-8 与测距对齐：roll 数值提取/零残差、NaN 安全、门控、全链路透传与默认阈值。"""
    import inspect
    import backend.nav_semantic as nav_sem
    from backend.nav_obb import depitch_points
    from neko_anyadance_body.backend.nav_online import hmd_to_base_rotation

    # 1) 默认值对齐
    cfg_def = SemanticConfig()
    assert cfg_def.max_range_world_m == pytest.approx(3.775)
    assert cfg_def.carve_max_range_m == pytest.approx(3.5)
    assert cfg_def.max_abs_roll_deg == pytest.approx(20.0)
    assert cfg_def.vlm_timeout_s == pytest.approx(25.0)
    cov_sig = inspect.signature(nav_sem._extract_local_cov_voxels)
    assert cov_sig.parameters["max_range_m"].default == pytest.approx(3.575)

    # 2) 随机 SO(3) 旋转下重力对齐与世界系重构零残差
    rng = np.random.default_rng(123)
    for _ in range(100):
        mat = rng.normal(size=(3, 3))
        q, _ = np.linalg.qr(mat)
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        R = hmd_to_base_rotation(q)
        if abs(R[2, 0]) > 0.999:
            continue
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        yaw, pitch, roll = nav_sem._pose_yaw_pitch_roll_deg(T)
        g_cam = (R.T @ np.array([0.0, 0.0, 1.0])).reshape(1, 3)
        g_lvl = depitch_points(g_cam, pitch, roll)[0]
        assert np.allclose(g_lvl, [0.0, 0.0, 1.0], atol=1e-5)
        pc = rng.normal(size=(5, 3))
        pl = depitch_points(pc, pitch, roll)
        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        assert np.allclose(pl @ Rz.T, pc @ R.T, atol=1e-5)

    # NaN 不被 min(1.0, nan) 静默夹成 90°
    T_nan_p = np.eye(4)
    T_nan_p[2, 0] = float("nan")
    assert math.isnan(nav_sem._pose_yaw_pitch_deg(T_nan_p)[1])
    T_nan_r = np.eye(4)
    T_nan_r[2, 1] = float("nan")
    assert math.isnan(nav_sem._pose_yaw_pitch_roll_deg(T_nan_r)[2])

    # 3) try_reserve_keyframe 拦截超限 roll 与 NaN roll，放行合法 roll=15° 并透传
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, min_points_for_vlm=2000), session_id="s_roll")
    pts_lvl = _make_scene_pts(rng)
    assert sm.try_reserve_keyframe(0, pts_lvl, _pose(roll_deg=25.0), now_s=1.0) is None
    assert sm.try_reserve_keyframe(1, pts_lvl, _pose(roll_deg=-25.0), now_s=2.0) is None
    assert sm.try_reserve_keyframe(2, pts_lvl, T_nan_r, now_s=3.0) is None
    assert sm.status()["skip_counts"]["roll"] == 3

    # 将水平点云旋入 roll=15° 相机系 -> 去滚转后地面水平，不被误判为 stereo_tear
    T_r15 = _pose(roll_deg=15.0)
    pts_cam_r15 = (pts_lvl @ T_r15[:3, :3]).astype(np.float32)  # R.T @ p_world = p_world @ R
    tk = sm.try_reserve_keyframe(3, pts_cam_r15, T_r15, now_s=4.0)
    assert tk is not None
    assert tk.roll_ccw_deg == pytest.approx(15.0, abs=1e-4)

    # commit_vlm_result 透传 roll_ccw_deg 到 extract_frame_obbs、LocalObservation 与 save/load
    seen_roll: list[float] = []
    orig_ext = nav_sem.extract_frame_obbs

    def _spy_ext(*args, **kwargs):
        seen_roll.append(float(kwargs.get("roll_ccw_deg", 0.0)))
        return orig_ext(*args, **kwargs)

    monkeypatch.setattr(nav_sem, "extract_frame_obbs", _spy_ext)
    intr = PinholeIntrinsics(1080, 606, 303.75, 303.75, 540.0, 303.0)
    stool_lvl = np.column_stack([rng.uniform(2.0, 2.4, 200), rng.uniform(-0.2, 0.2, 200), rng.uniform(-1.0, -0.4, 200)]).astype(np.float32)
    stool_cam = (stool_lvl @ T_r15[:3, :3]).astype(np.float32)
    b_stool = _bbox_for_pts(stool_cam, intr)
    res = sm.commit_vlm_result(tk, [{"label": "wooden stool", "category": "furniture", "bbox_2d": b_stool}], pts_cam_r15, intr, now_s=5.0)
    assert res["accepted"] is True and res["added"] == 1
    assert seen_roll and seen_roll[-1] == pytest.approx(15.0, abs=1e-4)
    obs = next(iter(sm._observations.values()))
    assert obs.roll_ccw_deg == pytest.approx(15.0, abs=1e-4)

    sp = tmp_path / "roll.json"
    sm.save(sp)
    sm2 = IncrementalSemanticMap.load(sp, sm.cfg)
    assert sm2._tickets[3].ticket.roll_ccw_deg == pytest.approx(15.0, abs=1e-4)
    assert next(iter(sm2._observations.values())).roll_ccw_deg == pytest.approx(15.0, abs=1e-4)


def test_sm9_carve_gates_single_decimation_lock_release_and_session_race(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM-9：fast_turn/is_dark/pitch/roll 拦截、单次抽稀、锁外计算与 _session_id 校验。"""
    import threading
    import backend.nav_semantic as nav_sem

    rng = np.random.default_rng(77)
    intr = PinholeIntrinsics(1080, 606, 303.75, 303.75, 540.0, 303.0)
    cfg = SemanticConfig(
        world_scale=1.0,
        carve_grace_s=1.0,
        carve_grace_kfs=1,
        carve_miss_threshold=2,
        carve_miss_kf_gap=1,
    )
    sm = IncrementalSemanticMap(cfg, session_id="s_carve")
    sm._poses[0] = _pose()
    sm._observations["prop_1"] = _make_box_obs(
        "prop_1", 0, label="green bottle", family="bottle", category="prop",
        x0=1.6, x1=1.8, y0=-0.1, y1=0.1, z0=-0.7, z1=-0.45, created_t=1.0,
    )
    sm.update_poses({}, force_rebuild=True)

    pts_empty_6k = _make_scene_pts(rng, box_xyz=None, n_floor=3000, n_wall=3000, wall_x=3.2)
    pts_empty_20k = _make_scene_pts(rng, box_xyz=None, n_floor=10000, n_wall=10000, wall_x=3.2)

    tear_lens: list[int] = []
    lock_free_in_tear: list[bool] = []
    lock_free_in_proj: list[bool] = []
    orig_tear = nav_sem.detect_stereo_tear
    orig_l2m = nav_sem._lvl_to_map_points

    def _probe_unlocked() -> bool:
        got = [False]

        def _t() -> None:
            if sm._lock.acquire(blocking=False):
                got[0] = True
                sm._lock.release()

        th = threading.Thread(target=_t)
        th.start()
        th.join(timeout=2.0)
        return got[0]

    def _spy_tear(pts_lvl, eye_h, *a, **kw):
        tear_lens.append(len(pts_lvl))
        lock_free_in_tear.append(_probe_unlocked())
        return orig_tear(pts_lvl, eye_h, *a, **kw)

    def _spy_l2m(*a, **kw):
        lock_free_in_proj.append(_probe_unlocked())
        return orig_l2m(*a, **kw)

    monkeypatch.setattr(nav_sem, "detect_stereo_tear", _spy_tear)
    monkeypatch.setattr(nav_sem, "_lvl_to_map_points", _spy_l2m)

    # 1) 门控直接跳过（不调 detect_stereo_tear，不累加 miss_kfs）
    T_nan_r = np.eye(4)
    T_nan_r[2, 1] = float("nan")
    assert sm.carve_free_space(10, pts_empty_6k, _pose(), intr, now_s=50.0, fast_turn=True) == 0
    assert sm.carve_free_space(11, pts_empty_6k, _pose(), intr, now_s=50.0, is_dark=True) == 0
    assert sm.carve_free_space(12, pts_empty_6k, _pose(pitch_deg=30.0), intr, now_s=50.0) == 0
    assert sm.carve_free_space(13, pts_empty_6k, _pose(roll_deg=25.0), intr, now_s=50.0) == 0
    assert sm.carve_free_space(14, pts_empty_6k, T_nan_r, intr, now_s=50.0) == 0
    assert tear_lens == [] and sm._observations["prop_1"].miss_kfs == []

    # 2) 单次抽稀：6000 <= 8000 不再 ::4；20000 > 8000 仅抽稀一次至 <= 8000（6667）
    assert sm.carve_free_space(20, pts_empty_6k, _pose(), intr, now_s=60.0, max_points=8000) == 0
    assert tear_lens == [6000]
    assert lock_free_in_tear == [True] and lock_free_in_proj and all(lock_free_in_proj)

    # 20000 点触发第 2 次穿透 -> 删除 prop_1，且抽稀后长度为 6667（非 1250）
    assert sm.carve_free_space(25, pts_empty_20k, _pose(), intr, now_s=65.0, max_points=8000) == 1
    assert tear_lens[-1] == 6667
    assert "prop_1" not in sm._observations

    # 3) 锁外期间 _session_id 切换 -> 不修改新会话同名 obs
    sm._observations["prop_2"] = _make_box_obs(
        "prop_2", 0, label="green bottle", family="bottle", category="prop",
        x0=1.6, x1=1.8, y0=-0.1, y1=0.1, z0=-0.7, z1=-0.45, created_t=1.0,
    )
    sm.update_poses({0: _pose()}, force_rebuild=True)

    def _race_tear(pts_lvl, eye_h, *a, **kw):
        sm.reset_session("s_carve_new")
        sm._poses[0] = _pose()
        sm._observations["prop_2"] = _make_box_obs(
            "prop_2", 0, label="green bottle", family="bottle", category="prop",
            x0=1.6, x1=1.8, y0=-0.1, y1=0.1, z0=-0.7, z1=-0.45, created_t=1.0,
        )
        return orig_tear(pts_lvl, eye_h, *a, **kw)

    monkeypatch.setattr(nav_sem, "detect_stereo_tear", _race_tear)
    assert sm.carve_free_space(30, pts_empty_6k, _pose(), intr, now_s=70.0) == 0
    assert sm.session_id == "s_carve_new" and sm._observations["prop_2"].miss_kfs == []


def test_save_returns_snapshot_revision_and_works_after_close_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """save() 返回快照锁内精确 revision，在 close_session() 后仍可落盘并清理临时文件。"""
    import json
    import backend.nav_semantic as nav_sem

    rng = np.random.default_rng(19)
    intr = PinholeIntrinsics(1080, 606, 303.75, 303.75, 540.0, 303.0)
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, min_points_for_vlm=1000), session_id="s_save")
    sm._poses[0] = _pose()
    sm._observations["obs_0"] = _make_box_obs("obs_0", 0)
    sm.update_poses({}, force_rebuild=True)
    snap_expected = sm.revision

    orig_write = nav_sem._write_atomic

    def _bump_during_write(path: Path, data: bytes) -> None:
        # 模拟锁外写盘期间并发提交推进了 revision
        with sm._lock:
            sm._revision += 5
        orig_write(path, data)

    p = tmp_path / "semantic_obbs.json"
    with monkeypatch.context() as mp:
        mp.setattr(nav_sem, "_write_atomic", _bump_during_write)
        saved_rev = sm.save(p)
    assert saved_rev == snap_expected
    assert sm.revision == snap_expected + 5
    assert [f.name for f in tmp_path.iterdir()] == ["semantic_obbs.json"]

    # close_session() 后拦截迟到 commit，但保留实体供 save() 落盘
    pts = _make_scene_pts(rng)
    tk = sm.try_reserve_keyframe(1, pts, _pose(2.0, 0.0), now_s=10.0, skip_novelty_gate=True)
    assert tk is not None
    sm.close_session()
    late = sm.commit_vlm_result(tk, [{"label": "stool", "category": "furniture", "bbox_2d": [400, 400, 600, 700]}], pts, intr, now_s=12.0)
    assert late["accepted"] is False and late["reason"] == "stale_session"
    assert len(sm.list_landmarks()) == 1
    p_closed = tmp_path / "closed.json"
    rev_closed = sm.save(p_closed)
    assert rev_closed == sm.revision
    data = json.loads(p_closed.read_text(encoding="utf-8"))
    assert len(data["entities"]) == 1 and data["session_id"].endswith("__closed")
    assert all(".tmp" not in f.name for f in tmp_path.iterdir())


def test_hazard_fingerprint_deterministic_and_sensitive() -> None:
    """SM-10：hazard_fingerprint() 不可变、确定性，对几何/高度/标签/blocks_nav/overhead 敏感，忽略普通家具。"""
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, hazard_min_kfs=2))
    assert sm.hazard_fingerprint() == ()
    assert isinstance(sm.hazard_fingerprint(), tuple)

    # 单帧硬危险不入指纹
    sm._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", kf_ids=[0, 1], hard_kf_ids=[0])
    assert sm.hazard_fingerprint() == ()

    # 满足 2 帧硬危险 -> 稳定且可哈希
    sm._entities["ent_1"] = _make_hazard_entity(entity_id="ent_1", kf_ids=[0, 1], hard_kf_ids=[0, 1])
    fp0 = sm.hazard_fingerprint()
    assert fp0 != () and fp0 == sm.hazard_fingerprint()
    assert isinstance(hash(fp0), int)

    # 添加非危险家具不改变指纹
    sm._entities["ent_2"] = _make_hazard_entity(entity_id="ent_2", label="wooden stool", kf_ids=[0, 1], hard_kf_ids=[0, 1])
    sm._entities["ent_2"].blocks_nav = False
    sm._entities["ent_2"].hazard_level = "none"
    assert sm.hazard_fingerprint() == fp0

    # 任意几何/标签/高度/开关变更均改变指纹
    for mut in (
        lambda e: e.center_map_world.__setitem__(0, e.center_map_world[0] + 0.05),
        lambda e: e.size_lwh.__setitem__(1, e.size_lwh[1] + 0.05),
        lambda e: e.footprint_map_world[0].__setitem__(0, e.footprint_map_world[0][0] + 0.05),
        lambda e: e.corners_8_map_world[0].__setitem__(2, e.corners_8_map_world[0][2] - 0.05),
        lambda e: setattr(e, "min_height_m", -0.20),
        lambda e: setattr(e, "label", "glass barrier"),
        lambda e: setattr(e, "blocks_nav", False),
        lambda e: setattr(e, "is_overhead", True),
    ):
        sm_m = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, hazard_min_kfs=2))
        e = _make_hazard_entity(entity_id="ent_1", kf_ids=[0, 1], hard_kf_ids=[0, 1])
        mut(e)
        sm_m._entities["ent_1"] = e
        assert sm_m.hazard_fingerprint() != fp0

    # NaN 值仍可哈希且自反相等
    sm._entities["ent_1"].min_height_m = float("nan")
    fp_nan = sm.hazard_fingerprint()
    assert fp_nan == sm.hazard_fingerprint()
    assert isinstance(hash(fp_nan), int)


def _make_textured_stereo_gray(
    h: int = 180,
    w: int = 320,
    disp_px: int = 12,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """生成带低中频平滑纹理与正水平视差的合成灰度双目对（下采样至 160×90 后仍具高对比度）。"""
    import cv2

    rng = np.random.default_rng(seed)
    pad = max(32, abs(int(disp_px)) + 8)
    raw_hi = rng.normal(0.0, 1.0, size=(h, w + 2 * pad)).astype(np.float32)
    raw_lo = rng.normal(0.0, 1.0, size=(h, w + 2 * pad)).astype(np.float32)
    hi = cv2.GaussianBlur(raw_hi, (0, 0), sigmaX=3.0, sigmaY=3.0)
    lo = cv2.GaussianBlur(raw_lo, (0, 0), sigmaX=10.0, sigmaY=10.0)
    hi = hi / (float(hi.std()) + 1e-6)
    lo = lo / (float(lo.std()) + 1e-6)
    base = np.clip(128.0 + 38.0 * hi + 28.0 * lo, 10.0, 245.0).astype(np.uint8)
    # 同一物理点在左目 xL、右目 xR = xL - disp_px（正视差）：right[:, xL - d] == left[:, xL]。
    left = base[:, pad : pad + w].copy()
    right = base[:, pad + disp_px : pad + disp_px + w].copy()
    return left, right


def test_stereo_lr_consistent_edges_and_occlusion() -> None:
    """左右目一致性门控：放行极小桩/双目纯平/正常视差/半眼遮挡，拦截大撕裂/整眼遮挡/异常输入。"""
    from neko_anyadance_body.backend.nav_online import stereo_lr_consistent

    # 异常形状 / None / 非有限值
    assert stereo_lr_consistent(None, None) == (False, 0.0)
    assert stereo_lr_consistent(np.zeros((180, 320), np.uint8), np.zeros((180, 319), np.uint8)) == (False, 0.0)
    assert stereo_lr_consistent(np.zeros((180, 320, 3), np.uint8), np.zeros((180, 320, 3), np.uint8)) == (False, 0.0)
    tiny_nan = np.zeros((4, 4), np.float32)
    tiny_nan[0, 0] = float("nan")
    assert stereo_lr_consistent(tiny_nan, np.zeros((4, 4), np.float32)) == (False, 0.0)

    # 极小单测桩与双眼纯平/全黑默认放行
    assert stereo_lr_consistent(np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)) == (True, 1.0)
    assert stereo_lr_consistent(np.zeros((180, 320), np.uint8), np.zeros((180, 320), np.uint8)) == (True, 1.0)
    assert stereo_lr_consistent(np.full((180, 320), 200, np.uint8), np.full((180, 320), 198, np.uint8)) == (True, 1.0)

    left, right = _make_textured_stereo_gray(180, 320, disp_px=12, seed=11)
    ok_full, score_full = stereo_lr_consistent(left, right)
    assert ok_full and score_full >= 0.85

    full_nan = left.astype(np.float32)
    full_nan[10, 10] = float("nan")
    assert stereo_lr_consistent(full_nan, right.astype(np.float32)) == (False, 0.0)

    # 大水平撕裂（~40° 偏航错帧）、越界负视差（roll +40 => xR = xL + 40）与越界大正视差（roll -80）-> 拦截
    ok_tear, score_tear = stereo_lr_consistent(left, np.roll(left, 110, axis=1))
    assert not ok_tear and score_tear < 0.55
    ok_neg, score_neg = stereo_lr_consistent(left, np.roll(left, 40, axis=1))
    assert not ok_neg and score_neg < 0.55
    ok_far, score_far = stereo_lr_consistent(left, np.roll(left, -80, axis=1))
    assert not ok_far and score_far < 0.55

    # 单眼 50% 局部遮挡（纯黑或独立噪声，左半或右半）-> 仍应放行
    rng = np.random.default_rng(99)
    for half in (slice(0, 160), slice(160, 320)):
        r_flat = right.copy()
        r_flat[:, half] = 0
        ok_hf, sc_hf = stereo_lr_consistent(left, r_flat)
        assert ok_hf and sc_hf >= 0.55
        r_noise = right.copy()
        r_noise[:, half] = rng.integers(0, 256, size=(180, 160), dtype=np.uint8)
        ok_hn, sc_hn = stereo_lr_consistent(left, r_noise)
        assert ok_hn and sc_hn >= 0.55

    # 单眼 100% 遮挡（纯黑/纯灰/独立噪声，右眼或左眼）-> 拦截
    assert stereo_lr_consistent(left, np.zeros_like(right)) == (False, 0.0)
    assert stereo_lr_consistent(np.zeros_like(left), right) == (False, 0.0)
    assert stereo_lr_consistent(left, np.full_like(right, 128)) == (False, 0.0)
    ok_rn, sc_rn = stereo_lr_consistent(left, rng.integers(0, 256, size=right.shape, dtype=np.uint8))
    assert not ok_rn and sc_rn < 0.55


def test_openvr_frame_timing_img_age_and_open_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenVRSensors：跨天纪元差下运行最小偏移计算 img_age_s、失败/复位清零，以及 open() 2 帧预热。"""
    import ctypes
    from types import SimpleNamespace
    from unittest import mock
    import neko_anyadance_body.backend.nav_online as nav_online
    from neko_anyadance_body.backend import openvr_mirror
    from neko_anyadance_body.backend.nav_online import OpenVRSensors

    class _Mat34(ctypes.Structure):
        _fields_ = [("m", (ctypes.c_float * 4) * 3)]
        def __getitem__(self, idx: int):
            return self.m[idx]

    class _Pose(ctypes.Structure):
        _fields_ = [
            ("mDeviceToAbsoluteTracking", _Mat34),
            ("eTrackingResult", ctypes.c_ulong),
            ("bPoseIsValid", ctypes.c_ubyte),
            ("bDeviceIsConnected", ctypes.c_ubyte),
        ]

    class _FrameTiming(ctypes.Structure):
        _fields_ = [
            ("m_nSize", ctypes.c_ulong),
            ("m_nFrameIndex", ctypes.c_ulong),
            ("m_flSystemTimeInSeconds", ctypes.c_double),
            ("m_HmdPose", _Pose),
        ]

    state: dict[str, object] = {
        "ok": True, "valid": True, "idx": 10, "ts": 13247.54,
    }
    now = [708188.82]  # 与 ft_ts 相差 ~694,941.28 s（约 8 天）

    def _get_ft(ptr, frames_ago: int) -> bool:
        ft = ptr._obj
        if int(ft.m_nSize) != ctypes.sizeof(_FrameTiming):
            return False
        ft.m_nFrameIndex = int(state["idx"])  # type: ignore[arg-type]
        ft.m_flSystemTimeInSeconds = float(state["ts"])  # type: ignore[arg-type]
        ft.m_HmdPose.bDeviceIsConnected = 1
        ft.m_HmdPose.bPoseIsValid = int(bool(state["valid"]))
        ft.m_HmdPose.eTrackingResult = 200
        for i in range(3):
            for j in range(4):
                ft.m_HmdPose.mDeviceToAbsoluteTracking.m[i][j] = 1.0 if i == j else 0.0
        return bool(state["ok"])

    class _Eye:
        def __init__(self, img: np.ndarray | None = None, *, raise_map: bool = False) -> None:
            self.desc = {"Width": 32, "Height": 24}
            self.gpu_size = (32, 24)
            self.img = np.zeros((4, 4, 3), np.uint8) if img is None else img
            self.map_calls = 0
            self.raise_map = raise_map
        def snapshot(self) -> None:
            pass
        def downsample(self) -> None:
            pass
        def flush(self) -> None:
            pass
        def map_rgb(self):
            self.map_calls += 1
            if self.raise_map:
                raise RuntimeError("warmup boom")
            return self.img
        def close(self) -> None:
            pass

    fake_comp = SimpleNamespace(
        getTrackingSpace=lambda: 1,
        function_table=SimpleNamespace(getFrameTiming=_get_ft),
    )
    fake_vr = SimpleNamespace(
        Compositor_FrameTiming=_FrameTiming,
        TrackingUniverseStanding=1,
        TrackingResult_Running_OK=200,
        Eye_Left=0,
        Eye_Right=1,
    )
    s = OpenVRSensors(clock=lambda: now[0])
    s._vr = fake_vr
    s._compositor = fake_comp
    left_eye, right_eye = _Eye(), _Eye()
    s._eyes = [left_eye, right_eye]

    # 1) 首帧初始化运行最小偏移 -> img_age_s = 0
    assert s.read_stereo_rgb() is not None
    assert s.last_stereo_img_age_s == pytest.approx(0.0, abs=1e-9)
    assert s.last_stereo_ft_ts == pytest.approx(13247.54, abs=1e-9)
    init_off = s._ft_clock_offset
    assert init_off is not None and init_off > 600000.0

    # 2) 延迟帧（now +0.08, ft_ts +0.02）-> age = +0.06
    now[0] += 0.08
    state.update({"idx": 11, "ts": 13247.56})
    assert s.read_stereo_rgb() is not None
    assert s.last_stereo_img_age_s == pytest.approx(0.06, abs=1e-6)
    assert s.last_stereo_ft_ts == pytest.approx(13247.56, abs=1e-9)

    # 3) 复用同一合成器帧（now +0.02, ft 未推进但未超时）-> age = +0.08
    now[0] += 0.02
    assert s.read_stereo_rgb() is not None
    assert s.last_stereo_img_age_s == pytest.approx(0.08, abs=1e-6)

    # 4) 更新鲜帧拉低运行最小偏移 -> age 归 0
    now[0] += 0.01
    state.update({"idx": 12, "ts": 13247.69})
    assert s.read_stereo_rgb() is not None
    assert s.last_stereo_img_age_s == pytest.approx(0.0, abs=1e-9)
    assert s._ft_clock_offset is not None and s._ft_clock_offset < init_off
    saved_off = s._ft_clock_offset

    # 5) 倒退帧：拒掉且不污染 _ft_clock_offset，并清空 last_stereo_*
    state.update({"idx": 9, "ts": 13248.0})
    assert s.read_stereo_rgb() is not None
    assert s.last_stereo_rotation is None
    assert s.last_stereo_img_age_s is None
    assert s.last_stereo_ft_ts is None
    assert s._ft_clock_offset == saved_off

    # 6) 无效位姿与 map_rgb=None 均清空 last_stereo_*
    state.update({"idx": 13, "ts": 13247.70, "valid": True})
    assert s.read_stereo_rgb() is not None and s.last_stereo_img_age_s is not None
    state.update({"idx": 14, "ts": 13247.71, "valid": False})
    assert s.read_stereo_rgb() is not None
    assert s.last_stereo_img_age_s is None and s.last_stereo_ft_ts is None

    state.update({"idx": 15, "ts": 13247.72, "valid": True})
    assert s.read_stereo_rgb() is not None and s.last_stereo_img_age_s is not None
    right_eye.img = None
    assert s.read_stereo_rgb() is None
    assert s.last_stereo_img_age_s is None and s.last_stereo_ft_ts is None
    right_eye.img = np.zeros((4, 4, 3), np.uint8)

    # 7) monkeypatch _capture_frame_timing_rotation 不应泄漏上一次 _ft_last_age_s
    assert s.read_stereo_rgb() is not None and s.last_stereo_img_age_s is not None
    rot_stub = np.eye(3, dtype=float)
    with mock.patch.object(s, "_capture_frame_timing_rotation", return_value=rot_stub):
        assert s.read_stereo_rgb() is not None
    assert s.last_stereo_rotation is rot_stub
    assert s.last_stereo_img_age_s is None and s.last_stereo_ft_ts is None

    # 8) rebuild_eyes / close 清空偏移与字段
    s._system = SimpleNamespace(
        getEyeToHeadTransform=lambda e: [[0.0, 0.0, 0.0, -0.063 if e == 0 else 0.063]] * 3
    )
    s._device = s._context = None
    assert s.read_stereo_rgb() is not None and s._ft_clock_offset is not None
    assert s.rebuild_eyes(recreate_device=False) is False
    assert s.last_stereo_img_age_s is None and s.last_stereo_ft_ts is None and s._ft_clock_offset is None

    s._eyes = [left_eye, right_eye]
    assert s.read_stereo_rgb() is not None and s._ft_clock_offset is not None
    s.close()
    assert s.last_stereo_img_age_s is None and s.last_stereo_ft_ts is None and s._ft_clock_offset is None

    # 9) open() 丢弃 2 帧预热并复位 FT 状态；异常时静默中止不阻断 open()
    class _Sys:
        def getEyeToHeadTransform(self, e: int):
            return [[0.0, 0.0, 0.0, -0.063 if e == 0 else 0.063]] + [[0.0] * 4] * 2

    open_vr = SimpleNamespace(
        isHmdPresent=lambda: True,
        isRuntimeInstalled=lambda: True,
        VRApplication_Background=1,
        Eye_Left=0,
        Eye_Right=1,
        k_unMaxTrackedDeviceCount=2,
        TrackedDevicePose_t=_Pose,
        Compositor_FrameTiming=_FrameTiming,
        TrackingUniverseStanding=1,
        TrackingResult_Running_OK=200,
        init=lambda app: _Sys(),
        VRCompositor=lambda: fake_comp,
        shutdown=lambda: None,
    )
    created: list[_Eye] = []
    sleeps: list[float] = []

    def _mk_eye(*_a, **_kw) -> _Eye:
        e = _Eye()
        created.append(e)
        return e

    monkeypatch.setitem(sys.modules, "openvr", open_vr)
    monkeypatch.setattr(openvr_mirror, "create_device", lambda: (None, None))
    monkeypatch.setattr(openvr_mirror, "MirrorEye", _mk_eye)
    monkeypatch.setattr(openvr_mirror, "projection_intrinsics", lambda *a, **kw: (300.0, 300.0, 16.0, 12.0))
    monkeypatch.setattr(nav_online.time, "sleep", lambda dt: sleeps.append(float(dt)))

    s_open = OpenVRSensors(clock=lambda: now[0])
    s_open.open()
    try:
        assert [e.map_calls for e in created] == [2, 2]
        assert len(sleeps) == 1 and sleeps[0] == pytest.approx(0.015)
        assert s_open.last_stereo_rotation is None
        assert s_open.last_stereo_img_age_s is None
        assert s_open.last_stereo_ft_ts is None
        assert s_open._ft_last_key is None
        assert s_open._ft_clock_offset is None
    finally:
        s_open.close()

    created_err: list[_Eye] = []

    def _mk_eye_err(*_a, **_kw) -> _Eye:
        e = _Eye(raise_map=True)
        created_err.append(e)
        return e

    monkeypatch.setattr(openvr_mirror, "MirrorEye", _mk_eye_err)
    s_err = OpenVRSensors(clock=lambda: now[0])
    s_err.open()
    try:
        assert created_err[0].map_calls == 1
        assert s_err._ft_clock_offset is None
    finally:
        s_err.close()


def test_fast_turn_threshold_split_hmd_vs_frame_timing() -> None:
    """frame_timing 锁帧下 fast_turn 阈值放宽至 max(kf_defer_dps, 180)，hmd 维持 kf_defer_dps，policy 不变。"""
    from neko_anyadance_body.backend.nav_online import KeyframePolicy, OnlineNavConfig, OnlineNavigator

    cfg = OnlineNavConfig(kf_defer_dps=45.0, loop_closure=False, stereo_prewarm=False)
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test", cfg=cfg,
    )
    nav._reset()
    pts = np.zeros((1, 3), np.float32)
    g = np.zeros((4, 4), np.uint8)
    T = np.eye(4, dtype=float)

    cases = [
        ("hmd", 45.0, False),
        ("hmd", 45.1, True),
        ("hmd", -60.0, True),
        ("hmd", 150.0, True),
        ("hmd", float("nan"), True),
        ("hmd", float("inf"), True),
        ("frame_timing", 45.0, False),
        ("frame_timing", 60.0, False),
        ("frame_timing", 150.0, False),
        ("frame_timing", 180.0, False),
        ("frame_timing", 180.1, True),
        ("frame_timing", -200.0, True),
        ("frame_timing", float("nan"), True),
        ("frame_timing", float("-inf"), True),
    ]
    for i, (src, rate, expected) in enumerate(cases):
        nav._commit_keyframe(i, pts, T, None, float(i), "new", None, None, None, (g, g),
                             yaw_rate_dps=rate, rot_src=src)
        assert nav._pending[-1][1][10] is expected, (src, rate, expected)

    # 显式配置更高 kf_defer_dps 时尊重更高值
    nav_hi = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(kf_defer_dps=240.0, loop_closure=False, stereo_prewarm=False),
    )
    nav_hi._reset()
    nav_hi._commit_keyframe(0, pts, T, None, 0.0, "new", None, None, None, (g, g),
                            yaw_rate_dps=200.0, rot_src="frame_timing")
    nav_hi._commit_keyframe(1, pts, T, None, 1.0, "new", None, None, None, (g, g),
                            yaw_rate_dps=250.0, rot_src="frame_timing")
    assert nav_hi._pending[0][1][10] is False
    assert nav_hi._pending[1][1][10] is True

    # KeyframePolicy.decide() 仍在 45°/s 推迟
    pol = KeyframePolicy(OnlineNavConfig(kf_defer_dps=45.0, kf_defer_max_s=1.0, kf_turn_deg=5.0))
    assert pol.decide(0.0, np.zeros(2), 0.0, 0.0) == "new"
    assert pol.decide(0.2, np.zeros(2), math.radians(20.0), 60.0) is None
    assert pol.deferred == 1


def test_lr_mismatch_skips_keyframe_keeps_stereo_alive_and_undoes(monkeypatch: pytest.MonkeyPatch) -> None:
    """解耦与内联路径遇到左右目撕裂/整眼遮挡时：保持 _stereo_at/_near 更新、撤销策略并跳过关键帧入队。"""
    import threading
    import neko_anyadance_body.backend.nav_online as nav_online
    from neko_anyadance_body.backend.nav_online import KeyframePolicy, OnlineNavConfig, OnlineNavigator

    left, right = _make_textured_stereo_gray(180, 320, disp_px=12, seed=21)
    bad_right = np.zeros_like(right)

    class _FakeMatcher:
        def describe(self) -> dict[str, str]:
            return {"kind": "sgbm"}
        def compute(self, l_img: np.ndarray, r_img: np.ndarray) -> np.ndarray:
            return np.zeros(l_img.shape[:2], dtype=np.float32)

    extract_calls = [0]
    monkeypatch.setattr(nav_online, "stereo_points", lambda *_a, **_kw: np.zeros((1, 3), np.float32))
    monkeypatch.setattr(nav_online, "near_obstacle", lambda *_a, **_kw: (True, 42))
    monkeypatch.setattr(nav_online, "local_clearance", lambda *_a, **_kw: (0.4, 2.0, 2.0))
    monkeypatch.setattr(nav_online, "extract_features",
                        lambda *_a, **_kw: (extract_calls.__setitem__(0, extract_calls[0] + 1), None)[1])

    # 1) 解耦路径 _stereo_worker_loop
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(decoupled=True, stereo_prewarm=False, stereo_min_period_s=0.0, loop_closure=True),
        clock=lambda: 20.0,
    )
    nav._reset()
    monkeypatch.setattr(nav, "_make_matcher", lambda *_a, **_kw: _FakeMatcher())
    T = np.eye(4, dtype=float)
    bad_job = (7, 12.5, left, bad_right, None, None, np.eye(3), 300.0, 160.0, 90.0, 0.126,
               "new", T, 1.0, 0.0, "frame_timing", (0.01, False), 0, 0.02, 13247.0)
    nav._stereo_q.put_nowait(bad_job)

    orig_get = nav._stereo_q.get
    get_count = [0]

    def _stop_after_one(timeout: float = 0.1):
        if get_count[0] >= 1:
            nav._stop.set()
            import queue as _q
            raise _q.Empty
        get_count[0] += 1
        return orig_get(timeout=timeout)

    monkeypatch.setattr(nav._stereo_q, "get", _stop_after_one)
    nav._stereo_worker_loop()

    assert nav._stereo_at == pytest.approx(12.5)
    assert nav._near is True and nav._near_pts == 42
    assert nav._kf_lr_mismatch_skipped == 1
    assert nav._policy_undo_seq == 7
    assert nav._kf_next_id == 0
    assert nav._pending == []
    assert extract_calls[0] == 0
    assert nav.status()["kf_lr_mismatch_skipped"] == 1

    # 下一帧正常双目 -> 正常入队并透传 img_age_s / ft_ts
    nav._stop.clear()
    get_count[0] = 0
    good_job = (8, 13.0, left, right, None, None, np.eye(3), 300.0, 160.0, 90.0, 0.126,
                "new", T, 1.5, 0.0, "frame_timing", (0.01, False), 0, 0.04256, 13247.54321)
    nav._stereo_q.put_nowait(good_job)
    nav._stereo_worker_loop()
    assert nav._kf_next_id == 1
    assert nav._kf_lr_mismatch_skipped == 1
    assert len(nav._pending) == 1
    item = nav._pending[0][1]
    assert item[0] == 0 and item[11] == "frame_timing"
    assert item[14] == pytest.approx(0.04256)
    assert item[15] == pytest.approx(13247.54321)
    assert extract_calls[0] == 1

    # 2) 内联路径 decoupled=False
    undo_calls = [0]
    orig_undo = KeyframePolicy.undo
    monkeypatch.setattr(KeyframePolicy, "undo",
                        lambda self_p: (undo_calls.__setitem__(0, undo_calls[0] + 1), orig_undo(self_p))[1])

    done_ev = threading.Event()
    nav_holder: list[OnlineNavigator] = []
    t_now = [0.0]

    def _clk() -> float:
        t_now[0] += 0.02
        return t_now[0]

    class _InlineSensors:
        fx = 300.0; cx = 160.0; cy = 90.0; baseline_m = 0.126; size = (320, 180)
        def __init__(self) -> None:
            self.calls = 0
            self.last_stereo_rotation: np.ndarray | None = None
            self.last_stereo_img_age_s: float | None = None
            self.last_stereo_ft_ts: float | None = None
        def open(self) -> dict[str, object]:
            return {"size": [320, 180], "fx": 300.0, "cx": 160.0, "cy": 90.0, "baseline_m": 0.126}
        def hmd_rotation(self) -> np.ndarray:
            return np.eye(3, dtype=float)
        def read_stereo(self):
            self.calls += 1
            self.last_stereo_rotation = np.eye(3, dtype=float)
            self.last_stereo_img_age_s = 0.015
            self.last_stereo_ft_ts = 100.25
            if self.calls == 1:
                return left, bad_right
            if self.calls == 2:
                return left, right
            done_ev.set()
            if nav_holder:
                nav_holder[0]._stop.set()
            return None
        def close(self) -> None:
            pass

    monkeypatch.setattr(nav_online, "make_stereo_backend", lambda *_a, **_kw: _FakeMatcher())
    nav_in = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(decoupled=False, loop_closure=False, pose_hz=100.0,
                            stereo_period_s=0.01, stereo_prewarm=False, stereo_backend="sgbm"),
        sensors_factory=_InlineSensors, clock=_clk,
    )
    nav_holder.append(nav_in)
    nav_in._reset()
    nav_in._started_at = 0.0
    th = threading.Thread(target=nav_in._perception_loop, daemon=True)
    th.start()
    assert done_ev.wait(timeout=3.0)
    th.join(timeout=3.0)
    assert nav_in._kf_lr_mismatch_skipped == 1
    assert undo_calls[0] == 1
    assert nav_in._near is True and nav_in._stereo_at is not None
    kf_items = [it for kd, it in nav_in._pending if kd == "kf"]
    assert len(kf_items) == 1
    # 首帧被拦截不占号。与异步路径一致，第一张有效帧可以作为轨迹锚点。
    assert kf_items[0][0] == nav_in._last_committed_kf == 0
    assert nav_in._kf_next_id == 1
    assert kf_items[0][14] == pytest.approx(0.015)
    assert kf_items[0][15] == pytest.approx(100.25)


def test_events_and_meta_final_record_img_age_and_lr_mismatch(tmp_path: Path) -> None:
    """events.jsonl（建图主链与停机 backlog 补写）写入 img_age_s/ft_ts；meta['final'] 与 status 含 kf_lr_mismatch_skipped。"""
    import json
    from unittest import mock
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator, SessionRecorder

    rec_dir = tmp_path / "sess"
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(loop_closure=False, stereo_prewarm=False,
                            map_min_interval_s=10.0, map_max_kf_per_batch=8),
    )
    nav._reset()
    nav._kf_lr_mismatch_skipped = 3
    rec = SessionRecorder(rec_dir, 10e6, {"test": True}, images=False)
    nav.recorder = rec
    pts = np.zeros((1, 3), np.float32)
    g = np.zeros((4, 4), np.uint8)
    T = np.eye(4, dtype=float)

    nav._commit_keyframe(0, pts, T, None, 1.0, "new", None, None, None, (g, g),
                         rot_src="frame_timing", img_age_s=0.03126, ft_ts=13247.54326)
    nav._commit_keyframe(1, pts, T, None, 2.0, "new", None, None, None, (g, g),
                         rot_src="hmd")
    nav._commit_keyframe(2, pts, T, None, 3.0, "new", None, None, None, (g, g),
                         rot_src="frame_timing", img_age_s=float("nan"), ft_ts=float("inf"))
    # 旧 9 元组兼容
    nav._pending.append(("kf", (3, pts, T, 0.0, None, 4.0, False, None, None)))

    nav._map_event.set()
    orig_flush = rec.flush
    with mock.patch.object(nav.mapper, "add_keyframe"),          mock.patch.object(rec, "flush", side_effect=lambda: (orig_flush(), nav._stop.set())):
        nav._mapping_loop()

    # 塞入 1 条 backlog 帧，由 _stop_session -> _finalize_stopped_session 补写
    nav._pending.append(("kf", (4, pts, T, 0.0, None, 5.0, False, None, None,
                                None, False, "frame_timing", (0.0, False), 0, 0.08764, 13248.00001)))
    assert nav.status()["kf_lr_mismatch_skipped"] == 3
    nav._stop_session(0.5)

    meta = json.loads((rec_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["final"]["kf_lr_mismatch_skipped"] == 3

    evs = [json.loads(line) for line in (rec_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    kf_evs = [e for e in evs if e["kind"] == "kf"]
    for e in kf_evs:
        json.dumps(e, allow_nan=False)
    assert [(e["k"], e["img_age_s"], e["ft_ts"]) for e in kf_evs] == [
        (0, 0.0313, 13247.5433),
        (1, None, None),
        (2, None, None),
        (3, None, None),
        (4, 0.0876, 13248.0),
    ]
    nav._reset()
    assert nav.status()["kf_lr_mismatch_skipped"] == 0


def test_semantic_decor_prop_co_exclude_and_q_score_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """同帧 decor 与 prop 写入 _co_exclude；q_score 1.6m 内不额外加分并加重裁切惩罚，且透传 clipped。"""
    import backend.nav_semantic as nav_sem
    from backend.nav_obb import OBB3D
    from backend.nav_semantic import CoverageTicket, LocalObservation

    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0, max_obs_per_entity=1))
    sm._poses[10] = _pose(0.0, 0.0)
    sm._poses[20] = _pose(0.0, 0.0)
    sm._poses[30] = _pose(0.0, 0.0)

    def _box(x0: float, x1: float, y0: float, y1: float) -> list[list[float]]:
        return [
            [x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0],
            [x0, y0, 0.8], [x1, y0, 0.8], [x1, y1, 0.8], [x0, y1, 0.8],
        ]

    def _add(oid: str, kf: int, lbl: str, cat: str, x0: float, y0: float, q: float = 0.5) -> None:
        sm._observations[oid] = LocalObservation(
            obs_id=oid, kf_id=kf, frame_yaw_deg=0.0, pitch_up_deg=0.0, floor_z=0.0,
            label=lbl, canonical_family=lbl, category=cat, fit_mode="solid_obb",
            hazard_level="none", blocks_nav=False, coverage=0.8, quality_score=q,
            clipped=False, cam_dist_m=2.0, created_t=float(kf),
            local_corners_lvl_world=_box(x0, x0 + 0.8, y0, y0 + 0.8),
            local_size_lwh=[0.8, 0.8, 0.8], local_pts_lvl_world=[], local_z_lvl_range=[0.0, 0.8],
        )

    _add("d10", 10, "star decor", "decor", 0.0, 0.0, q=0.4)
    _add("p10", 10, "crate prop", "prop", 1.5, 0.0, q=0.8)
    sm._rebuild_entities_locked()
    assert ("d10", "p10") in sm._co_exclude

    # 淘汰 d10 后互斥关系传播到 d20
    _add("d20", 20, "star decor", "decor", 0.02, 0.0, q=1.2)
    sm._rebuild_entities_locked()
    assert ("d20", "p10") in sm._co_exclude
    # 即便把 d20 拖到 p10 正上方也不得合并
    sm._observations["d20"].local_corners_lvl_world = _box(1.5, 2.3, 0.0, 0.8)
    sm._rebuild_entities_locked()
    assert len(sm._entities) == 2

    # q_score：2.5m 完整框应高于 0.9m 贴脸裁切框；且 _rebuild_entities_locked 透传 clipped
    intr = PinholeIntrinsics(720, 405, 300.0, 300.0, 360.0, 202.5)
    pts = np.zeros((10, 3), np.float32)

    def _fake_extract(landmarks, *_a, **_kw):
        lm = landmarks[0]
        dist = float(lm["_dist"])
        obb = OBB3D(
            center_xyz=(dist, 0.0, 0.4), size_lwh=(1.0, 1.0, 0.8), yaw_rad=0.0,
            corners_8=_box(dist - 0.5, dist + 0.5, -0.5, 0.5),
            footprint_4=[[dist - 0.5, -0.5], [dist + 0.5, -0.5], [dist + 0.5, 0.5], [dist - 0.5, 0.5]],
            height_above_floor_range=(0.0, 0.8), point_count=50, coverage_ratio=0.9, fit_mode="solid_obb",
        )
        return [(lm, obb, np.zeros((5, 3), np.float32))], [], {"floor_z": 0.0}

    seen_clipped: dict[str, bool] = {}
    orig_merge = nav_sem.merge_map_obbs

    def _spy_merge(items, **kw):
        for it in items:
            seen_clipped[it["obs_id"]] = it["clipped"]
        return orig_merge(items, **kw)

    monkeypatch.setattr(nav_sem, "extract_frame_obbs", _fake_extract)
    monkeypatch.setattr(nav_sem, "merge_map_obbs", _spy_merge)
    sm2 = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
    sm2._poses[1] = _pose(0.0, 0.0)
    sm2._poses[2] = _pose(0.0, 0.0)
    tk1 = CoverageTicket(sm2._session_id, 1, 1.0, False, 0.9, np.zeros((1, 2), np.float32))
    tk2 = CoverageTicket(sm2._session_id, 2, 2.0, False, 0.9, np.zeros((1, 2), np.float32))
    sm2.commit_vlm_result(tk1, [{"label": "coffee table", "category": "furniture", "bbox_2d": [0, 100, 300, 500], "_dist": 0.9}], pts, intr, now_s=1.0)
    sm2.commit_vlm_result(tk2, [{"label": "coffee table", "category": "furniture", "bbox_2d": [300, 200, 600, 500], "_dist": 2.5}], pts, intr, now_s=2.0)
    by_kf = {o.kf_id: o for o in sm2._observations.values()}
    assert by_kf[1].clipped is True and by_kf[2].clipped is False
    assert by_kf[2].quality_score > by_kf[1].quality_score
    assert seen_clipped[by_kf[1].obs_id] is True and seen_clipped[by_kf[2].obs_id] is False


def test_semantic_rejection_counters_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """commit_vlm_result 统计 VLM 原始框数与聚合 rejected_reasons；reset_session 清零。"""
    import backend.nav_semantic as nav_sem
    from backend.nav_semantic import CoverageTicket

    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
    sm._poses[1] = _pose(0.0, 0.0)
    sm._poses[2] = _pose(0.0, 0.0)
    intr = PinholeIntrinsics(720, 405, 300.0, 300.0, 360.0, 202.5)
    pts = np.zeros((10, 3), np.float32)

    batches = [
        ([], [{"label": "a", "reason": "too_far"}, {"label": "b", "reason": "same_frame_nms_dup(ios=0.82)"}], {"floor_z": 0.0}),
        ([], [{"label": "c", "reason": "same_frame_nms_dup(ios=0.71)"}], {"floor_z": 0.0}),
    ]
    idx = [0]

    def _fake_extract(*_a, **_kw):
        out = batches[idx[0]]
        idx[0] += 1
        return out

    monkeypatch.setattr(nav_sem, "extract_frame_obbs", _fake_extract)
    tk1 = CoverageTicket(sm._session_id, 1, 1.0, False, 0.9, np.zeros((1, 2), np.float32))
    tk2 = CoverageTicket(sm._session_id, 2, 2.0, False, 0.9, np.zeros((1, 2), np.float32))
    sm.commit_vlm_result(tk1, [{"label": "a", "bbox_2d": [100, 100, 200, 200]}] * 3, pts, intr, now_s=1.0)
    sm.commit_vlm_result(tk2, [{"label": "c", "bbox_2d": [100, 100, 200, 200]}] * 2, pts, intr, now_s=2.0)

    st = sm.status()
    assert st["vlm_landmarks_total"] == 5
    assert st["rejected_total"] == 3
    assert st["rejected_reasons"] == {"too_far": 1, "same_frame_nms_dup": 2}

    sm.reset_session("s_new")
    st2 = sm.status()
    assert st2["vlm_landmarks_total"] == 0
    assert st2["rejected_total"] == 0
    assert st2["rejected_reasons"] == {}


def test_explore_skips_close_frontiers_and_scans_when_all_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """explore 跳过 < MIN_EXPLORE_DIST_M 的贴脸前沿，避免 0.18m arrived->replan 活锁；全贴脸时触发 frontier_too_close。"""
    import neko_anyadance_body.backend.nav_mapping as nm
    from neko_anyadance_body.backend.nav_mapping import Frontier, KeyframeGridMapper, MapperConfig, NavSession

    # 铺一块密集 4.4x4.0 m 平地（确保每 0.1m 格 >= min_pts）
    gx, gy = np.meshgrid(np.linspace(0.2, 4.5, 110), np.linspace(-2.0, 2.0, 100))
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.73, dtype=np.float32)]).astype(np.float32)
    mapper = KeyframeGridMapper(MapperConfig(world_scale=1.0))
    mapper.add_keyframe(0, pts, np.eye(4, dtype=float))

    now = [0.0]
    sess = NavSession(mapper, radius_m=0.25, clock=lambda: now[0])
    est = {"state": "localized", "xy": (1.5, 0.0), "theta": 0.0}

    # 1) 同时存在 0.18m 贴脸前沿和 1.6m 远前沿 -> 跳过 0.18m，选 1.6m
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [
            Frontier((1.68, 0.0), 0.18, 0.8),
            Frontier((3.10, 0.0), 1.60, 1.0),
        ],
    )
    sess.explore()
    info = sess.on_map_update(est)
    assert info["accepted"] is True
    assert sess.goal_xy() == pytest.approx((3.10, 0.0), abs=1e-3)

    # 2) 全部前沿 < MIN_EXPLORE_DIST_M -> 返回 frontier_too_close，不发瞬到路径，并在 STALL_S 后原地扫视
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [Frontier((1.68, 0.0), 0.18, 0.8)],
    )
    info2 = sess.on_map_update(est)
    assert info2["accepted"] is False
    assert info2["reason"] == "frontier_too_close"
    assert sess.mode == "explore" and sess.goal_xy() is None
    st0 = sess.step(est)
    assert st0["state"] == "blocked" and st0["reason"] == "frontier_too_close"
    now[0] += sess.STALL_S + 0.1
    st1 = sess.step(est)
    assert st1["state"] == "stalled_scan" and st1["turn_rate"] != 0.0


def test_dashboard_visible_skips_keyframes_and_blocks_drive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """SteamVR Dashboard 打开时跳过双目/关键帧入图并清近距，控制环以 dashboard_visible 停车。"""
    import json
    import threading
    from types import SimpleNamespace
    import neko_anyadance_body.backend.nav_online as nav_online
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator, OpenVRSensors, SessionRecorder

    # 1) OpenVRSensors.is_dashboard_visible 读 VROverlay().isDashboardVisible()，异常安全，close 清空
    vis = [True]
    s = OpenVRSensors()
    assert s.is_dashboard_visible() is False
    s._system = object()
    s._vr = SimpleNamespace(VROverlay=lambda: SimpleNamespace(isDashboardVisible=lambda: vis[0]))
    assert s.is_dashboard_visible() is True
    vis[0] = False
    assert s.is_dashboard_visible() is False
    s._overlay = SimpleNamespace(isDashboardVisible=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert s.is_dashboard_visible() is False
    s.close()
    assert s._overlay is None and s.is_dashboard_visible() is False

    # 2) _perception_loop：前 2 拍 Dashboard=True（不入 _stereo_q、清 _near、计 _kf_dashboard_skipped），第 3 拍关闭恢复
    done_ev = threading.Event()
    nav_holder: list[OnlineNavigator] = []
    t_now = [0.0]

    def _clk() -> float:
        t_now[0] += 0.05
        return t_now[0]

    class _DashSensors:
        fx = 300.0; cx = 16.0; cy = 12.0; baseline_m = 0.126; size = (32, 24)
        def __init__(self) -> None:
            self.calls = 0
            self.last_stereo_rotation = None
        def open(self) -> dict[str, object]:
            return {"size": [32, 24], "fx": 300.0, "cx": 16.0, "cy": 12.0, "baseline_m": 0.126}
        def hmd_rotation(self) -> np.ndarray:
            return np.eye(3, dtype=float)
        def is_dashboard_visible(self) -> bool:
            return self.calls <= 2
        def read_stereo(self):
            self.calls += 1
            if self.calls == 2 and nav_holder:
                # 在 Dashboard=True 期间校验 _near 被清零且 _control_step 报 dashboard_visible
                nav = nav_holder[0]
                assert nav._near is False and nav._near_pts == 0
                assert nav._stereo_q.empty()
                assert nav.status()["dashboard_visible"] is True
            if self.calls <= 3:
                z = np.zeros((24, 32), np.uint8)
                return z, z
            done_ev.set()
            if nav_holder:
                nav_holder[0]._stop.set()
            return None
        def close(self) -> None:
            pass

    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(decoupled=True, loop_closure=False, pose_hz=100.0, stereo_period_s=0.01, stereo_prewarm=False),
        sensors_factory=_DashSensors, clock=_clk,
    )
    nav_holder.append(nav)
    nav._reset()
    nav._started_at = 0.0
    nav._near, nav._near_pts = True, 9999
    rec_dir = tmp_path / "sess"
    nav.recorder = SessionRecorder(rec_dir, 10e6, {"test": True}, images=False)
    th = threading.Thread(target=nav._perception_loop, daemon=True)
    th.start()
    assert done_ev.wait(timeout=3.0)
    th.join(timeout=3.0)

    assert nav._kf_dashboard_skipped == 2
    assert nav._dashboard_visible is False
    assert nav._stereo_q.qsize() == 1  # 仅第 3 拍（Dashboard=False）入队
    assert nav.status()["kf_dashboard_skipped"] == 2

    # 3) _control_tick 在 _dashboard_visible=True 且无双目帧时优先报 dashboard_visible 而非 stereo_stale
    nav._dashboard_visible = True
    nav._stereo_at = None
    nav.session.mode = "goto"
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._control_tick(10.0)
    assert nav._drive_block == "dashboard_visible"

    nav._stop_session(0.5)
    meta = json.loads((rec_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["final"]["kf_dashboard_skipped"] == 2


def test_align_landmark_updates_last_step_on_arrived_and_arrived_view() -> None:
    """align_landmark 收敛到 arrived / arrived_view 时必须同步覆盖 _last_step，不残留陈旧 turn_rate。"""
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    turns: list[float] = []
    stops: list[int] = []
    block_reason: list[str | None] = [None]
    nav = OnlineNavigator(
        motion_history=lambda: [],
        send_move=lambda _f, _ms: None,
        send_turn=turns.append,
        stop_motion=lambda: stops.append(1),
        drive_block_reason=lambda: block_reason[0],
        cfg=OnlineNavConfig(loop_closure=False, control_hz=10.0),
    )
    nav.session.mode = "idle"
    nav._last_step = {"state": "arrived", "reason": "ok", "forward": 0.0, "turn_rate": 0.0}
    nav._active_landmark = {
        "label": "sofa", "state": "approaching",
        "entity_xy_world": [0.0, 2.0], "view_yaw_deg": 90.0,
    }
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]

    # 未对齐 -> align_landmark
    nav._control_tick(1.0)
    assert nav._last_step["state"] == "align_landmark"
    assert nav._last_step["turn_rate"] != 0.0
    assert len(turns) == 1

    # 对齐完成（误差 5° <= 12°）-> act 与 _last_step 同步置 arrived，turn_rate 归零并触发 _halt
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": np.deg2rad(85.0), "sigma_m": 0.2}  # type: ignore[method-assign]
    nav._moving = True
    stops.clear()
    nav._control_tick(1.1)
    assert nav._active_landmark["state"] == "arrived"
    assert nav._last_step == {"state": "arrived", "reason": "sofa", "forward": 0.0, "turn_rate": 0.0}
    assert nav._moving is False and len(turns) == 1 and len(stops) >= 1

    # 对齐期间驱动被阻断 -> act 与 _last_step 同步置 arrived_view，turn_rate 归零并触发 _halt
    nav._active_landmark = {
        "label": "lamp", "state": "approaching",
        "entity_xy_world": [0.0, 2.0], "view_yaw_deg": 90.0,
    }
    nav._last_step = {"state": "align_landmark", "reason": "lamp", "forward": 0.0, "turn_rate": -0.785}
    nav._est = lambda: {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.2}  # type: ignore[method-assign]
    block_reason[0] = "disarmed"
    nav._moving = True
    turns.clear()
    stops.clear()
    nav._control_tick(1.2)
    assert nav._active_landmark["state"] == "arrived_view"
    assert nav._last_step == {"state": "arrived_view", "reason": "lamp", "forward": 0.0, "turn_rate": 0.0}
    assert nav._moving is False and turns == [] and len(stops) >= 1


def test_corner_local_obstacle_turn_and_no_stall_scan_pingpong() -> None:
    """复现 20261219_004714 角落左右摆动：转身掠墙角不被截停，且扫开后不甩头折回受阻扇区。"""
    from backend.nav_follow import FollowConfig, PathFollower
    from backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession

    def _make_sess(now_ref: list[float], replans: list[int]) -> NavSession:
        m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
        sess = NavSession(
            m, radius_m=0.32, follow_cfg=FollowConfig(),
            request_update=lambda: replans.append(1),
            clock=lambda: now_ref[0],
        )
        sess.mode = "explore"
        return sess

    def _wrap_deg(a: float) -> float:
        return (a + 180.0) % 360.0 - 180.0

    # (a) 目标在 -20.5°，墙角占 [+15°, +120°]：从 +145° 顺时针转身掠过墙角应一路转通，0 次反向摆动
    now = [0.0]
    replans: list[int] = []
    sess = _make_sess(now, replans)
    gx, gy = 3.0 * math.cos(math.radians(-20.5)), 3.0 * math.sin(math.radians(-20.5))
    sess.follower = PathFollower([[0.0, 0.0], [gx, gy]], FollowConfig())
    yaw_deg = 145.0
    dt = 0.1
    turn_signs: list[int] = []
    saw_local_turn = False
    reached_following = False
    for _ in range(40):
        local_stop = 15.0 <= yaw_deg <= 120.0
        est = {"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(yaw_deg), "sigma_m": 0.1}
        out = sess.step(est, local_stop=local_stop)
        assert not (local_stop and out["forward"] > 0.0)
        if out["state"] == "turning" and out.get("reason") == "local_obstacle_turn":
            saw_local_turn = True
        tr = float(out["turn_rate"])
        if abs(tr) > 1e-6:
            turn_signs.append(1 if tr > 0.0 else -1)
            yaw_deg = _wrap_deg(yaw_deg + math.degrees(tr) * dt)
        if out["state"] == "following":
            reached_following = True
            break
        now[0] += dt
    flips = sum(1 for a, b in zip(turn_signs, turn_signs[1:]) if a != b)
    assert saw_local_turn is True
    assert reached_following is True
    assert flips == 0 and now[0] < 3.0

    # (a2) ±180° 附近锁定转向符号，不因微小误差抖动
    now = [0.0]
    sess_pi = _make_sess(now, [])
    sess_pi.follower = PathFollower([[0.0, 0.0], [-3.0, 0.0]], FollowConfig())  # 目标 180°
    o1 = sess_pi.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(2.0), "sigma_m": 0.1}, local_stop=True)
    now[0] += 0.1
    o2 = sess_pi.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-2.0), "sigma_m": 0.1}, local_stop=True)
    assert o1["reason"] == "local_obstacle_turn" and o2["reason"] == "local_obstacle_turn"
    assert o1["turn_rate"] * o2["turn_rate"] > 0.0

    # (a3) 朝向冻结超过 LOCAL_TURN_MAX_S 时兜底退回 stopped/stalled_scan
    now[0] = sess_pi.LOCAL_TURN_MAX_S + 0.2
    o3 = sess_pi.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-2.0), "sigma_m": 0.1}, local_stop=True)
    assert o3["state"] == "stopped" and o3["turn_rate"] == 0.0

    # (b) 目标直指墙后 +45°（墙占 [+15°, +115°]）：扫出到 +120° 后禁止甩回 +45°，
    #     立即拍临时障碍并请求重规划；即使重规划撤块仍指 +45°，也不得出现反向摆动，最终安静停住。
    now = [0.0]
    replans = []
    sess2 = _make_sess(now, replans)
    wx, wy = 3.0 * math.cos(math.radians(45.0)), 3.0 * math.sin(math.radians(45.0))
    sess2.follower = PathFollower([[0.0, 0.0], [wx, wy]], FollowConfig())
    yaw_deg = 45.0
    neg_turns = 0
    saw_replan_after_block = False
    for _ in range(260):
        local_stop = 15.0 <= yaw_deg <= 115.0
        est = {"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(yaw_deg), "sigma_m": 0.1}
        out = sess2.step(est, local_stop=local_stop)
        if out.get("reason") == "replan_after_local_block":
            saw_replan_after_block = True
            assert len(sess2.blocks_status()) == 1
            # 模拟异步重规划：先经历 1 拍 wait_map，再以 blocks_retracted=True 还原同方向路径
            now[0] += dt
            wm = sess2.step(est, local_stop=local_stop)
            assert wm["state"] == "wait_map"
            sess2._awaiting = False
            sess2.last = {"blocks_retracted": True, "accepted": True}
            sess2.follower = PathFollower([[0.0, 0.0], [wx, wy]], FollowConfig())
            now[0] += dt
            continue
        tr = float(out["turn_rate"])
        if tr < -1e-6:
            neg_turns += 1
        if abs(tr) > 1e-6:
            yaw_deg = _wrap_deg(yaw_deg + math.degrees(tr) * dt)
        now[0] += dt
    assert saw_replan_after_block is True
    assert neg_turns == 0
    assert sess2._scan_budget == 0
    final_out = sess2.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(yaw_deg), "sigma_m": 0.1}, local_stop=False)
    assert final_out["state"] == "stopped" and final_out["turn_rate"] == 0.0

    # (c) 若重规划给出绕行路径（+144°，距受阻 +45° 为 99° > 35°），立刻放行转向
    sess2.follower = PathFollower(
        [[0.0, 0.0], [3.0 * math.cos(math.radians(144.0)), 3.0 * math.sin(math.radians(144.0))]],
        FollowConfig(),
    )
    detour = sess2.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(120.0), "sigma_m": 0.1}, local_stop=False)
    assert detour["state"] == "following" and detour["forward"] > 0.0

    # (d) 复现 s10 R1/R2：_scan_budget == 0 且仍面朝障碍（local_stop=True）时，
    #     重规划到身后未受阻绕行方向必须允许 local_obstacle_turn 转身脱困；
    #     但原受阻方向（即使 BLOCK_TTL_S 过期）、冻结朝向（含 local_stop 抖动）与 360° 来回换向都必须有界停住。
    now_d = [100.0]
    sess_d = _make_sess(now_d, [])
    sess_d._last_xy = (0.0, 0.0)
    sess_d._last_fwd = (math.cos(math.radians(-90.0)), math.sin(math.radians(-90.0)))
    sess_d._scan_budget = 0
    sess_d._record_local_block((0.0, 0.0), sess_d._last_fwd, ("stopped", "local_obstacle"), now_d[0])
    # d1) 即使超过 BLOCK_TTL_S，仍指向受阻扇区（-90°）且偏角 >20° 也不得折返
    sess_d.follower = PathFollower([[0.0, 0.0], [0.0, -3.0]], FollowConfig())
    now_d[0] += sess_d.BLOCK_TTL_S + 5.0
    o_blk = sess_d.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-120.0), "sigma_m": 0.1}, local_stop=True)
    assert o_blk["state"] == "stopped" and o_blk["turn_rate"] == 0.0
    # d2) 新绕行方向在身后（+135°），面朝传送门（-90°，local_stop=True）立即允许转身并最终进入 following
    sess_d.follower = PathFollower(
        [[0.0, 0.0], [3.0 * math.cos(math.radians(135.0)), 3.0 * math.sin(math.radians(135.0))]],
        FollowConfig(),
    )
    yaw_d = -90.0
    saw_detour_turn = False
    for _ in range(30):
        ls = -115.0 <= yaw_d <= -65.0
        o = sess_d.step({"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(yaw_d), "sigma_m": 0.1}, local_stop=ls)
        assert not (ls and o["forward"] > 0.0)
        if o["state"] == "turning" and o.get("reason") == "local_obstacle_turn":
            saw_detour_turn = True
        yaw_d = _wrap_deg(yaw_d + math.degrees(float(o["turn_rate"])) * dt)
        if o["state"] == "following":
            break
        now_d[0] += dt
    assert saw_detour_turn is True and o["state"] == "following"
    # 前进 >=0.5 m 后预算与绕行额度一并恢复
    sess_d.step({"state": "localized", "xy": (0.6 * math.cos(math.radians(135.0)), 0.6 * math.sin(math.radians(135.0))), "theta": math.radians(135.0), "sigma_m": 0.1}, local_stop=False)
    assert sess_d._scan_budget == sess_d.STALL_SCAN_TURNS
    assert sess_d._detour_turns_left == sess_d.STALL_DETOUR_TURNS
    assert sess_d._exhausted_bl_done is False
    # d3) 冻结朝向 + local_stop 抖动 -> 超过 LOCAL_TURN_MAX_S 停住；360° 盒子连续换向 -> 超过 STALL_DETOUR_TURNS 停住
    sess_d._scan_budget = 0
    sess_d._record_local_block((0.0, 0.0), (0.0, -1.0), ("stopped", "local_obstacle"), now_d[0])
    est_f = {"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-90.0), "sigma_m": 0.1}
    sess_d.follower = PathFollower([[0.0, 0.0], [3.0, 0.0]], FollowConfig())  # 第 1 个绕行方向 0°
    assert sess_d.step(est_f, local_stop=True)["reason"] == "local_obstacle_turn"
    now_d[0] += 1.0
    sess_d.step(est_f, local_stop=False)  # 抖动不得刷新 _detour_turn_since
    now_d[0] += sess_d.LOCAL_TURN_MAX_S
    assert sess_d.step(est_f, local_stop=True)["state"] == "stopped"
    sess_d.follower = PathFollower([[0.0, 0.0], [0.0, 3.0]], FollowConfig())  # 第 2 个绕行方向 +90°
    assert sess_d.step(est_f, local_stop=True)["reason"] == "local_obstacle_turn"
    sess_d.follower = PathFollower([[0.0, 0.0], [-3.0, 0.0]], FollowConfig())  # 第 3 个绕行方向 180°（超限）
    assert sess_d.step(est_f, local_stop=True)["state"] == "stopped"

    # (e) 扫开折返阶段已提前置 _block_marked_for 后，若预算耗尽仍指向受阻扇区，explore 仍需拉黑该前沿一次并请求重规划
    now_e = [0.0]
    replans_e: list[int] = []
    sess_e = _make_sess(now_e, replans_e)
    sess_e._anchor = (0, (0.0, -3.0))
    sess_e.mapper.resolve = lambda _anc: (0.0, -3.0)  # type: ignore[method-assign]
    sess_e.follower = PathFollower([[0.0, 0.0], [0.0, -3.0]], FollowConfig())
    sess_e._last_xy = (0.0, 0.0)
    sess_e._scan_budget = 0
    sess_e._record_local_block((0.0, 0.0), (0.0, -1.0), ("stopped", "local_obstacle"), now_e[0])
    est_e = {"state": "localized", "xy": (0.0, 0.0), "theta": math.radians(-90.0), "sigma_m": 0.1}
    sess_e.step(est_e, local_stop=True)
    now_e[0] += sess_e.STALL_S + 0.1
    sess_e.step(est_e, local_stop=True)
    assert sess_e._anchor is None and len(replans_e) == 1 and len(sess_e._frontier_bl) == 1


def test_landmark_viewpoint_fallback_snap_and_alt_kf_without_crossing_wall() -> None:
    """goto_landmark 主视点落入贴墙/邻 UNK 的 too_narrow 时自动吸附或切换备选观测站位，且绝不跨 OCC 墙。"""
    from unittest import mock
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from backend.nav_semantic import IncrementalSemanticMap, LocalObservation, SemanticConfig, SemanticEntity

    # 1) 构造 60x60 栅格（res=0.1 m，范围 [0, 6]x[0, 6]）：
    #    - 房间左侧 x in [0.5, 3.0], y in [0.5, 5.5] 为 FREE，外围为 UNK
    #    - 竖墙 x=3.2 处 2 格宽 OCC，右侧 x in [3.5, 5.5] 为独立 FREE 房间
    g = np.full((60, 60), UNK, dtype=np.uint8)
    meta = GridMeta(resolution_m=0.1, origin_xy_m=(0.0, 0.0), world_scale=1.0)
    ng = NavGrid(g, meta)
    for r in range(60):
        for c in range(60):
            wx, wy = ng.to_world((r, c))
            if 0.5 <= wx <= 3.0 and 0.5 <= wy <= 5.5:
                g[r, c] = FREE
            elif 3.15 <= wx <= 3.35 and 0.5 <= wy <= 5.5:
                g[r, c] = OCC
            elif 3.5 <= wx <= 5.5 and 0.5 <= wy <= 5.5:
                g[r, c] = FREE
    ng.build(radius_m=0.32)

    here = (1.5, 3.0)
    # 主视点在左房靠上/靠右边缘 (2.92, 3.0)：FREE 但离 UNK/OCC < 0.32 m，属于 too_narrow 且 _unknown_near=True
    edge_pt = (2.92, 3.0)
    assert ng.classify(edge_pt) == "too_narrow"
    assert ng.plan(here, edge_pt).reason == "goal_too_narrow"

    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda *a: None, send_turn=lambda *a: None,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False, radius_m=0.32),
    )
    nav._est = lambda: {"state": "localized", "xy": here, "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav.session.ng = ng

    class _StubSm:
        def __init__(self, primary, alts=()):
            self.primary = primary
            self.alts = list(alts)
        def viewing_pose_world(self, eid):
            return dict(self.primary)
        def viewing_poses_world(self, eid, *, limit=8):
            return [dict(self.primary), *[dict(a) for a in self.alts]][:limit]

    vp_edge = {"entity_id": "e1", "label": "gift", "best_kf_id": 10,
               "view_xy_world": list(edge_pt), "view_yaw_deg": 0.0, "entity_xy_world": [3.1, 3.0]}
    nav._semantic = _StubSm(vp_edge)  # type: ignore[assignment]
    with mock.patch.object(OnlineNavigator, "running", new_callable=mock.PropertyMock, return_value=True), \
         mock.patch.object(type(nav.mapper), "__len__", return_value=1):
        res = nav.goto_landmark(entity_id="e1")
    assert res["ok"] is True and res.get("goal_snapped_m", 0.0) > 0.0
    gx, gy = res["goal_xy_m"]
    assert gx < 3.0 and ng.plan(here, (gx, gy)).accepted is True
    assert "_fallback_tried" not in (nav._active_landmark or {})

    # 2) 主视点在右房（隔 OCC 墙不可达），备选 kf 在左房 -> 必须切到备选 kf，不得跨墙
    vp_wall = {"entity_id": "e2", "label": "bench", "best_kf_id": 20,
               "view_xy_world": [3.55, 3.0], "view_yaw_deg": 180.0, "entity_xy_world": [3.3, 3.0]}
    vp_alt = {"entity_id": "e2", "label": "bench", "best_kf_id": 21,
              "view_xy_world": [2.2, 3.0], "view_yaw_deg": 0.0, "entity_xy_world": [3.3, 3.0]}
    nav._semantic = _StubSm(vp_wall, [vp_alt])  # type: ignore[assignment]
    with mock.patch.object(OnlineNavigator, "running", new_callable=mock.PropertyMock, return_value=True), \
         mock.patch.object(type(nav.mapper), "__len__", return_value=1):
        res2 = nav.goto_landmark(entity_id="e2")
    assert res2["ok"] is True and res2["goal_xy_m"] == [2.2, 3.0]
    assert res2["landmark"]["best_kf_id"] == 21

    # 2b) 即使无 start_lbl（start_unknown），_snap_landmark_view 也绝不跨 OCC 墙把右房贴墙点吸附到左房
    g2 = np.full((60, 60), UNK, dtype=np.uint8)
    ng2 = NavGrid(g2, meta)
    for r in range(60):
        for c in range(60):
            wx, wy = ng2.to_world((r, c))
            if 0.5 <= wx <= 3.0 and 0.5 <= wy <= 5.5:
                g2[r, c] = FREE
            elif 3.15 <= wx <= 3.35 and 0.5 <= wy <= 5.5:
                g2[r, c] = OCC
            elif 3.45 <= wx <= 3.55 and 2.8 <= wy <= 3.2:
                g2[r, c] = FREE
    ng2.build(radius_m=0.32)
    assert OnlineNavigator._snap_landmark_view(ng2, (3.50, 3.0), start_lbl=None, max_m=1.0) is None

    # 3) _refresh_landmark_goal(force=True) 最多重发一次且置位 _landmark_fallback_tried
    nav._semantic = _StubSm(vp_edge)  # type: ignore[assignment]
    nav.session.mode = "goto"
    nav.session.goto(edge_pt)
    nav._active_landmark = {**vp_edge, "state": "approaching"}
    nav._landmark_fallback_tried = False
    nav._refresh_landmark_goal(force=True)
    assert nav._landmark_fallback_tried is True
    assert nav.session.goal_xy() is not None and nav.session.goal_xy()[0] < 2.8

    # 4) IncrementalSemanticMap.viewing_poses_world 按 best_obs_id 优先、其余 quality_score 降序且按 kf_id 去重
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0))
    for kid, x in ((1, 1.0), (2, 2.0), (3, 3.0)):
        T = np.eye(4); T[0, 3] = x
        sm._poses[kid] = T
    def _obs(oid, kid, q):
        return LocalObservation(
            obs_id=oid, kf_id=kid, frame_yaw_deg=10.0 * kid, pitch_up_deg=0.0, floor_z=0.0,
            label="chair", canonical_family="chair", category="furniture", fit_mode="solid_obb",
            hazard_level="none", blocks_nav=True, coverage=0.8, quality_score=q,
            clipped=False, cam_dist_m=2.0, created_t=0.0,
            local_corners_lvl_world=[[0, 0], [1, 0], [1, 1], [0, 1]],
            local_size_lwh=[1.0, 1.0, 1.0], local_pts_lvl_world=[], local_z_lvl_range=[0.0, 1.0],
        )
    sm._observations["o1"] = _obs("o1", 1, 0.5)
    sm._observations["o2"] = _obs("o2", 2, 0.9)
    sm._observations["o2_dup"] = _obs("o2_dup", 2, 0.2)
    sm._observations["o3"] = _obs("o3", 3, 0.7)
    sm._entities["ent_1"] = SemanticEntity(
        entity_id="ent_1", label="chair", canonical_family="chair", category="furniture",
        hazard_level="none", blocks_nav=True, navigable=True, fit_mode="solid_obb",
        best_kf_id=1, best_obs_id="o1", obs_ids=["o1", "o3", "o2_dup", "o2"], kf_ids=[1, 2, 3],
        center_map_world=[0.0, 0.0, 0.5], size_lwh=[1.0, 1.0, 1.0],
        footprint_map_world=[[0.0, 0.0]] * 4, corners_8_map_world=[[0.0, 0.0, 0.0]] * 8,
        confidence=0.9, last_seen_t=0.0,
    )
    vps = sm.viewing_poses_world("ent_1")
    assert [v["best_kf_id"] for v in vps] == [1, 2, 3]


def test_explore_reports_start_unknown_instead_of_no_frontier() -> None:
    """冷启动站在脚下盲区空心 UNK 圆内时，explore 报 start_unknown 并保持 explore 模式；真无前沿才报 done/no_frontier。"""
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession

    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    # 1) 空心圆环：原点附近 r < 1.3 m 全 UNK，外圈 1.4..2.8 m 为 FREE
    g_donut = np.full((80, 80), UNK, dtype=np.uint8)
    meta = GridMeta(resolution_m=0.1, origin_xy_m=(-4.0, -4.0), world_scale=1.0)
    ng_donut = NavGrid(g_donut, meta)
    for r in range(80):
        for c in range(80):
            wx, wy = ng_donut.to_world((r, c))
            if 1.4 <= math.hypot(wx, wy) <= 2.8:
                g_donut[r, c] = FREE
    m.rasterize = lambda extra=None: NavGrid(g_donut.copy(), meta)  # type: ignore[method-assign]
    sess = NavSession(m, radius_m=0.32)
    sess.explore()
    info = sess.on_map_update({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert sess.mode == "explore"
    assert info["accepted"] is False and info["reason"] == "start_unknown"

    # 2) 四周被 OCC 围死的已探完小房间：站在 free_center 且无 UNK 邻接 -> done / no_frontier
    g_closed = np.full((40, 40), OCC, dtype=np.uint8)
    meta2 = GridMeta(resolution_m=0.1, origin_xy_m=(-2.0, -2.0), world_scale=1.0)
    g_closed[10:30, 10:30] = FREE
    m.rasterize = lambda extra=None: NavGrid(g_closed.copy(), meta2)  # type: ignore[method-assign]
    sess.explore()
    info2 = sess.on_map_update({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert sess.mode == "done" and info2["reason"] == "no_frontier"


def test_online_avatar_scale_anchors_cam_h_without_mutating_mapper_defaults() -> None:
    """在线获取真实眼高时锚定 cam_h_default、收紧上界并压低 freeze_n=32，且不改 MapperConfig 默认值。"""
    from backend.nav_mapping import MapperConfig
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    def_mp = MapperConfig()
    assert def_mp.cam_h_default == 1.73
    assert def_mp.cam_h_band == (1.2, 2.6)
    assert def_mp.cam_h_freeze_n == 120

    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda *a: None, send_turn=lambda *a: None,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False),
    )
    ref_track = 1.2577 / 0.755
    nav._apply_avatar_scale({"/avatar/eyeheight": 1.0785})
    assert nav.cfg.mapper.cam_h_default == pytest.approx(round(ref_track, 4))
    assert nav.cfg.mapper.cam_h_band == (1.2, pytest.approx(round(ref_track + 0.15, 4)))
    assert nav.cfg.mapper.cam_h_freeze_n == 32
    # 即使 factor==1.0（眼高恰好等于参考眼高）也应锚定
    nav._apply_avatar_scale({"/avatar/eyeheight": 1.2577})
    assert nav.cfg.mapper.cam_h_freeze_n == 32
    # 无眼高或仅 ScaleFactor 时回退原值
    nav._apply_avatar_scale({})
    assert nav.cfg.mapper.cam_h_default == 1.73 and nav.cfg.mapper.cam_h_freeze_n == 120
    nav._apply_avatar_scale({"ScaleFactor": 1.5})
    assert nav.cfg.mapper.cam_h_default == 1.73 and nav.cfg.mapper.cam_h_freeze_n == 120

    # 用户显式覆写不得被覆盖
    nav2 = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda *a: None, send_turn=lambda *a: None,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False, mapper=MapperConfig(cam_h_default=1.5, cam_h_freeze_n=60)),
    )
    nav2._apply_avatar_scale({"/avatar/eyeheight": 1.0785})
    assert nav2.cfg.mapper.cam_h_default == 1.5 and nav2.cfg.mapper.cam_h_freeze_n == 60


def test_explore_frontier_scoring_prefers_wide_forward_corridor_and_far(monkeypatch: pytest.MonkeyPatch) -> None:
    """explore 前沿打分优先选 >= PREF_EXPLORE_DIST_M、宽阔、前向的前沿，避免反复折返补脚边小灰缝。"""
    import neko_anyadance_body.backend.nav_mapping as nm
    from neko_anyadance_body.backend.nav_grid import FREE, GridMeta, NavGrid
    from neko_anyadance_body.backend.nav_mapping import Frontier, KeyframeGridMapper, MapperConfig, NavSession

    g = np.full((140, 140), FREE, dtype=np.uint8)
    meta = GridMeta(resolution_m=0.1, origin_xy_m=(-7.0, -7.0), world_scale=1.0)
    mapper = KeyframeGridMapper(MapperConfig(world_scale=1.0))
    mapper.add_keyframe(0, np.zeros((1, 3), np.float32), np.eye(4, dtype=float))
    mapper.rasterize = lambda extra=None: NavGrid(g.copy(), meta)  # type: ignore[method-assign]

    sess = NavSession(mapper, radius_m=0.25)
    est = {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1}

    # 1) 身后 0.9m 小缝 vs 前方 4.0m 宽走廊 -> 选前方 4.0m 宽走廊
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [
            Frontier((-0.9, 0.0), 0.9, 0.5),
            Frontier((4.0, 0.0), 4.0, 2.5),
        ],
    )
    sess.explore()
    sess.on_map_update(est)
    assert sess.goal_xy() == pytest.approx((4.0, 0.0), abs=1e-3)

    # 2) 等距等宽，身后 vs 前方 -> 选前方
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [
            Frontier((-2.0, 0.0), 2.0, 1.0),
            Frontier((2.0, 0.0), 2.0, 1.0),
        ],
    )
    sess.explore()
    sess.on_map_update(est)
    assert sess.goal_xy() == pytest.approx((2.0, 0.0), abs=1e-3)

    # 3) 无 >= PREF_EXPLORE_DIST_M (1.4m) 前沿时，回退选 >= MIN_EXPLORE_DIST_M (0.65m) 的前沿
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [
            Frontier((0.3, 0.0), 0.3, 0.8),
            Frontier((0.9, 0.0), 0.9, 0.8),
        ],
    )
    sess.explore()
    sess.on_map_update(est)
    assert sess.goal_xy() == pytest.approx((0.9, 0.0), abs=1e-3)

    # 4) keep_m 滞回：已有目标变为极小落后前沿（得分 < 0.45 * best）时放弃滞回，切去前方大走廊
    monkeypatch.setattr(nm, "frontiers", lambda *_a, **_kw: [Frontier((-2.0, 0.0), 2.0, 0.4)])
    sess.explore()
    sess.on_map_update(est)
    assert sess.goal_xy() == pytest.approx((-2.0, 0.0), abs=1e-3)
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [
            Frontier((-2.0, 0.0), 2.0, 0.4),
            Frontier((3.0, 0.0), 3.0, 3.0),
        ],
    )
    sess.on_map_update(est)
    assert sess.goal_xy() == pytest.approx((3.0, 0.0), abs=1e-3)


def test_forward_floor_safe_and_cold_start_blind_spot_exit() -> None:
    """forward_floor_safe 对虚空/水池/悬崖 fail-closed；explore 冷启动脱盲限距限时且悬崖前只转不迈步。"""
    from backend.nav_online import OnlineNavConfig, OnlineNavigator, forward_floor_safe

    R = np.eye(3, dtype=np.float32)
    def _plane(z_rel: float, n: int = 200) -> np.ndarray:
        xs = np.linspace(1.0, 2.2, n, dtype=np.float32)
        ys = np.zeros(n, dtype=np.float32)
        zs = np.full(n, z_rel, dtype=np.float32)
        return np.column_stack([xs, ys, zs])

    # 平地 / 虚空 / 浅水池 / 深悬崖
    ok_f, fn, dn, sd = forward_floor_safe(_plane(-1.66), R, cam_h=1.66, scale=1.0, ground_tol_m=0.30)
    assert ok_f is True and fn >= 80 and dn == 0 and sd is False
    ok_v, _, _, sd_v = forward_floor_safe(np.zeros((0, 3), np.float32), R, cam_h=1.66, scale=1.0, ground_tol_m=0.30)
    assert ok_v is False and sd_v is False
    ok_p, _, _, sd_p = forward_floor_safe(_plane(-2.16), R, cam_h=1.66, scale=1.0, ground_tol_m=0.30)
    assert ok_p is False and sd_p is False  # -0.50 m 水池：不盲走，但不误判为深悬崖
    ok_c, _, dn_c, sd_c = forward_floor_safe(_plane(-2.90), R, cam_h=1.66, scale=1.0, ground_tol_m=0.30)
    assert ok_c is False and dn_c >= 80 and sd_c is True

    moves: list[tuple[float, int]] = []
    turns: list[float] = []
    nav = OnlineNavigator(
        motion_history=lambda: [],
        send_move=lambda f, ms: moves.append((f, ms)),
        send_turn=turns.append,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False, control_hz=10.0, cold_start_exit=True),
    )
    pos = [0.0, 0.0]
    nav._est = lambda: {"state": "localized", "xy": (pos[0], pos[1]), "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav.session.mode = "explore"
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "blocked", "reason": "start_unknown", "forward": 0.0, "turn_rate": 0.0}
    )
    nav._stereo_at = 1.0
    nav._clearance = (2.2, 1.5, 1.5)
    nav._near = False

    # 1) 面向虚空/水池（floor_ok=False）：绝不前进，原地 30°/s 扫描；超 12 s 后停下
    nav._floor_safe = (False, 0, 0, False)
    _control_tick_with_pose(nav, 1.0)
    assert moves == [] and len(turns) == 1 and nav._last_step["reason"] == "start_unknown_scan"
    nav._stereo_at = 14.0
    turns.clear()
    _control_tick_with_pose(nav, 14.0)
    assert nav._blind_exit_used is True and moves == [] and turns == []

    # 2) 重置后朝向平地（floor_ok=True）：以 0.35 缓行，走出 >= 1.6 m 后立刻停止
    nav._blind_exit_used = False
    nav._reset_avoid()
    nav._floor_safe = (True, 500, 0, False)
    nav._stereo_at = 20.0
    _control_tick_with_pose(nav, 20.0)
    assert len(moves) == 1 and moves[0][0] == pytest.approx(0.35) and nav._last_step["state"] == "blind_spot_exit"
    pos[0] = 1.65
    moves.clear()
    nav._stereo_at = 22.0
    _control_tick_with_pose(nav, 22.0)
    assert nav._blind_exit_used is True and moves == []

    # 3) 常规 following 遇到深悬崖（steep_drop=True）：立即刹停
    nav._blind_exit_used = False
    nav._reset_avoid()
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0}
        if local_stop else {"state": "following", "reason": "ok", "forward": 0.8, "turn_rate": 0.0}
    )
    nav._floor_safe = (False, 0, 300, True)
    nav._stereo_at = 30.0
    _control_tick_with_pose(nav, 30.0)
    assert nav._avoid_stopped is True and moves == [] and nav._last_step.get("drop_stop") is True

    # 4) 纯色无纹理出生点保守回退：双目 floor_ok=False 但 drop_n=0 且盲区外 1.8-3.0 m 有连续 FREE 环 -> 允许缓行
    #    但若前方有 OCC、或 drop_n>0、或 dc<2.0 -> 仍严格扫描不迈步
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    g_ring = np.full((100, 100), UNK, dtype=np.uint8)
    g_ring[40:60, 68:85] = FREE  # x=+1.8..+3.5 m, y=-1..+1 m
    ng_ring = NavGrid(g_ring, GridMeta(resolution_m=0.1, origin_xy_m=(-5.0, -5.0), world_scale=1.0))
    nav.session.ng = ng_ring
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "blocked", "reason": "start_unknown", "forward": 0.0, "turn_rate": 0.0}
    )
    pos[0] = 0.0
    nav._blind_exit_used = False
    nav._blind_exit_origin = None
    nav._blind_exit_scan_since = -math.inf
    nav._reset_avoid()
    nav._clearance = (2.2, 1.5, 1.5)
    nav._near = False
    nav._floor_safe = (False, 12, 0, False)
    nav._stereo_at = 40.0
    moves.clear()
    _control_tick_with_pose(nav, 40.0)
    assert len(moves) == 1 and nav._last_step["state"] == "blind_spot_exit" and nav._last_step.get("floor_fallback") is True
    # 有下陷点 drop_n=5 或前方有 OCC 时严禁回退迈步
    nav._blind_exit_origin = None
    nav._blind_exit_scan_since = -math.inf
    nav._floor_safe = (False, 12, 5, False)
    nav._stereo_at = 41.0
    moves.clear()
    _control_tick_with_pose(nav, 41.0)
    assert moves == [] and nav._last_step["reason"] == "start_unknown_scan"
    ng_ring.grid[48:52, 62:66] = OCC
    nav._floor_safe = (False, 12, 0, False)
    nav._stereo_at = 42.0
    moves.clear()
    _control_tick_with_pose(nav, 42.0)
    assert moves == [] and nav._last_step["reason"] == "start_unknown_scan"


def test_fall_detection_respawn_relocalize_and_hazard_stamp(monkeypatch: pytest.MonkeyPatch) -> None:
    """正常跳跃不误报跌落；掉出地图重生后停车、标悬崖 OCC、屏蔽错位位姿并跨段视觉重定位回出生点。"""
    from unittest import mock
    import backend.nav_loop as nl
    from backend.nav_grid import FREE, OCC, GridMeta, NavGrid
    from backend.nav_loop import KeyframeFeatures, LoopCloser, LoopConfig
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    def _feat() -> KeyframeFeatures:
        des = np.ones((60, 32), dtype=np.uint8)
        uv = np.zeros((60, 2), dtype=np.float32)
        xyz = np.ones((60, 3), dtype=np.float32)
        return KeyframeFeatures(uv=uv, des=des, xyz=xyz, des3d=des.copy(),
                                K=np.eye(3, dtype=np.float32), size=(160, 90), eye_y=0.0)

    # 1) LoopCloser.relocalize + attach_relocalized 无视 outside_drift_radius 与 min_path_m，刚性吸回出生点
    lc = LoopCloser(LoopConfig(world_scale=1.0, bow_vocab="", bow_candidates=0, min_inliers=20))
    T0 = np.eye(4)
    T_far = np.eye(4); T_far[0, 3] = 25.0
    f0 = _feat()
    lc.add_keyframe(0, T0, 0.0, f0)
    lc.add_keyframe(1, T_far, 1.5, _feat())  # dist_m = 1.5 < min_path_m (3.0)，且 dr_xy=25m >> drift_radius
    monkeypatch.setattr(
        nl, "relative_pose",
        lambda fa, fb, cfg: (
            {"R_ab": np.eye(3), "t_ab": np.array([0.1, -0.05, 0.0]), "inliers": 80, "coverage": 0.4, "reproj_px": 0.8},
            "ok",
        ) if fa is f0 else (None, "too_few"),
    )
    match = lc.relocalize(T_far, _feat())
    assert match is not None and match["a"] == 0 and match["inliers"] == 80
    acc = lc.attach_relocalized(2, T_far, 1.5, _feat(), match)
    assert len(acc) == 1 and acc[0]["relocalized"] is True and acc[0]["correction_m"] > 20.0
    assert lc.pose(0)[0, 3] == pytest.approx(0.0, abs=1e-6)  # 旧段零张力
    assert lc.pose(2)[0, 3] == pytest.approx(0.1, abs=1e-6)
    assert lc.pose(2)[1, 3] == pytest.approx(-0.05, abs=1e-6)
    assert lc.offset() == pytest.approx(np.array([-24.9, -0.05]), abs=1e-6)

    # 2) OnlineNavigator 跌落/重生状态机
    moves: list[tuple[float, int]] = []
    turns: list[float] = []
    now_t = [10.0]
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda f, ms: moves.append((f, ms)),
        send_turn=turns.append, stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False, control_hz=10.0, world_scale=1.0),
        clock=lambda: now_t[0],
    )
    nav.loops = lc
    nav.mapper.add_keyframe(0, np.zeros((1, 3), np.float32), np.eye(4))
    nav._started_at = 0.0
    nav._pose = T_far.copy()
    nav._pose_at = 10.0
    nav._stereo_at = 10.0
    nav.session.mode = "explore"

    # 2a) 正常落地记录位置 + 短暂跳跃（0.45 s, vy=-2.8）不误报跌落
    nav._vert_grounded, nav._vert_grounded_at = True, 9.0
    nav._vert_vy, nav._vert_vy_at = 0.0, 9.0
    nav._update_fall_state(9.0, T_far)
    nav._vert_grounded, nav._vert_grounded_at = False, 10.0
    nav._vert_vy, nav._vert_vy_at = -2.8, 10.3
    nav._update_fall_state(10.0, T_far)
    nav._update_fall_state(10.45, T_far)
    nav._vert_grounded, nav._vert_grounded_at = True, 10.46
    nav._update_fall_state(10.46, T_far)
    assert nav._fall_active is False and nav._respawn_count == 0

    # 2b) 持续自由落体（1.3 s, vy=-8.0）-> fall_active=True，_control_tick 报 falling
    nav._vert_grounded, nav._vert_grounded_at = False, 11.0
    nav._vert_vy, nav._vert_vy_at = -8.0, 12.2
    nav._update_fall_state(11.0, T_far)
    nav._update_fall_state(12.3, T_far)
    assert nav._fall_active is True
    nav._control_tick(12.3)
    assert nav._drive_block == "falling" and moves == []

    # 2c) 落地重生 -> 取消 explore、标悬崖危险区、进入 respawn_reloc_pending，_est 返回 unknown，原地 30°/s 扫视
    nav._vert_grounded, nav._vert_grounded_at = True, 13.0
    nav._vert_vy, nav._vert_vy_at = 0.0, 13.0
    nav._update_fall_state(13.0, T_far)
    assert nav._fall_active is False and nav._respawn_count == 1
    assert nav._respawn_reloc_pending is True and nav._respawn_reloc_resume_explore is True
    assert nav.session.mode == "idle"
    assert len(nav.session._fall_hazards) == 1
    assert nav._est()["reason"] == "respawn_relocalizing"
    with mock.patch.object(OnlineNavigator, "running", new_callable=mock.PropertyMock, return_value=True):
        assert nav.explore()["reason"] == "respawn_relocalizing"
        assert nav.goto(1.0, 0.0)["reason"] == "respawn_relocalizing"
    nav._stereo_at = 13.2
    nav._control_tick(13.2)
    assert moves == [] and len(turns) == 1 and turns[0] == pytest.approx(3.0)
    assert nav._last_step["state"] == "relocalizing"

    # 2d) 悬崖危险区刷写为 OCC 且不盖住当前脚下
    g_hz = np.full((60, 60), FREE, dtype=np.uint8)
    meta_hz = GridMeta(resolution_m=0.2, origin_xy_m=(20.0, -6.0), world_scale=1.0)
    ng_hz = NavGrid(g_hz, meta_hz)
    hx, hy, hr = nav.session._fall_hazards[0]
    painted = nav.session._stamp_fall_hazards(ng_hz, here=(0.0, 0.0), hazards=nav.session._fall_hazards)
    assert painted > 0 and ng_hz.grid[ng_hz.to_cell((hx, hy))] == OCC
    ng_hz2 = NavGrid(np.full((60, 60), FREE, dtype=np.uint8), meta_hz)
    assert nav.session._stamp_fall_hazards(ng_hz2, here=(hx, hy), hazards=nav.session._fall_hazards) == 0

    # 2e) 14 s 重定位超时 -> respawn_reloc_failed，拒绝盲走
    nav._stereo_at = 27.5
    turns.clear()
    nav._control_tick(27.5)
    assert nav._respawn_reloc_pending is False and nav._respawn_reloc_failed is True
    assert nav._drive_block == "respawn_reloc_failed" and turns == []
    assert nav._est()["reason"] == "respawn_reloc_failed"
    with mock.patch.object(OnlineNavigator, "running", new_callable=mock.PropertyMock, return_value=True):
        assert nav.explore()["reason"] == "respawn_reloc_failed"

    # 2f) UDP 丢 Grounded=True 包兜底：vy 从 -8.0 骤停回 0.0 同样触发重生
    nav._respawn_reloc_failed = False
    nav._vert_grounded, nav._vert_grounded_at = False, 30.0
    nav._vert_vy, nav._vert_vy_at = -8.5, 31.0
    nav._update_fall_state(30.0, T_far)
    nav._update_fall_state(31.0, T_far)
    assert nav._fall_active is True
    nav._vert_vy, nav._vert_vy_at = 0.0, 31.5
    nav._update_fall_state(31.5, T_far)
    assert nav._fall_active is False and nav._respawn_count == 2


def test_yaw_offset_relocalize_recover_tracking_and_close_wall_bump(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：VRChat 重生/键盘转向引入偏航偏移时 relocalize Pass 2 仍可对齐找回；recover_tracking 可解开失败锁；0.7~1.2 m 慢速贴墙也能触发碰壁停车。"""
    import math
    from unittest import mock
    import backend.nav_loop as nl
    from backend.nav_grid import FREE, GridMeta, NavGrid
    from backend.nav_loop import KeyframeFeatures, LoopCloser, LoopConfig, _rot_z_3x3
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    def _feat() -> KeyframeFeatures:
        des = np.ones((70, 32), dtype=np.uint8)
        uv = np.zeros((70, 2), dtype=np.float32)
        xyz = np.ones((70, 3), dtype=np.float32)
        return KeyframeFeatures(uv=uv, des=des, xyz=xyz, des3d=des.copy(),
                                K=np.eye(3, dtype=np.float32), size=(160, 90), eye_y=0.0)

    # 1) VRChat 重生/手动键盘转向导致 HMD 相对地图偏航旋转 120°：Pass 1 拒掉后 Pass 2 纯竖轴偏航对齐成功
    lc = LoopCloser(LoopConfig(world_scale=1.0, bow_vocab="", bow_candidates=0, min_inliers=20))
    T0 = np.eye(4)
    f0 = _feat()
    lc.add_keyframe(0, T0, 0.0, f0)
    yaw_shift = math.radians(120.0)
    T_rotated = np.eye(4)
    T_rotated[:3, :3] = _rot_z_3x3(-yaw_shift)  # HMD 指向 -120°，视觉实际正对地图 0°（需 +120° 对齐）
    T_rotated[0, 3] = 15.0
    monkeypatch.setattr(
        nl, "relative_pose",
        lambda fa, fb, cfg: (
            {"R_ab": np.eye(3), "t_ab": np.array([0.2, 0.1, 0.0]), "inliers": 72, "coverage": 0.35, "reproj_px": 1.1},
            "ok",
        ) if fa is f0 else (None, "few_matches"),
    )
    match = lc.relocalize(T_rotated, _feat())
    assert match is not None and match["a"] == 0
    assert lc.last_reloc_reason == "ok_yaw_aligned"
    assert abs(float(match["yaw_offset_deg"]) - 120.0) < 0.5

    # 非纯偏航（绕 X 轴歪 25°）必须被 Pass 2 拒绝
    a_tilt = math.radians(25.0)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a_tilt), -math.sin(a_tilt)], [0.0, math.sin(a_tilt), math.cos(a_tilt)]])
    T_tilted = T_rotated.copy()
    T_tilted[:3, :3] = rx @ T_rotated[:3, :3]
    assert lc.relocalize(T_tilted, _feat()) is None
    assert lc.last_reloc_reason == "tilt_mismatch"

    # 2) recover_tracking(mode="relocalize") 解锁 respawn_reloc_failed 并清 HMD 参考
    now_t = [100.0]
    moves: list[tuple[float, int]] = []
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda f, ms: moves.append((f, ms)),
        send_turn=lambda _r: None, stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0, bump_barrier_detect=True),
        clock=lambda: now_t[0],
    )
    nav.loops = lc
    nav.mapper.add_keyframe(0, np.zeros((1, 3), np.float32), np.eye(4))
    nav._respawn_reloc_failed = True
    nav._hmd_standing_ref = np.array([0.0, 1.5, 0.0])
    with mock.patch.object(OnlineNavigator, "running", new_callable=mock.PropertyMock, return_value=True):
        res_reloc = nav.recover_tracking(mode="relocalize", reason="test_ui")
    assert res_reloc["ok"] is True and res_reloc["mode"] == "relocalize"
    assert nav._respawn_reloc_failed is False and nav._respawn_reloc_pending is True
    assert nav._hmd_standing_ref is None

    # 3) 0.7~1.2 m 近墙慢速推墙（avoid_slow 压低 forward 至 0.18、碰撞体微滑 v_cur=0.14）同样触发 bump_barrier 并立即归零 forward
    nav._respawn_reloc_pending = False
    nav._respawn_reloc_failed = False
    g = np.full((60, 60), FREE, dtype=np.uint8)
    nav.session.ng = NavGrid(g, GridMeta(resolution_m=0.1, origin_xy_m=(0.0, 0.0), world_scale=1.0))
    nav.session.mode = "goto"
    nav._near = False
    nav._clearance = (0.95, 2.0, 2.0)  # 旧版要求 dc >= 1.2，这里故意落在 0.95 m 盲区
    nav._floor_safe = (True, 180, 0, False)
    nav.dr._v = np.array([0.14, 0.0], dtype=float)  # 旧版要求 v_cur < 0.08，这里故意模拟贴墙微滑
    nav._est = lambda offset=None: {"state": "localized", "xy": (3.0, 3.0), "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    monkeypatch.setattr(nav.session, "step", lambda _est, local_stop=False: {"state": "following", "forward": 0.45, "turn_rate": 0.0})
    monkeypatch.setattr(nav, "_request_map_update", lambda: None)

    moves.clear()
    seen_added: list[object] = []
    trigger_moves_delta: int | None = None
    for i in range(12):
        now_t[0] = 200.0 + i * 0.2
        nav._stereo_at = now_t[0]
        before_m = len(moves)
        nav._control_tick(now_t[0])
        if nav._last_step.get("bump_barrier_added") is not None:
            seen_added.append(nav._last_step["bump_barrier_added"])
            trigger_moves_delta = len(moves) - before_m
    assert len(nav.session._bump_barriers) == 1
    assert len(seen_added) == 1
    assert trigger_moves_delta == 0  # 触发碰壁那一拍必须立刻归零前推，不再继续顶墙


def test_explore_reports_start_unknown_on_isolated_walked_unk_island() -> None:
    """复现 s4：冷启动重复 (0, 0) walked 点在 UNK 盲区造出 1 格 center 孤岛时仍报 start_unknown 并记录 frontiers 耗时。"""
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession

    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    dup_walked = [np.zeros((6, 2), dtype=float)]
    m.walked = lambda: dup_walked  # type: ignore[method-assign]

    # 1) 空心 UNK 盲区 + 6 个重复 (0, 0) walked 点：snap_to_center 返回 1 格孤岛，但分量内无 FREE 格
    g_donut = np.full((80, 80), UNK, dtype=np.uint8)
    meta = GridMeta(resolution_m=0.1, origin_xy_m=(-4.0, -4.0), world_scale=1.0)
    ng_probe = NavGrid(g_donut.copy(), meta)
    for r in range(80):
        for c in range(80):
            wx, wy = ng_probe.to_world((r, c))
            if 1.4 <= math.hypot(wx, wy) <= 2.8:
                g_donut[r, c] = FREE
    ng_probe = NavGrid(g_donut.copy(), meta)
    ng_probe.build(radius_m=0.32, walked=dup_walked)
    sn = ng_probe.snap_to_center((0.0, 0.0), 0.5)
    assert sn is not None and ng_probe.grid[sn[0]] == UNK
    assert int((ng_probe.labels == ng_probe.labels[sn[0]]).sum()) == 1

    m.rasterize = lambda extra=None: NavGrid(g_donut.copy(), meta)  # type: ignore[method-assign]
    sess = NavSession(m, radius_m=0.32)
    sess.explore()
    info = sess.on_map_update({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert sess.mode == "explore"
    assert info["accepted"] is False and info["reason"] == "start_unknown"
    assert "frontiers" in sess.last_timing and sess.last_timing["frontiers"] >= 0.0

    # 2) 四周被 OCC 围死的已探完房间（即使也有重复 walked 点）：分量含 FREE -> 仍报 done / no_frontier
    g_closed = np.full((40, 40), OCC, dtype=np.uint8)
    meta2 = GridMeta(resolution_m=0.1, origin_xy_m=(-2.0, -2.0), world_scale=1.0)
    g_closed[10:30, 10:30] = FREE
    m.rasterize = lambda extra=None: NavGrid(g_closed.copy(), meta2)  # type: ignore[method-assign]
    sess.explore()
    info2 = sess.on_map_update({"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert sess.mode == "done" and info2["reason"] == "no_frontier"
    assert "frontiers" in sess.last_timing


def test_frontiers_and_explore_ignore_unk_walked_strip_near_outer_free() -> None:
    """复现 s6：脱盲缓行中途 walked UNK 细条距外圈 FREE < reach_m（含 0 格或 1 格杂 FREE）时，仍报 start_unknown 且不落 UNK 目标。"""
    from backend.nav_grid import FREE, UNK, GridMeta, NavGrid
    from backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession, frontiers

    meta = GridMeta(resolution_m=0.1, origin_xy_m=(-4.0, -4.0), world_scale=1.0)
    g_base = np.full((80, 80), UNK, dtype=np.uint8)
    probe = NavGrid(g_base.copy(), meta)
    for r in range(80):
        for c in range(80):
            wx, wy = probe.to_world((r, c))
            if 1.6 <= math.hypot(wx, wy) <= 3.2:
                g_base[r, c] = FREE

    # walked 从 (0, 0) 走到 (1.0, 0.0)：距外圈 FREE（1.6 m）仅 0.6 m <= reach_m，但中间仍隔 UNK 沟壑
    walked_strip = [np.column_stack([np.linspace(0.0, 1.0, 11), np.zeros(11)])]
    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    m.add_keyframe(0, np.zeros((1, 3), np.float32), np.eye(4))
    m.walked = lambda: walked_strip  # type: ignore[method-assign]
    m.rasterize = lambda extra=None: NavGrid(g_base.copy(), meta)  # type: ignore[method-assign]
    ng0 = NavGrid(g_base.copy(), meta)
    ng0.build(radius_m=0.32, walked=walked_strip)
    assert frontiers(ng0, (1.0, 0.0), limit=20) == []

    sess = NavSession(m, radius_m=0.32)
    sess.explore()
    info0 = sess.on_map_update({"state": "localized", "xy": (1.0, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert sess.mode == "explore" and info0["accepted"] is False
    assert info0["reason"] == "start_unknown" and info0["frontiers"] == 0

    # 细条前端贴到 1 格杂 FREE（< 0.25 m²）仍未连通外圈主 FREE：继续报 start_unknown，不误报 frontier_too_close 或拉回原点
    g_one = g_base.copy()
    sn_tip = ng0.snap_to_center((1.0, 0.0), 0.2)
    assert sn_tip is not None
    g_one[sn_tip[0]] = FREE
    m.rasterize = lambda extra=None: NavGrid(g_one.copy(), meta)  # type: ignore[method-assign]
    info1 = sess.on_map_update({"state": "localized", "xy": (1.0, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert sess.mode == "explore" and info1["accepted"] is False
    assert info1["reason"] == "start_unknown" and info1["frontiers"] == 0

    # 走出盲区连上外圈 FREE（走到 2.1 m 处）：立刻返回 ok，且每个 frontier 目标格本身都是 FREE
    walked_out = [np.column_stack([np.linspace(0.0, 2.1, 22), np.zeros(22)])]
    m.walked = lambda: walked_out  # type: ignore[method-assign]
    ng2 = NavGrid(g_base.copy(), meta)
    ng2.build(radius_m=0.32, walked=walked_out)
    fs2 = frontiers(ng2, (2.1, 0.0), limit=20)
    assert len(fs2) > 0
    for f in fs2:
        rc = ng2.to_cell(f.goal_xy_m)
        assert rc is not None and ng2.grid[rc] == FREE
    m.rasterize = lambda extra=None: NavGrid(g_base.copy(), meta)  # type: ignore[method-assign]
    info2 = sess.on_map_update({"state": "localized", "xy": (2.1, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert info2["accepted"] is True and info2["reason"] == "ok" and info2["frontiers"] > 0


def test_geodesic_and_frontiers_fast_matches_heapq_and_edges() -> None:
    """scipy 测地距离与 ROI 裁剪 frontiers 与纯 Python heapq 回退语义一致（含 mask[start]=False 与四边边界）。"""
    import cv2
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_mapping import Frontier, _geodesic, _geodesic_heapq, frontiers

    rng = np.random.default_rng(42)
    mask = rng.random((35, 42)) > 0.28
    mask[10:25, 20] = False
    mask[17, 20] = True  # 单格窄门
    for start, force_false in [((5, 5), False), ((5, 5), True), ((0, 0), False), ((34, 41), False)]:
        m = mask.copy()
        m[start] = not force_false
        d_fast = _geodesic(m, start)
        d_ref = _geodesic_heapq(m, start)
        assert np.array_equal(np.isfinite(d_fast), np.isfinite(d_ref))
        fin = np.isfinite(d_ref)
        assert np.max(np.abs(d_fast[fin] - d_ref[fin])) == 0.0

    # 单格/空掩码
    empty = np.zeros((6, 6), dtype=bool)
    assert np.array_equal(_geodesic(empty, (2, 3)), _geodesic_heapq(empty, (2, 3)))

    # 贴近栅格四边的 frontier（验证紧致 ROI cv2.dilate 在图像边界与整图一致）
    g = np.full((30, 32), FREE, dtype=np.uint8)
    g[0, :12] = UNK
    g[-1, 18:] = UNK
    g[8:22, 0] = UNK
    g[6:20, -1] = UNK
    g[12:18, 14:16] = OCC
    meta = GridMeta(resolution_m=0.1, origin_xy_m=(0.0, 0.0), world_scale=1.0)
    ng = NavGrid(g, meta)
    ng.build(radius_m=0.2)
    start_xy = ng.to_world((15, 8))
    fs_fast = frontiers(ng, start_xy, limit=50)
    assert len(fs_fast) > 0

    # 对照整图膨胀 + heapq
    s, _ = ng.snap_to_center(start_xy, 0.5)
    cw = ng.meta.cell_world_m
    touch = cv2.dilate((g == UNK).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    n, lab = cv2.connectedComponents(((g == FREE) & touch).astype(np.uint8), connectivity=8)
    geo = _geodesic_heapq(ng.center & (ng.labels == ng.labels[s]), s)
    k = max(1, int(math.ceil(0.6 / cw)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    sizes = np.bincount(lab.ravel(), minlength=n)
    blk = max(1, int(round(1.5 / cw)))
    rr_e, cc_e = np.nonzero(lab > 0)
    keys = lab[rr_e, cc_e].astype(np.int64) * 1_000_000 + (rr_e // blk) * 1000 + (cc_e // blk)
    best: dict[tuple[int, int], Frontier] = {}
    for key in np.unique(keys):
        comp = int(key // 1_000_000)
        sel = keys == key
        if sizes[comp] * cw < 0.5 or sel.sum() * cw < 0.5:
            continue
        mm = np.zeros(g.shape, np.uint8)
        mm[rr_e[sel], cc_e[sel]] = 1
        cand = (cv2.dilate(mm, ker) > 0) & np.isfinite(geo)
        if not cand.any():
            continue
        rr, cc = np.nonzero(cand)
        j = int(np.argmin(geo[rr, cc]))
        rc = (int(rr[j]), int(cc[j]))
        f = Frontier(ng.to_world(rc), float(geo[rc]) * cw, float(sel.sum()) * cw)
        if rc not in best or f.size_m > best[rc].size_m:
            best[rc] = f
    fs_ref = sorted(best.values(), key=lambda f: f.path_dist_m)[:50]
    assert fs_fast == fs_ref


def test_dsh_nav_ctl_forwards_goal_snapped_m(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """dsh_nav_ctl goto-landmark --wait 应透出后端返回的 goal_snapped_m。"""
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "dsh_nav_ctl_under_test", Path("research/tools/dsh_nav_ctl.py")
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeCli:
        def __init__(self, resp: dict) -> None:
            self._resp = resp

        def post(self, path: str, body: dict) -> dict:
            assert path == "/worldmodel/navmesh/goto_landmark"
            return dict(self._resp)

    monkeypatch.setattr(mod, "_resolve_endpoint", lambda *a, **kw: ("http://127.0.0.1:1", "tok"))
    monkeypatch.setattr(mod, "_wait_loop", lambda *a, **kw: {"ok": True, "reason": "arrived"})
    for resp, expected in [
        ({"ok": True, "landmark": {"entity_id": "e1"}, "goal_xy_m": [1.0, 2.0], "goal_snapped_m": 0.301}, 0.301),
        ({"ok": True, "landmark": {"entity_id": "e1"}, "goal_xy_m": [1.0, 2.0]}, None),
    ]:
        monkeypatch.setattr(mod, "NavClient", lambda *a, _r=resp, **kw: _FakeCli(_r))
        rc = mod.main(["goto-landmark", "--id", "e1", "--wait"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        if expected is None:
            assert "goal_snapped_m" not in payload
        else:
            assert payload["goal_snapped_m"] == expected


def test_loop_closer_stationary_chain_resists_stretch() -> None:
    """原地静止边（path==0 且 Δdr==0）应刚性锚定，不再被跨段回环拉成 0.5–0.9 m 重影条。"""
    from backend.nav_loop import LoopCloser, LoopConfig, _Loop

    ws = 0.65
    lc = LoopCloser(LoopConfig(world_scale=ws, bow_candidates=0, odo_sigma0_m=0.06, odo_sigma_frac=0.06,
                               loop_sigma_m=0.05, loop_sigma_frac=0.0))
    k = 0
    for i in range(6):
        T = np.eye(4)
        T[0, 3] = i * 0.5 / ws
        lc.add_keyframe(k, T, i * 0.5, None)
        k += 1
    stay_start = k - 1
    T_stay = np.eye(4)
    T_stay[0, 3] = 5 * 0.5 / ws
    for _ in range(60):
        lc.add_keyframe(k, T_stay, 5 * 0.5, None)
        k += 1
    stay_end = k - 1
    for i in range(1, 6):
        T = np.eye(4)
        T[0, 3] = (5 + i) * 0.5 / ws
        lc.add_keyframe(k, T, (5 + i) * 0.5, None)
        k += 1
    last = k - 1
    # 施加一条 2.0 m 纵向拉偏回环，验证 60 帧静止点内部仍紧致（< 0.02 m）
    z_vec = np.array([10 * 0.5 / ws, 2.0 / ws])
    lc.loops.append(_Loop(0, last, z_vec, 0.05, {"inliers": 80}, weight=1.0))
    assert lc.optimize() is not False
    ps = lc.poses()
    p0 = ps[stay_start][:2, 3] * ws
    spread = max(float(np.linalg.norm(ps[i][:2, 3] * ws - p0)) for i in range(stay_start, stay_end + 1))
    assert spread < 0.02, f"stationary spread too large: {spread:.4f} m"


def test_stereo_frame_fingerprint_and_osc_lag_default() -> None:
    """冻帧指纹跳过小图/纯平帧，精准区分纹理变化；osc_lag_s 默认值为 0.12 s。"""
    from backend.nav_online import DeadReckoner, OnlineNavConfig, stereo_frame_fingerprint

    assert OnlineNavConfig().osc_lag_s == pytest.approx(0.12)
    assert DeadReckoner(1.0).lag == pytest.approx(0.12)

    small = np.zeros((32, 32), dtype=np.uint8)
    assert stereo_frame_fingerprint(small, small) is None
    flat = np.full((90, 160), 128, dtype=np.uint8)
    assert stereo_frame_fingerprint(flat, flat) is None

    rng = np.random.default_rng(123)
    img_l = rng.integers(0, 256, size=(90, 160), dtype=np.uint8)
    img_r = rng.integers(0, 256, size=(90, 160), dtype=np.uint8)
    fp1 = stereo_frame_fingerprint(img_l, img_r)
    assert fp1 is not None
    assert stereo_frame_fingerprint(img_l.copy(), img_r.copy()) == fp1
    img_l2 = img_l.copy()
    img_l2[10, 20] = np.uint8((int(img_l2[10, 20]) + 1) % 256)
    assert stereo_frame_fingerprint(img_l2, img_r) != fp1


def test_nav_grid_astar_scipy_matches_heapq_and_invalidates_on_mutation() -> None:
    """大图 scipy Dijkstra 与 heapq A* 最优代价一致，且原地改 center 时自动失效缓存。"""
    from backend.nav_grid import FREE, OCC, GridMeta, NavGrid

    g = np.full((90, 90), FREE, dtype=np.uint8)
    g[25:65, 45] = OCC
    g[45, 45] = FREE  # 单格门洞
    ng = NavGrid(g, GridMeta(resolution_m=0.1, origin_xy_m=(0.0, 0.0), world_scale=1.0))
    ng.build(radius_m=0.2)
    cost = ng._cost()
    s, t = (15, 15), (75, 75)
    assert ng._astar(s, s) == [s]
    p_sp = ng._astar(s, t)
    p_hq = ng._astar_heapq(s, t, cost)
    assert p_sp is not None and p_hq is not None

    def _pc(path: list[tuple[int, int]]) -> float:
        return sum(math.hypot(r1 - r0, c1 - c0) * float(cost[r1, c1]) for (r0, c0), (r1, c1) in zip(path, path[1:]))

    assert abs(_pc(p_sp) - _pc(p_hq)) < 1e-9

    # cost[s] == inf 时仍应与 heapq 一致向外展开
    cost_inf = cost.copy()
    cost_inf[s] = np.inf
    p_sp_inf = ng._astar_scipy(s, t, cost_inf)
    p_hq_inf = ng._astar_heapq(s, t, cost_inf)
    assert p_sp_inf is not None and p_hq_inf is not None

    # 原地堵死整条中线：缓存 CRC 必须失效并返回 None
    ng.center[:, 45] = False
    assert ng._astar(s, t) is None


def test_stall_scan_accumulates_time_across_reason_flips() -> None:
    """blocked 原因在中途交替抖动（< STALL_SCAN_S）时应累计已扫时长，不能无限刷新扫描预算。"""
    from backend.nav_grid import FREE, GridMeta, NavGrid
    from backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession

    now = [0.0]
    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    sess = NavSession(m, radius_m=0.25, clock=lambda: now[0])
    sess.ng = NavGrid(np.full((20, 20), FREE, np.uint8), GridMeta(0.1, (-1.0, -1.0), 1.0))
    sess.goto((5.0, 5.0))
    sess._awaiting = False
    sess.follower = None
    est = {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1}
    reasons = ["start_obstacle", "start_too_narrow"]
    # 每次切原因后等过 STALL_S (2.5s) 并扫 4.0s（< STALL_SCAN_S 6.0s），重复 10 轮后预算必须耗尽
    for i in range(10):
        sess.last = {"reason": reasons[i % 2]}
        sess.step(est)
        now[0] += sess.STALL_S + 0.1
        sess.step(est)
        now[0] += 4.0
        sess.step(est)
    assert sess._scan_budget == 0
    now[0] += sess.STALL_S + 0.1
    assert sess.step(est)["state"] == "blocked"


def test_osc_isolated_receiver_preserves_timestamps_under_parent_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    """独立 OSC 接收子进程在主进程延迟消费时仍保留各 UDP 包到达时的真实 perf_counter() 时间戳。"""
    import socket
    import threading
    import time
    from tests import _bootstrap  # noqa: F401
    from neko_anyadance_body.config import VrchatOscConfig
    from neko_anyadance_body.osc import VrchatOscBridge, encode_osc_message

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    bridge = VrchatOscBridge(VrchatOscConfig(
        listen_host="127.0.0.1",
        listen_port=port,
        allowed_sender="127.0.0.1",
    ))
    gate = threading.Event()
    orig_recv = bridge._receive_once

    def _gated_recv() -> None:
        gate.wait(timeout=1.0)
        orig_recv()

    monkeypatch.setattr(bridge, "_receive_once", _gated_recv)
    bridge.start()
    try:
        assert bridge.snapshot()["receiver_isolated"] is True
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        send_ts: list[float] = []
        try:
            sender.sendto(encode_osc_message("/avatar/parameters/VelocityX", (0.0,)), ("127.0.0.1", port))
            time.sleep(0.02)
            for v in (3.0, 1.5, 0.0):
                send_ts.append(time.perf_counter())
                sender.sendto(encode_osc_message("/avatar/parameters/VelocityZ", (v,)), ("127.0.0.1", port))
                time.sleep(0.06)
        finally:
            sender.close()
        # 模拟主进程卡顿 150 ms 后才释放消费
        time.sleep(0.15)
        wake_t = time.perf_counter()
        gate.set()
        deadline = time.perf_counter() + 2.0
        hist = []
        while time.perf_counter() < deadline:
            hist = bridge.motion_history()
            if len(hist) >= 3:
                break
            time.sleep(0.01)
        assert len(hist) >= 3
        got_ts = [h["velocity_z_timestamp"] for h in hist[-3:]]
        # 时间戳应早于主进程醒来时刻，且首尾跨度接近真实发送间隔（~120 ms，而非挤在 <10 ms 内）
        assert got_ts[0] < wake_t - 0.15
        assert 0.07 <= (got_ts[2] - got_ts[0]) <= 0.25
    finally:
        gate.set()
        bridge.stop()
    assert bridge._receive_proc is None


def test_xsession_async_worker_does_not_block_mapping_and_drains_prior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """跨会话 on_keyframe 卸载到后台线程后，慢盘读/验证不阻塞建图线程，确认约束回流 prior，stop 前排空再 write_back。"""
    import threading
    import time
    from types import SimpleNamespace
    from neko_anyadance_body.backend import nav_xsession
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    # 1) constraints.jsonl 追加不再调 os.fsync（避免机械硬盘全盘写屏障拖慢建图）
    fsync_calls: list[int] = []
    monkeypatch.setattr(nav_xsession.os, "fsync", lambda fd: fsync_calls.append(fd))
    tr = nav_xsession.XSessionTracker.__new__(nav_xsession.XSessionTracker)
    tr.cfg = nav_xsession.XSessionConfig(yaw_consensus=False)
    tr.world_dir = tmp_path
    tr.sid = "NEW"
    tr._lock = threading.Lock()
    tr._n_confirmed = 0
    tr._recent = __import__("collections").deque(maxlen=4)
    tr._rejects = {}
    tr._yaw_pool = {}
    tr._index = SimpleNamespace(doc=lambda _i: ("OLD", 7, np.zeros(2), np.eye(3)))
    monkeypatch.setattr(
        nav_xsession, "relative_pose",
        lambda *_a, **_kw: ({"R_ab": np.eye(3), "t_ab": np.array([0.1, 0.0, 0.0]),
                             "inliers": 80, "coverage": 0.4, "reproj_px": 0.8}, ""),
    )
    feat = SimpleNamespace(K=np.eye(3, dtype=np.float32), size=(640, 360), eye_y=0.0)
    rec = tr._verify_one(0, 0.7, feat, np.eye(3), 1.0, 3, _kf=(np.zeros((60, 3), np.float32), np.zeros((60, 32), np.uint8)))
    assert rec is not None and fsync_calls == []
    assert (tmp_path / "xsession" / "constraints.jsonl").read_text(encoding="utf-8").strip()

    # 2) 慢速 on_keyframe 不阻塞 _mapping_loop，且确认约束能被回流到 _prior；_end_xsession 先排空再 write_back
    _nav_kw = dict(motion_history=lambda: [], send_move=lambda _f, _ms: None,
                   send_turn=lambda _r: None, stop_motion=lambda: None, drive_block_reason=lambda: None)
    nav = OnlineNavigator(cfg=OnlineNavConfig(loop_closure=False, decoupled=True, map_min_interval_s=0.01), **_nav_kw)
    started = threading.Event()
    release = threading.Event()
    first_flush = threading.Event()
    order: list[str] = []
    prior_got: list[dict] = []

    class _SlowXs:
        world_dir = tmp_path
        def on_keyframe(self, k, feat, dist, R, refresh):
            order.append(f"xs_start:{k}")
            started.set()
            release.wait(timeout=2.0)
            order.append(f"xs_done:{k}")
            return [{"new_kf": k, "old_sid": "OLD", "old_kf": 1}]
        def write_back(self, table):
            order.append("write_back")
            return {"written": False}
        def status(self):
            return {"active": True}

    xs = _SlowXs()
    nav._xs = xs  # type: ignore[assignment]
    nav._prior = SimpleNamespace(add_constraints=prior_got.extend, status=lambda: {"state": "idle"})  # type: ignore[assignment]
    nav._start_xs_worker(xs)  # type: ignore[arg-type]
    nav._mem_flushed_at = nav._clock()
    nav._pending.append(("kf", (0, np.zeros((1, 3), np.float32), np.eye(4), 0.0, object(), 1.0, False, None, None)))

    class _Rec:
        images = False
        img_max_w = 0
        def keyframe(self, *a, **kw): pass
        def line(self, *a, **kw): pass
        def flush(self):
            first_flush.set()

    nav.recorder = _Rec()  # type: ignore[assignment]
    t0 = time.perf_counter()
    map_th = threading.Thread(target=nav._mapping_loop, daemon=True)
    map_th.start()
    assert first_flush.wait(timeout=0.35)  # 没等 release（2 s），建图线程立刻完成入队与 flush
    assert (time.perf_counter() - t0) < 0.35
    assert started.wait(timeout=1.0)
    # 放行 worker，验证 confirmed 在运行期回流到 _prior，且 _end_xsession 顺序在 write_back 之前
    release.set()
    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline and not prior_got:
        time.sleep(0.01)
    nav._stop.set()
    nav._map_event.set()
    map_th.join(timeout=2.0)
    assert prior_got == [{"new_kf": 0, "old_sid": "OLD", "old_kf": 1}]
    nav._end_xsession("S1")
    assert order == ["xs_start:0", "xs_done:0", "write_back"]

    # 3) _stop_xs_worker 在 worker 仍卡死超时时跳过 write_back 并留痕错误（不并发碰 _words）
    nav2 = OnlineNavigator(cfg=OnlineNavConfig(loop_closure=False), **_nav_kw)
    stuck_gate = threading.Event()
    stuck_started = threading.Event()
    wb_called: list[bool] = []

    class _StuckXs:
        def on_keyframe(self, *a, **kw):
            stuck_started.set()
            stuck_gate.wait(timeout=3.0)
            return [{"new_kf": 0}]
        def write_back(self, table):
            wb_called.append(True)
            return {"written": True}

    sxs = _StuckXs()
    nav2._xs = sxs  # type: ignore[assignment]
    nav2._prior = SimpleNamespace(add_constraints=prior_got.extend)  # type: ignore[assignment]
    nav2._start_xs_worker(sxs)  # type: ignore[arg-type]
    nav2._xs_q.put((0, None, 0.0, np.eye(3), False))  # type: ignore[union-attr]
    assert stuck_started.wait(timeout=1.0)
    monkeypatch.setattr(nav2, "_stop_xs_worker", lambda timeout_s=5.0: OnlineNavigator._stop_xs_worker(nav2, timeout_s=0.05))
    try:
        nav2._end_xsession("S2")
    finally:
        stuck_gate.set()
    assert wb_called == []
    assert any("xsession_end" in str(e) for e in nav2._errors)


def test_schedule_semantic_save_and_kf_slow_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """周期语义保存异步非重叠且 _end_semantic 前会 join；单帧入图 >= 250 ms 时记录 kf_slow 分段。"""
    import threading
    import time
    from types import SimpleNamespace
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    _nav_kw = dict(motion_history=lambda: [], send_move=lambda _f, _ms: None,
                   send_turn=lambda _r: None, stop_motion=lambda: None, drive_block_reason=lambda: None)
    nav = OnlineNavigator(cfg=OnlineNavConfig(loop_closure=False), **_nav_kw)
    save_started = threading.Event()
    save_release = threading.Event()
    calls: list[int] = []

    class _Sm:
        cfg = SimpleNamespace(auto_save=True)
        revision = 2
        _session_id = "s1"
        def save(self, path):
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                save_started.set()
                save_release.wait(timeout=2.0)
            return 2
        def close_session(self):
            self._session_id = "s1__closed"
        def status(self):
            return {"entities": 0, "revision": 2}

    sm = _Sm()
    nav._semantic = sm  # type: ignore[assignment]
    nav._mem = SimpleNamespace(dir=tmp_path, session_id="s1")  # type: ignore[assignment]
    t0 = time.perf_counter()
    nav._schedule_semantic_save(sm)  # type: ignore[arg-type]
    nav._schedule_semantic_save(sm)  # type: ignore[arg-type]  # 去重：不并发开第二条线程
    assert (time.perf_counter() - t0) < 0.2
    assert save_started.wait(timeout=1.0)
    assert len(calls) == 1
    end_done = threading.Event()
    def _do_end():
        nav._end_semantic()
        end_done.set()
    th = threading.Thread(target=_do_end, daemon=True)
    th.start()
    time.sleep(0.05)
    assert not end_done.is_set()
    save_release.set()
    assert end_done.wait(timeout=2.0)
    assert len(calls) == 2  # 后台周期保存 + _end_semantic 强制保存

    # kf_slow 事件分段校验（模拟 xs 耗时 ~280 ms）
    nav2 = OnlineNavigator(cfg=OnlineNavConfig(loop_closure=False), **_nav_kw)
    events: list[dict] = []
    class _Rec:
        images = False
        img_max_w = 0
        def keyframe(self, *a, **kw): pass
        def line(self, name, obj):
            if name == "events":
                events.append(obj)
        def flush(self):
            nav2._stop.set()
    nav2.recorder = _Rec()  # type: ignore[assignment]
    nav2._mem_flushed_at = nav2._clock()
    nav2._xs = SimpleNamespace(on_keyframe=lambda *a, **kw: (time.sleep(0.28), [])[1])  # type: ignore[assignment]
    nav2._pending.append(("kf", (4, np.zeros((1, 3), np.float32), np.eye(4), 0.0, object(), 5.0, False, None, None)))
    nav2._mapping_loop()
    slow = [e for e in events if e.get("kind") == "kf_slow"]
    assert len(slow) == 1 and slow[0]["k"] == 4 and slow[0]["ms"] >= 250.0
    assert set(slow[0]["seg"].keys()) == {"loop", "mapper", "mem", "xs", "rec", "up", "sem"}
    assert slow[0]["seg"]["xs"] >= 200.0


def test_blind_spot_exit_wait_map_and_dsh_ctl_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    """脱盲缓行结束后等待含脱盲帧的新 map_updates 才解除 wait_map；dsh_nav_ctl 在脱盲后 12 s 宽限期内不误取消。"""
    import importlib.util
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    moves: list[tuple[float, int]] = []
    nav = OnlineNavigator(
        motion_history=lambda: [],
        send_move=lambda f, ms: moves.append((f, ms)),
        send_turn=lambda _r: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False, control_hz=10.0, cold_start_exit=True),
    )
    pos = [0.0, 0.0]
    nav._est = lambda: {"state": "localized", "xy": (pos[0], pos[1]), "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav.session.mode = "explore"
    nav.session.step = lambda est, local_stop=False: (  # type: ignore[method-assign]
        {"state": "blocked", "reason": "start_unknown", "forward": 0.0, "turn_rate": 0.0}
    )
    nav._clearance = (2.5, 1.5, 1.5)
    nav._floor_safe = (True, 500, 0, False)
    nav._near = False
    nav._map_updates = 10
    nav._map_published_kf = 58
    nav._kf_next_id = 64  # 最新提交帧为 63

    nav._stereo_at = 1.0
    nav._control_tick(1.0)
    assert nav._last_step["state"] == "blind_spot_exit"
    pos[0] = 1.7
    nav._stereo_at = 3.0
    nav._control_tick(3.0)
    assert nav._blind_exit_used is True
    assert nav._last_step["state"] == "wait_map" and nav._last_step["reason"] == "blind_exit_wait_map"

    # 旧帧（59 < 63）推高 map_updates 仍继续等待
    nav._map_updates = 11
    nav._map_published_kf = 59
    nav._stereo_at = 5.0
    nav._control_tick(5.0)
    assert nav._last_step["state"] == "wait_map"

    # 含 63 帧的新图发布后退出等待（若 session 仍报 start_unknown 则如实露出 blocked）
    nav._map_published_kf = 63
    nav._stereo_at = 5.5
    nav._control_tick(5.5)
    assert nav._last_step["state"] == "blocked" and nav._last_step["reason"] == "start_unknown"

    # 超时 6.0 s 也必退出等待（不永久挂起）
    nav._blind_exit_used = False
    nav._reset_avoid()
    pos[0] = 0.0
    nav._map_published_kf = 60
    nav._stereo_at = 20.0
    nav._control_tick(20.0)
    pos[0] = 1.8
    nav._stereo_at = 21.0
    nav._control_tick(21.0)
    assert nav._last_step["state"] == "wait_map"
    nav._stereo_at = 27.5
    nav._control_tick(27.5)
    assert nav._last_step["state"] == "blocked"

    # dsh_nav_ctl._wait_loop 宽限窗校验
    spec = importlib.util.spec_from_file_location("dsh_nav_ctl_grace_test", Path("research/tools/dsh_nav_ctl.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _run_wait(seq: list[tuple[float, dict]]):
        idx = {"i": 0}
        cancelled = {"n": 0}
        class _Cli:
            def get(self, _path):
                i = min(idx["i"], len(seq) - 1)
                idx["i"] += 1
                return seq[i][1]
            def post(self, _path, _body):
                cancelled["n"] += 1
                return {"ok": True}
        monkeypatch.setattr(mod.time, "monotonic", lambda: seq[min(max(idx["i"] - 1, 0), len(seq) - 1)][0])
        monkeypatch.setattr(mod.time, "sleep", lambda _dt: None)
        res = mod._wait_loop(_Cli(), timeout_s=40.0, poll_s=0.25, stall_s=30.0, blocked_s=4.0, auto_cancel=True)
        return res, cancelled["n"]

    def _st(mode, state, reason, x=0.0):
        return {"running": True, "mode": mode, "pose": {"xy_m": [x, 0.0], "theta_rad": 0.0},
                "last_step": {"state": state, "reason": reason}, "last_plan": {}, "semantic": {}}

    # 脱盲缓行后 6 s 都在 start_unknown，第 7 s 恢复 following 并完成 -> 不应被 4 s blocked_s 误取消
    res_ok, n_c = _run_wait([
        (0.0, _st("explore", "blind_spot_exit", "start_unknown", 0.0)),
        (1.0, _st("explore", "blind_spot_exit", "start_unknown", 1.7)),
        (2.0, _st("explore", "blocked", "start_unknown", 1.7)),
        (7.0, _st("explore", "blocked", "start_unknown", 1.7)),
        (8.0, _st("explore", "following", "ok", 2.0)),
        (9.0, _st("done", "done", "no_frontier", 3.0)),
    ])
    assert res_ok["ok"] is True and n_c == 0

    # 超过 12 s 宽限 + 4 s blocked_s 仍 blocked -> 正常取消
    res_fail, n_c2 = _run_wait([
        (0.0, _st("explore", "blind_spot_exit", "start_unknown", 1.7)),
        (10.0, _st("explore", "blocked", "start_unknown", 1.7)),
        (12.5, _st("explore", "blocked", "start_unknown", 1.7)),
        (17.0, _st("explore", "blocked", "start_unknown", 1.7)),
    ])
    assert res_fail["ok"] is False and res_fail["done_reason"] == "blocked:start_unknown" and n_c2 == 1

    # 仅原地 start_unknown_scan 未真正走出去 -> 不给 12 s 宽限，按正常 4 s 取消
    res_scan, n_c3 = _run_wait([
        (0.0, _st("explore", "stalled_scan", "start_unknown_scan", 0.0)),
        (1.0, _st("explore", "blocked", "start_unknown", 0.0)),
        (5.5, _st("explore", "blocked", "start_unknown", 0.0)),
    ])
    assert res_scan["ok"] is False and res_scan["done_reason"] == "blocked:start_unknown" and n_c3 == 1


def test_mapper_perf_ground_cache_subcell_dirty_and_tight_sync_acc(monkeypatch: pytest.MonkeyPatch) -> None:
    """_get_ground_model 跨 _kf_base/_kf_ray 仅算一次；亚格平移不标脏；紧致包围盒与清零单遍重建逐格一致。"""
    from neko_anyadance_body.backend import nav_mapping
    from neko_anyadance_body.backend.nav_mapping import KeyframeGridMapper, MapperConfig

    calls = {"n": 0}
    orig_gm = nav_mapping._ground_model
    def _cnt_gm(*a, **kw):
        calls["n"] += 1
        return orig_gm(*a, **kw)
    monkeypatch.setattr(nav_mapping, "_ground_model", _cnt_gm)

    rng = np.random.default_rng(7)
    gnd = np.column_stack([rng.uniform(1.0, 4.0, 600), rng.uniform(-1.5, 1.5, 600), np.full(600, -1.6, np.float32)]).astype(np.float32)
    wall = np.column_stack([np.full(200, 3.0, np.float32), rng.uniform(-0.8, 0.8, 200), rng.uniform(-1.1, 0.0, 200)]).astype(np.float32)
    pts = np.vstack([gnd, wall])
    cfg = MapperConfig(res_m=0.1, world_scale=1.0, ray_clear=True, hi_bands=True, ray_near_exempt=False)
    m = KeyframeGridMapper(cfg)
    for k in range(3):
        T = np.eye(4); T[0, 3] = float(k) * 0.5
        m.add_keyframe(k, pts, T)
    m.rasterize()
    assert calls["n"] == 3  # 每帧 _kf_base 与 _kf_ray 复用同一次 _ground_model（非 6 次）

    # 亚格纯平移（0.01 m << 0.1 m）：不标脏
    sub_poses = {k: m._pose[k].copy() for k in range(3)}
    for k in range(3):
        sub_poses[k][0, 3] += 0.01
    m.update_poses(sub_poses)
    assert m._dirty == set()

    # 全部帧跨格平移（触发 fast & len(work) > len(_applied) 清零单遍重建 + 紧致包围盒 bincount）：与全新重建逐格一致
    big_poses = {k: m._pose[k].copy() for k in range(3)}
    for k in range(3):
        big_poses[k][0, 3] += 1.3
        big_poses[k][1, 3] -= 0.7
    m.update_poses(big_poses)
    assert m._dirty == {0, 1, 2}
    ng_inc = m.rasterize()

    m_fresh = KeyframeGridMapper(cfg)
    for k in range(3):
        m_fresh.add_keyframe(k, pts, big_poses[k])
    ng_fresh = m_fresh.rasterize()
    assert ng_inc.grid.shape == ng_fresh.grid.shape
    assert np.array_equal(ng_inc.grid, ng_fresh.grid)


def test_loop_closer_early_stop_cooldown_and_reproj_busy_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """LoopCloser 支持 max_accept_per_kf 早停与同段 loop_cooldown_m（break_segment 后清除）；语义重投影忙碌时跳过建图侧抢锁。"""
    from types import SimpleNamespace
    from neko_anyadance_body.backend.nav_loop import LoopCloser, LoopConfig, _Loop
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    cfg = LoopConfig(bow_candidates=0, max_candidates=6, min_path_m=1.0, max_accept_per_kf=2, loop_cooldown_m=0.8)
    lc = LoopCloser(cfg)
    feat = SimpleNamespace(des=np.zeros((60, 32), np.uint8), des3d=np.zeros((60, 32), np.uint8))
    ver_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(lc, "_candidates", lambda b: [0, 1, 2, 3] if b >= 4 else [])
    def _fake_ver(a, b):
        ver_calls.append((a, b))
        return _Loop(a, b, np.array([0.0, 0.0]), 0.1, {"inliers": 80}), ""
    monkeypatch.setattr(lc, "_verify", _fake_ver)
    monkeypatch.setattr(lc, "optimize", lambda *a, **kw: 0.0)

    for k in range(4):
        lc.add_keyframe(k, np.eye(4), float(k), feat)  # type: ignore[arg-type]
    # k=4 命中 2 条即早停（不验证 2, 3）
    f4 = lc.add_keyframe(4, np.eye(4), 4.0, feat)  # type: ignore[arg-type]
    assert len(f4) == 2 and ver_calls == [(0, 4), (1, 4)]
    # k=5 仅前进了 0.4 m < 0.8 m -> 冷却跳过验证
    ver_calls.clear()
    f5 = lc.add_keyframe(5, np.eye(4), 4.4, feat)  # type: ignore[arg-type]
    assert f5 == [] and ver_calls == []
    # break_segment 后新段不受旧段冷却限制
    lc.break_segment()
    f6 = lc.add_keyframe(6, np.eye(4), 4.5, feat)  # type: ignore[arg-type]
    assert len(f6) == 2 and len(ver_calls) == 2

    # 语义重投影忙碌时跳过 try_reserve_keyframe（不抢 sm._lock），空闲后恢复
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None,
        send_turn=lambda _r: None, stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False),
    )
    reserved: list[int] = []
    nav._semantic = SimpleNamespace(  # type: ignore[assignment]
        cfg=SimpleNamespace(min_luma=0.0, enable_carve=False, auto_save=False),
        try_reserve_keyframe=lambda k, *a, **kw: (reserved.append(k), None)[1],
        update_poses=lambda *a, **kw: {"rebuilt": False},
    )
    nav._semantic_reproj_busy = True
    nav._mem_flushed_at = nav._clock()
    rgb = np.full((8, 8, 3), 120, np.uint8)
    pts = np.zeros((2, 3), np.float32)
    nav._pending.append(("kf", (0, pts, np.eye(4), 0.0, None, 1.0, False, None, None, (rgb, (100.0, 4.0, 4.0, 8, 8), 0.0))))
    class _StopRec:
        images = False; img_max_w = 0
        def keyframe(self, *a, **kw): pass
        def line(self, *a, **kw): pass
        def flush(self): nav._stop.set()
    nav.recorder = _StopRec()  # type: ignore[assignment]
    nav._mapping_loop()
    assert reserved == []


def test_explore_frontier_blacklist_lock_and_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    """explore 前沿黑名单（到达/贴近消失/超时无进展/全拉黑）、逼近锁目标（不被 PREF_EXPLORE_DIST_M 踢掉）、UNK 打分与节奏停顿。"""
    import neko_anyadance_body.backend.nav_mapping as nm
    from neko_anyadance_body.backend.nav_grid import FREE, UNK, GridMeta, NavGrid
    from neko_anyadance_body.backend.nav_mapping import Frontier, KeyframeGridMapper, MapperConfig, NavSession

    g = np.full((200, 200), FREE, dtype=np.uint8)
    meta = GridMeta(resolution_m=0.1, origin_xy_m=(-10.0, -10.0), world_scale=1.0)
    mapper = KeyframeGridMapper(MapperConfig(world_scale=1.0))
    mapper.add_keyframe(0, np.zeros((1, 3), np.float32), np.eye(4, dtype=float))
    mapper.rasterize = lambda extra=None: NavGrid(g.copy(), meta)  # type: ignore[method-assign]

    now = [100.0]
    sess = NavSession(
        mapper, radius_m=0.25, clock=lambda: now[0],
        explore_speed_scale=0.6, explore_pause_s=1.0,
    )
    est0 = {"state": "localized", "xy": (0.0, 0.0), "theta": 0.0, "sigma_m": 0.1}

    # 1) 逼近原目标至 1.0 m（< PREF_EXPLORE_DIST_M=1.4 m）时，仍应锁定原目标而非切去对面新前沿
    monkeypatch.setattr(nm, "frontiers", lambda *_a, **_kw: [Frontier((2.0, 0.0), 2.0, 1.0)])
    sess.explore()
    sess.on_map_update(est0)
    assert sess.goal_xy() == pytest.approx((2.0, 0.0), abs=1e-3)
    out_walk = sess.step(est0)
    assert out_walk["state"] == "following" and out_walk["forward"] <= 0.61

    est_near = {"state": "localized", "xy": (1.0, 0.0), "theta": 0.0, "sigma_m": 0.1}
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [
            Frontier((2.0, 0.0), 1.0, 1.0),
            Frontier((-2.0, 0.0), 3.0, 1.2),
        ],
    )
    sess.on_map_update(est_near)
    assert sess.goal_xy() == pytest.approx((2.0, 0.0), abs=1e-3)

    # 2) 到达 (2.0, 0.0) 后拉黑该前沿并进入 1.0 s frontier_pause（即使后台已算好下一个目标）
    out_arr = sess.step({"state": "localized", "xy": (1.95, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert out_arr["state"] == "frontier_reached"
    info2 = sess.on_map_update({"state": "localized", "xy": (1.95, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert info2["frontiers_blacklisted"] == 1
    assert sess.goal_xy() == pytest.approx((-2.0, 0.0), abs=1e-3)
    out_pause = sess.step({"state": "localized", "xy": (1.95, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert out_pause["state"] == "wait_map" and out_pause["reason"] == "frontier_pause"
    now[0] += 1.05
    out_go = sess.step({"state": "localized", "xy": (1.95, 0.0), "theta": math.pi, "sigma_m": 0.1})
    assert out_go["state"] == "following" and out_go["forward"] > 0.0

    # 3) 超时无进展（>= FRONTIER_STALE_S 且既未逼近也未增图）-> 拉黑 (-2.0, 0.0)；全部拉黑 -> done/no_frontier
    #    注意：先从 (1.95, 0) 朝 (-2.0, 0) 走近 1.0 m 刷新计时器，再停滞 12.5 s 触发拉黑
    now[0] += 8.0
    sess.on_map_update({"state": "localized", "xy": (0.95, 0.0), "theta": math.pi, "sigma_m": 0.1})
    assert sess.goal_xy() == pytest.approx((-2.0, 0.0), abs=1e-3)
    now[0] += sess.FRONTIER_STALE_S + 0.5
    info_done = sess.on_map_update({"state": "localized", "xy": (0.95, 0.0), "theta": math.pi, "sigma_m": 0.1})
    assert info_done.get("frontier_stale_blacklisted") is True
    assert info_done.get("all_frontiers_blacklisted") is True
    assert sess.mode == "done" and info_done["reason"] == "no_frontier"

    # 4) TTL 到期后恢复可选；goto 模式下速度不受 explore_speed_scale 缩放
    now[0] += sess.FRONTIER_BLACKLIST_TTL_S + 1.0
    sess.explore()
    info_exp = sess.on_map_update(est0)
    assert info_exp["frontiers_blacklisted"] == 0 and sess.goal_xy() is not None
    sess.goto((5.0, 0.0))
    sess.on_map_update(est0)
    assert sess.step(est0)["forward"] > 0.95

    # 4b) 接近当前目标 <= FRONTIER_NEAR_VISITED_M 且目标消失/缩至贴脸 -> 拉黑原目标，防止 2 s 后折返
    sess.clear_frontier_blacklist()
    monkeypatch.setattr(nm, "frontiers", lambda *_a, **_kw: [Frontier((2.0, 0.0), 2.0, 1.0)])
    sess.explore()
    sess.on_map_update(est0)
    assert sess.goal_xy() == pytest.approx((2.0, 0.0), abs=1e-3)
    monkeypatch.setattr(nm, "frontiers", lambda *_a, **_kw: [Frontier((-4.0, 0.0), 5.2, 1.2)])
    sess.on_map_update({"state": "localized", "xy": (1.2, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert sess.goal_xy() == pytest.approx((-4.0, 0.0), abs=1e-3)
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [Frontier((2.0, 0.0), 2.0, 1.0), Frontier((-4.0, 0.0), 4.0, 1.2)],
    )
    info_nv = sess.on_map_update(est0)
    assert info_nv["frontiers_blacklisted"] == 1
    assert sess.goal_xy() == pytest.approx((-4.0, 0.0), abs=1e-3)

    # 5) 实图 UNK 面积打分：远处大块未探门口（高 clearance + 大 local_unk）压过近处小缝
    g2 = np.full((200, 200), FREE, dtype=np.uint8)
    g2[99:102, 118:120] = UNK          # 近处 (1.8, 0.0) 极小 UNK 缝（0.06 m²）
    g2[60:140, 0:40] = UNK             # 远处 (-6.0, 0.0) 大片 UNK 房间
    mapper.rasterize = lambda extra=None: NavGrid(g2.copy(), meta)  # type: ignore[method-assign]
    monkeypatch.setattr(
        nm, "frontiers",
        lambda *_a, **_kw: [
            Frontier((1.5, 0.0), 1.5, 0.7),
            Frontier((-5.5, 0.0), 5.5, 2.0),
        ],
    )
    sess.clear_frontier_blacklist()
    sess.explore()
    sess.on_map_update(est0)
    assert sess.goal_xy() == pytest.approx((-5.5, 0.0), abs=1e-3)


def test_path_follower_query_progress_and_speed_scale() -> None:
    """新 PathFollower 在 step() 前查询 local_goal/path_ahead 应前向投影且只读，避免换路首拍回跳；speed_scale 生效。"""
    from backend.nav_follow import FollowConfig, PathFollower

    pts = [[i * 0.5, 0.0] for i in range(21)]  # 0..10 m，每段 0.5 m
    fol = PathFollower(pts, FollowConfig(speed_scale=0.5))
    assert fol._progress == 0.0

    # 角色已沿路径冲到 x=4.0 m（尚未调用 step），local_goal 与 path_ahead[0] 仍应前指且逐位一致
    lg = fol.local_goal((4.0, 0.0), 0.0, 0.8)
    pa = fol.path_ahead((4.0, 0.0), 0.0, steps=3, step_m=0.8)
    assert lg == pytest.approx(pa[0], abs=1e-9)
    assert lg[1] == pytest.approx(0.8, abs=1e-6)
    assert [p[1] for p in pa] == pytest.approx([0.8, 1.6, 2.4], abs=1e-6)
    assert fol._progress == 0.0  # 只读投影不修改 _progress

    # 明显偏离路径（lateral=5.0 m）时回退使用 self._progress=0.0
    pa_off = fol.path_ahead((2.0, 5.0), 0.0, steps=1, step_m=0.8)
    assert pa_off[0][1] == pytest.approx(0.8 - 2.0, abs=1e-6)

    # speed_scale=0.5 且首拍前向投影窗 6.0 m（不误报 off_path）
    out = fol.step({"state": "localized", "xy": (4.0, 0.0), "theta": 0.0, "sigma_m": 0.1})
    assert out["state"] == "following"
    assert out["forward"] == pytest.approx(0.5, abs=1e-3)


def test_multimodal_frontiers_annotated_grid_and_goto_frontier(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """major_frontiers 去重/避黑名单、list_frontiers/goto_frontier（含回环锚点平移）、annotate=True 俯视图与 dsh_nav_ctl overview。"""
    import base64, importlib.util, json
    from types import SimpleNamespace
    import cv2
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_mapping import major_frontiers
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    g = np.full((240, 300), UNK, dtype=np.uint8)
    g[70:170, 80:220] = FREE
    g[110:130, 175:185] = OCC
    meta = GridMeta(resolution_m=0.1, origin_xy_m=(-15.0, -12.0), world_scale=1.0)
    ng = NavGrid(g, meta)
    ng.build(radius_m=0.25)

    # 1) major_frontiers 空间 NMS 去重（min_sep_m=2.8）且避开黑名单
    picked, total_raw, bl_cnt = major_frontiers(ng, (0.0, 0.0), theta=0.0, limit=6, min_sep_m=2.8)
    assert total_raw >= len(picked) >= 3 and bl_cnt == 0
    for i in range(len(picked)):
        for j in range(i + 1, len(picked)):
            assert math.hypot(
                picked[i][0].goal_xy_m[0] - picked[j][0].goal_xy_m[0],
                picked[i][0].goal_xy_m[1] - picked[j][0].goal_xy_m[1],
            ) >= 2.8 - 1e-6
    first_xy = picked[0][0].goal_xy_m
    picked2, _, bl_cnt2 = major_frontiers(ng, (0.0, 0.0), theta=0.0, blacklist=[first_xy], limit=6, min_sep_m=2.8)
    assert bl_cnt2 >= 1
    assert all(math.hypot(x[0].goal_xy_m[0] - first_xy[0], x[0].goal_xy_m[1] - first_xy[1]) > 1.6 for x in picked2)

    # 2) OnlineNavigator list_frontiers / grid_view(annotate=True) / goto_frontier（含回环后关键帧位移跟随）
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None,
        send_turn=lambda _r: None, stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False),
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))
    nav.session.ng = ng
    nav._est = lambda *a, **kw: {"state": "localized", "xy": (0.0, 0.0), "theta": math.pi / 4, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._walked_snap = (np.array([[-3.0, 0.0], [0.0, 0.0]], dtype=float),)
    nav._kf_poses_snap = {10: (0.0, 0.0, 0.0), 11: (4.0, 0.0, 0.0), 12: (-4.0, 0.0, math.pi)}
    nav._thumb_kfs_snap = frozenset({10, 11})
    nav._semantic = SimpleNamespace(  # type: ignore[assignment]
        list_landmarks=lambda **kw: [
            {"entity_id": "e1", "label": "snowman", "kf_ids": [10, 11],
             "center_map_world": [2.0, 1.0, 0.5],
             "footprint_map_world": [[1.5, 0.5], [2.5, 0.5], [2.5, 1.5], [1.5, 1.5]]},
        ],
    )
    lf = nav.list_frontiers(limit=6)
    assert lf["available"] is True and len(lf["frontiers"]) >= 3 and lf["frontiers"][0]["id"] == "F1"
    base_v = nav.grid_view("tristate")
    ann_v = nav.grid_view("tristate", annotate=True)
    assert base_v is not None and ann_v is not None
    assert "annotated" not in base_v
    assert ann_v["annotated"] is True and ann_v["scale"] >= 2
    assert len(ann_v["frontiers"]) >= 3 and ann_v["frontiers"][0]["id"] == "F1"
    dec = cv2.imdecode(np.frombuffer(base64.b64decode(ann_v["png_base64"]), np.uint8), cv2.IMREAD_COLOR)
    assert dec is not None and dec.shape[1] == ann_v["image_size"][0] and dec.shape[0] == ann_v["image_size"][1]
    assert dec.shape[1] >= 720 or dec.shape[0] >= 720

    # 回环平移所有关键帧 +1.5 m -> goto_frontier("1") 应跟随锚点到新坐标
    f1_orig = ann_v["frontiers"][0]["goal_xy_m"]
    nav._kf_poses_snap = {k: (x + 1.5, y - 0.5, yaw) for k, (x, y, yaw) in nav._kf_poses_snap.items()}
    got_calls: list[tuple[float, float]] = []

    def record_frontier_goal(gx: float, gy: float, *, _goal_kind: str):
        # 前沿导航必须保留来源，不能被普通定点移动的控制器接管。
        assert _goal_kind == "frontier"
        got_calls.append((gx, gy))
        return {"ok": True, "goal_xy_m": [gx, gy]}

    monkeypatch.setattr(nav, "goto", record_frontier_goal)
    r_bad = nav.goto_frontier("F99")
    assert r_bad["ok"] is False and r_bad["reason"] == "frontier_not_found"
    r_ok = nav.goto_frontier("1")
    assert r_ok["ok"] is True and r_ok["mode"] == "goto_frontier" and len(got_calls) == 1
    assert got_calls[0][0] == pytest.approx(f1_orig[0] + 1.5, abs=0.02)
    assert got_calls[0][1] == pytest.approx(f1_orig[1] - 0.5, abs=0.02)

    # 3) SessionWriter.status() 暴露 world_id（<world_id>/sessions/<sid>），dsh_nav_ctl overview 优先用 world_id 并支持回退查 memory
    from backend.nav_memory import NavMemoryStore, world_dir_name
    store = NavMemoryStore(tmp_path / "mem")
    w_sess, why = store.begin({"world_key": "wrld_t", "world_name": "T", "world_source": "manual_id"}, {})
    assert w_sess is not None and why is None
    try:
        want_wid = world_dir_name("wrld_t")
        assert w_sess.status()["world_id"] == want_wid
        nav._mem = w_sess  # type: ignore[assignment]
        lf_mem = nav.list_frontiers(limit=4)
        assert lf_mem["world"] == want_wid and lf_mem["world_key"] == "wrld_t"
    finally:
        store.end(None)

    spec = importlib.util.spec_from_file_location("dsh_ctl_mm", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    png_b64 = ann_v.pop("png_base64")
    thumb_worlds: list[str] = []
    def _fake_get(self, path, params=None, **kw):
        if path == "/worldmodel/navmesh/memory":
            return {"world_list": [{"world_key": "wrld_t", "world_id": want_wid}]}
        return {
            "running": True, "pose": {"xy_m": [0.0, 0.0], "theta_rad": 0.0},
            "last_plan": {"grid": {"observed_free_m2": 100.0}},
            "memory": {"world_key": "wrld_t", "session_id": "s1"},  # 模拟旧后端缺 world_id 触发回退
            "grid_png_base64": png_b64, "grid_meta": ann_v,
        }
    monkeypatch.setattr(ctl.NavClient, "get", _fake_get)
    monkeypatch.setattr(
        ctl.NavClient, "get_bytes",
        lambda self, path, params=None, **kw: (thumb_worlds.append(str((params or {}).get("world"))), b"\xff\xd8\xfffake")[1],
    )
    out_png = tmp_path / "ov.png"
    tdir = tmp_path / "thumbs"
    rc = ctl.main(["overview", "--out", str(out_png), "--thumbs-dir", str(tdir)])
    assert rc == 0 and out_png.exists() and out_png.stat().st_size > 1000
    assert thumb_worlds and all(w == want_wid for w in thumb_worlds)
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and len(payload["frontiers"]) == len(ann_v["frontiers"])
    assert any(Path(p).exists() for p in payload["thumbs"].values())
    monkeypatch.setattr(ctl.NavClient, "post", lambda self, path, body=None, **kw: {
        "ok": True, "mode": "goto_frontier", "frontier": {"id": body["id"]}, "goal_xy_m": [1.0, 2.0],
    })
    assert ctl.main(["goto-frontier", "F2"]) == 0
    assert json.loads(capsys.readouterr().out)["frontier"]["id"] == "F2"


def test_recall_keyframes_landmark_frontier_xy_and_history(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """recall_keyframes 支持地标/查询/前沿（含回环锚点）/坐标（朝向优先+视角去重）/帧号、历史场次 semantic_obbs.json 与 CLI 下载。"""
    import importlib.util, json, time
    from types import SimpleNamespace
    from backend.nav_memory import NavMemoryStore, world_dir_name
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from neko_anyadance_body.backend.service import BackendService

    store = NavMemoryStore(tmp_path / "mem")
    w_hist, why = store.begin({"world_key": "wrld_r", "world_name": "R", "world_source": "manual_id"}, {})
    assert w_hist is not None and why is None
    wid = world_dir_name("wrld_r")
    h_dir = w_hist.dir
    h_sid = w_hist.session_id
    store.end(None)
    (h_dir / "thumb").mkdir(parents=True, exist_ok=True)
    (h_dir / "thumb" / "000012.jpg").write_bytes(b"\xff\xd8\xffhist12")
    (h_dir / "semantic_obbs.json").write_text(json.dumps({
        "version": 1, "session_id": h_sid, "world_scale": 1.0,
        "entities": [
            {"entity_id": "ent_9", "label": "christmas tree", "canonical_family": "plant",
             "category": "prop", "best_kf_id": 12, "kf_ids": [12, 13], "confidence": 0.9},
        ],
        "poses": {"12": [[1, 0, 0, 3.0], [0, 1, 0, -2.0], [0, 0, 1, 0.0], [0, 0, 0, 1]]},
    }), encoding="utf-8")

    # 1) NavMemoryStore 历史场次召回（仅返回有 thumb 文件的帧）+ SessionWriter.thumb_ids() 反映 refresh 替换
    w_ref, why_r = store.begin({"world_key": "wrld_ref", "world_name": "Ref", "world_source": "manual_id"}, {})
    assert w_ref is not None and why_r is None
    try:
        from backend.nav_loop import KeyframeFeatures
        _des = np.ones((20, 32), dtype=np.uint8)
        _f0 = KeyframeFeatures(uv=np.zeros((20, 2), np.float32), des=_des, xyz=np.ones((20, 3), np.float32),
                               des3d=_des.copy(), K=np.eye(3, dtype=np.float32), size=(32, 24), eye_y=0.0)
        _img = np.zeros((24, 32, 3), np.uint8)
        w_ref.keyframe(0, _f0, _img, False)
        w_ref.keyframe(1, _f0, _img, True)   # refresh 且 k=0 在 _feat_ids：替换 k=0 的缩略图
        w_ref.keyframe(2, None, _img, True)  # feat=None 不删除 k=1
        w_ref.keyframe(3, _f0, _img, True)   # k=2 不在 _feat_ids：保留 k=2 并写入 k=3
        deadline = time.monotonic() + 3.0
        while 3 not in w_ref.thumb_ids() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert w_ref.thumb_ids() == frozenset({1, 2, 3})
        assert {p.name for p in (w_ref.dir / "thumb").glob("*.jpg")} == {"000001.jpg", "000002.jpg", "000003.jpg"}
    finally:
        store.end(None)

    hist_hits = store.recall_semantic_keyframes(wid, query="tree", limit=3)
    assert len(hist_hits) == 1 and hist_hits[0]["k"] == 12 and hist_hits[0]["session_id"] == h_sid
    assert hist_hits[0]["xy_m"] == [3.0, -2.0] and hist_hits[0]["source"] == "history"
    assert store.recall_semantic_keyframes(wid, query="tree", exclude_session=h_sid) == []

    # 2) OnlineNavigator 本场召回：xy 朝向优先 + 视角去重、地标、前沿（回环锚点）、帧号
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda *a: None, send_turn=lambda *a: None,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(loop_closure=False),
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))
    nav._mem = SimpleNamespace(status=lambda: {"world_id": wid, "world_key": "wrld_r", "session_id": "s_cur"})  # type: ignore[assignment]
    nav._kf_poses_snap = {
        1: (0.0, 0.0, 0.0),          # 朝向 (3, 0)
        2: (0.1, 0.0, 0.05),         # 与 k=1 几乎同位同朝向（应被去重）
        3: (3.0, -2.5, math.pi / 2), # 朝向 (3, 0) 的另一侧视角
        4: (0.0, 0.0, math.pi),      # 背向 (3, 0)
        5: (2.0, 0.0, 0.0),          # 无缩略图
    }
    nav._thumb_kfs_snap = frozenset({1, 2, 3, 4})
    nav._semantic = SimpleNamespace(  # type: ignore[assignment]
        list_landmarks=lambda **kw: [
            {"entity_id": "e1", "label": "snowman", "category": "prop",
             "best_kf_id": 3, "kf_ids": [1, 3, 5], "center_map_world": [3.0, 0.0, 0.5]},
        ],
        query_landmark=lambda q, **kw: [
            {"entity_id": "e1", "label": "snowman", "category": "prop",
             "best_kf_id": 3, "kf_ids": [1, 3, 5], "center_map_world": [3.0, 0.0, 0.5]},
        ] if "snow" in q.lower() else [],
    )
    nav._frontier_choices = {
        "F1": {"id": "F1", "goal_xy_m": [3.0, 0.0], "thumb_kf": 1, "anchor_kf": 1, "anchor_local": (3.0, 0.0)},
    }

    r_xy = nav.recall_keyframes(x=3.0, y=0.0, limit=2)
    xy_ks = {x["k"] for x in r_xy["keyframes"]}
    assert r_xy["ok"] is True and len(xy_ks) == 2 and 3 in xy_ks and len(xy_ks & {1, 2}) == 1
    assert all(x["k"] != 5 and x["thumb_url"] for x in r_xy["keyframes"])

    r_lm = nav.recall_keyframes(entity_id="e1", limit=3)
    assert r_lm["ok"] is True and r_lm["keyframes"][0]["k"] == 3 and all(x["k"] != 5 for x in r_lm["keyframes"])

    r_fr = nav.recall_keyframes(frontier_id="1", limit=2)
    assert r_fr["ok"] is True and r_fr["keyframes"][0]["k"] == 1

    # 3) BackendService 合并本场 + 历史；xy + history 标明 different_session_frames
    svc = object.__new__(BackendService)
    svc.navmesh = nav
    svc.navmesh_memory = store
    svc.world_model = SimpleNamespace(identity=lambda: {"world_key": "wrld_r"})
    r_hist = svc.navmesh_recall_keyframes(query="christmas tree", limit=3, include_history=True)
    assert r_hist["ok"] is True and r_hist["history_count"] == 1 and r_hist["keyframes"][0]["k"] == 12
    assert "world=" + wid in r_hist["keyframes"][0]["thumb_url"]
    r_xy_h = svc.navmesh_recall_keyframes(x=3.0, y=0.0, include_history=True)
    assert r_xy_h.get("history_skipped_reason") == "different_session_frames"

    # 4) dsh_nav_ctl recall-kf --out-dir 下载 JPEG，landmarks 精简输出含 best_kf
    spec = importlib.util.spec_from_file_location("dsh_ctl_rc", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    comp = ctl._compact_landmarks({"available": True, "entities": [
        {"entity_id": "e1", "label": "snowman", "kf_ids": [1, 3], "best_kf_id": 3, "center_map_world": [1, 2, 0]},
    ]}, 10)
    assert comp["entities"][0]["best_kf"] == 3
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, path, params=None, **kw: r_hist)
    monkeypatch.setattr(ctl.NavClient, "get_bytes", lambda self, path, params=None, **kw: b"\xff\xd8\xffok")
    odir = tmp_path / "rec"
    assert ctl.main(["recall-kf", "-q", "christmas tree", "--history", "--out-dir", str(odir)]) == 0
    out_j = json.loads(capsys.readouterr().out)
    assert out_j["ok"] is True and Path(out_j["keyframes"][0]["path"]).exists()


def test_perf_batch_a_b_parity_and_throttles(monkeypatch: pytest.MonkeyPatch) -> None:
    """批次 A+B1/B2 零损性能回归：walked 向量化、erode 前沿、CSR 拓扑复用、trail 静置去重与旁路快照节流。"""
    import cv2
    from unittest import mock
    import neko_anyadance_body.backend.nav_grid as ng_mod
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from neko_anyadance_body.backend.nav_mapping import MapperConfig, frontiers
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator

    # 1) NavGrid.walked_mask 向量化与逐点 to_cell 逐位一致（含负坐标、空/单点段与非有限值跳过）
    g = np.full((60, 70), UNK, np.uint8)
    g[10:50, 10:60] = FREE
    g[25:30, 32:37] = OCC
    meta = GridMeta(0.1, (-3.0, -2.5), 0.6474)
    ng = NavGrid(g, meta)
    valid_walked = [
        np.array([[-1.2, -1.0], [-0.4, -0.3], [0.8, 0.5], [1.9, 1.1]]),
        np.array([[1.5, -1.2], [0.0, 0.9]]),
    ]
    ref_m = np.zeros(g.shape, np.uint8)
    thick = max(1, int(round(0.40 / meta.cell_world_m)))
    for poly in valid_walked:
        pts = np.array([ng.to_cell(p)[::-1] for p in poly], np.int32)
        cv2.polylines(ref_m, [pts.reshape(-1, 1, 2)], False, 1, thick)
    got_m = ng.walked_mask(valid_walked + [np.zeros((0, 2)), np.array([[0.1, 0.2]]), np.array([[0.0, np.nan], [0.5, 0.5]])], 0.20)
    assert np.array_equal(got_m, ref_m > 0)

    # 2) frontiers() B1 erode 与原始 dilate 逐位一致（含 k > min(H, W) 极小图与共享 CSR 拓扑复用）
    ng_tiny = NavGrid(np.array([[FREE, FREE, UNK], [FREE, FREE, UNK]], np.uint8), GridMeta(0.1, (0.0, 0.0), 1.0))
    ng_tiny.build(0.05)
    assert isinstance(frontiers(ng_tiny, ng_tiny.to_world((0, 0)), reach_m=2.0, min_size_m=0.1, limit=8), list)

    g2 = np.full((90, 100), UNK, np.uint8)
    rng = np.random.default_rng(123)
    g2[15:75, 15:85] = FREE
    for _ in range(12):
        cy, cx = int(rng.integers(22, 68)), int(rng.integers(22, 78))
        g2[cy - 3:cy + 3, cx - 3:cx + 3] = UNK if rng.random() < 0.6 else OCC
    g2[40:50, 25:35] = FREE
    ng2 = NavGrid(g2, GridMeta(0.1, (0.0, 0.0), 0.7))
    ng2.build(0.20)
    s_rc = (45, 30)
    s_xy = ng2.to_world(s_rc)
    with mock.patch.object(ng_mod, "build_grid_csr_topology", wraps=ng_mod.build_grid_csr_topology) as spy_topo:
        fs = frontiers(ng2, s_xy, limit=100)
        assert spy_topo.call_count == 1
        assert ng2._topo_cache is not None
        assert len(fs) > 0
        c_plan = ng2.plan(s_xy, fs[-1].goal_xy_m)
        assert c_plan.accepted
        # plan() 复用 frontiers() 已缓存的同连通分量 CSR 拓扑，不重复构建
        assert spy_topo.call_count == 1
        # 与全图 _astar_scipy(_center_cost=False) 代价逐位一致
        t_rc = ng2.to_cell(fs[-1].goal_xy_m)
        cost_2d = ng2._cost()
        p_comp = ng2._astar_scipy(s_rc, t_rc, cost_2d, _center_cost=True)
        p_full = ng2._astar_scipy(s_rc, t_rc, cost_2d, _center_cost=False)
        assert p_comp is not None and p_full is not None
        def _pcost(path: list[tuple[int, int]]) -> float:
            return sum(math.hypot(b[0] - a[0], b[1] - a[1]) * float(cost_2d[b]) for a, b in zip(path, path[1:]))
        assert math.isclose(_pcost(p_comp), _pcost(p_full), rel_tol=0.0, abs_tol=1e-9)
    ng2._invalidate_cache()
    assert ng2._topo_cache is None and ng2._comp_graph_cache is None

    # 3) OnlineNavigator A2 静置 trail 去重（录制仍保留，mapper.add_trail 跳过 < 2 cm）+ A3/A4 节流与免 sd_h
    import threading, time
    now = [10.0]
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(map_min_interval_s=0.0, loop_closure=False, stereo_prewarm=False,
                            stereo_backend="sgbm", mapper=MapperConfig(hi_bands=True, world_scale=1.0)),
        clock=lambda: now[0],
    )
    nav._reset()
    nav._started_at = 10.0
    rec_trails: list[dict[str, object]] = []
    class _Rec:
        images = False
        img_max_w = 0
        def keyframe(self, *a, **kw): pass
        def line(self, name, payload):
            if name == "events" and payload.get("kind") == "trail":
                rec_trails.append(payload)
        def flush(self): pass
    nav.recorder = _Rec()  # type: ignore[assignment]
    def _tp(x: float, y: float) -> np.ndarray:
        T = np.eye(4); T[0, 3] = x; T[1, 3] = y; return T
    pts = np.array([[2.0, 0.0, -1.6], [2.1, 0.1, -1.6], [2.2, -0.1, -1.6], [2.0, 0.0, 0.8]], np.float32)
    nav._commit_keyframe(0, pts, _tp(0.0, 0.0), None, 0.0, "new", None, None, None, None)
    # 同帧 0：0.00 -> 0.005（跳过）-> 0.015（仍 < 0.02 跳过）-> 0.05（入图）
    for dx, d in ((0.0, 0.0), (0.005, 0.0), (0.015, 0.0), (0.05, 0.05)):
        nav._pending.append(("trail", (0, _tp(dx, 0.0), d, 10.1)))
    orig_cov = nav._update_coverage
    cov_calls = [0]
    def _spy_cov(res):
        cov_calls[0] += 1
        return orig_cov(res)
    monkeypatch.setattr(nav, "_update_coverage", _spy_cov)
    # 在线快照允许走建图器的轻量路径，不能为显示额外计算标准差。
    surface = mock.Mock(wraps=nav.mapper.surface_grid)
    monkeypatch.setattr(nav.mapper, "surface_grid", surface)
    def _wait_until(pred, timeout_s: float = 3.0) -> None:
        dl = time.monotonic() + timeout_s
        while not pred() and time.monotonic() < dl:
            time.sleep(0.005)
        assert pred()
    with mock.patch.object(nav.mapper, "add_trail", wraps=nav.mapper.add_trail) as spy_at, \
         mock.patch.object(nav, "_snapshot_height_layers", wraps=nav._snapshot_height_layers) as spy_hl:
        th = threading.Thread(target=nav._mapping_loop, daemon=True)
        th.start()
        try:
            _wait_until(lambda: nav._map_updates >= 1 and cov_calls[0] >= 1)
            # 第 2 轮在 1.5s / 2.0s 节流窗内 -> 复用分带与覆盖率快照
            now[0] = 10.5
            nav._pending.append(("kick", None))
            nav._map_event.set()
            _wait_until(lambda: nav._map_updates >= 2)
            time.sleep(0.02)
            assert spy_hl.call_count == 1
            assert cov_calls[0] == 1
            # 第 3 轮跨过 2.0s 节流窗 -> 两者均刷新
            now[0] = 13.0
            nav._pending.append(("kick", None))
            nav._map_event.set()
            _wait_until(lambda: nav._map_updates >= 3 and cov_calls[0] >= 2)
            assert spy_hl.call_count == 2
        finally:
            nav._stop.set()
            nav._map_event.set()
            th.join(timeout=3.0)
        assert len(rec_trails) == 4
        assert spy_at.call_count == 2  # 0.00 与 0.05，中间 2 条 <2cm 被跳过
        assert surface.call_args_list == [mock.call(mean_only=True)] * 2
        assert nav._layer_snap is not None
        assert nav._layer_snap["surface"]["mean_h"].flags.writeable is False
        assert nav._layer_snap["bands"].flags.writeable is False


def test_no_landmark_zones_goto_relative_and_clamp(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """无地标导航：open_zones(origin+Z#)、clamp_ray_to_center、goto_relative、goto --clamp、权威空 thumb_ids 与 CLI。"""
    import importlib.util, json
    from types import SimpleNamespace
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_mapping import clamp_ray_to_center, open_zones
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from neko_anyadance_body.backend.service import BackendService

    # 两间由走廊连通的宽房间（左 x∈[1,6], y∈[1,6]；右 x∈[10,16], y∈[1,6]；中间 y=3..4.5 走廊，y=2.5 有隔墙）
    g = np.full((100, 200), UNK, np.uint8)
    g[10:90, 10:70] = FREE
    g[10:90, 110:180] = FREE
    g[20:40, 70:110] = FREE   # 北侧走廊连通（row 小 = y 大）
    g[50:80, 85:90] = OCC     # 南侧中间隔墙
    # 独立不连通岛（不应出现在 open_zones 中）
    g[10:35, 188:198] = FREE
    ng = NavGrid(g, GridMeta(0.1, (0.0, 0.0), 1.0))
    ng.build(0.25)

    start_xy = (3.5, 3.5)  # row=65, col=35（左房南半）
    zs = open_zones(ng, start_xy, limit=6, min_sep_m=4.0, min_clearance_m=0.85)
    assert len(zs) >= 2
    assert all(xy[0] < 18.2 for xy, _ in zs)  # 排除右侧孤岛
    for i in range(len(zs)):
        for j in range(i + 1, len(zs)):
            assert math.hypot(zs[i][0][0] - zs[j][0][0], zs[i][0][1] - zs[j][0][1]) >= 4.0 - 1e-6

    # clamp_ray_to_center: stop_on_gap=True 即使终点在隔墙后的 FREE，也必须停在隔墙前
    h_wall = clamp_ray_to_center(ng, (3.5, 3.5), (14.5, 3.5), stop_on_gap=True)
    assert h_wall is not None and h_wall[2] is True and h_wall[0][0] < 7.0
    # stop_on_gap=False（goto --clamp）从 UNK 回退到连通 FREE 边界
    h_unk = clamp_ray_to_center(ng, (3.5, 7.0), (19.5, 7.0), stop_on_gap=False)
    assert h_unk is not None and h_unk[2] is True and h_unk[3] == "clamped_to_known"
    # 直线畅通返回 exact
    h_ok = clamp_ray_to_center(ng, (3.5, 3.5), (3.5, 5.5), stop_on_gap=True)
    assert h_ok is not None and h_ok[2] is False and h_ok[3] == "exact"
    # 紧贴障碍/未知方向返回 None
    assert clamp_ray_to_center(ng, (1.3, 3.5), (0.0, 3.5), stop_on_gap=True) is None

    # OnlineNavigator 集成 + 权威空 thumb_ids() 不回退到无文件帧 + 回环锚点平移
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0),
    )
    nav._reset()
    nav.session.ng = ng
    nav._est = lambda offset=None: {"state": "localized", "xy": [3.5, 3.5], "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._kf_poses_snap = {5: (2.0, 3.5, 0.0), 10: (14.0, 5.0, math.pi)}
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))
    monkeypatch.setattr(type(nav.mapper), "__len__", lambda self: 2)
    nav._mem = SimpleNamespace(
        thumb_ids=lambda: frozenset(),
        status=lambda: {"world_id": "wrld_z-1", "world_key": "wrld_z", "session_id": "s1"},
    )
    lz = nav.list_zones(limit=6)
    assert lz["available"] is True and lz["zones"][0]["id"] == "origin"
    assert nav._zone_choices["origin"]["anchor_kf"] == 5
    assert any(z["anchor_kf"] == 10 for z in nav._zone_choices.values())
    assert all("anchor_kf" not in z and "anchor_local" not in z for z in lz["zones"])
    assert all(z["thumb_kf"] is None for z in lz["zones"])  # 权威空集不回退伪造 thumb_kf
    # 切到有缩略图的 mem，再验证 grid_view(annotate=True) 带 zones
    nav._mem = SimpleNamespace(
        thumb_ids=lambda: frozenset({5, 10}),
        status=lambda: {"world_id": "wrld_z-1", "world_key": "wrld_z", "session_id": "s1"},
    )
    gv = nav.grid_view("tristate", annotate=True)
    assert gv is not None and gv["annotated"] is True and len(gv["zones"]) >= 2 and gv["zone_revision"] >= 2

    # 回环平移后 goto_zone("spawn") 跟随 origin 锚点
    nav._kf_poses_snap = {5: (3.5, 4.5, 0.0), 10: (15.5, 6.0, math.pi)}
    rz_ok = nav.goto_zone("spawn")
    assert rz_ok["ok"] is True and rz_ok["mode"] == "goto_zone" and rz_ok["zone"]["id"] == "origin"
    assert abs(rz_ok["goal_xy_m"][0] - 3.5) < 0.25 and abs(rz_ok["goal_xy_m"][1] - 4.5) < 0.25
    assert nav.goto_zone("Z99")["reason"] == "zone_not_found"

    # goto_relative（相对 + 罗盘 + bearing）与 goto --clamp
    rr = nav.goto_relative(direction="front", dist_m=10.0)
    assert rr["ok"] is True and rr["clamped"] is True and rr["goal_xy_m"][0] < 7.0
    rn = nav.goto_relative(direction="N", dist_m=2.0)
    assert rn["ok"] is True and rn["clamped"] is False and abs(rn["goal_xy_m"][1] - 5.5) < 0.1
    assert nav.goto_relative(direction="nowhere", dist_m=2.0)["reason"] == "invalid_direction"
    rg = nav.goto(19.5, 7.0, clamp=True)
    assert rg["ok"] is True and rg["clamped"] is True and rg["goal_xy_m"][0] < 18.0
    rg_raw = nav.goto(1.23456, 2.34567)
    assert rg_raw["goal_xy_m"] == [1.23456, 2.34567]

    # recall_keyframes --zone + BackendService history_skipped_reason
    rc_z = nav.recall_keyframes(zone_id="origin", limit=2)
    assert rc_z["ok"] is True and rc_z["mode"] == "zone" and len(rc_z["keyframes"]) >= 1
    svc = object.__new__(BackendService)
    svc.navmesh = nav
    svc.navmesh_memory = SimpleNamespace()
    svc.world_model = None
    rc_sh = svc.navmesh_recall_keyframes(zone_id="origin", include_history=True)
    assert rc_sh.get("history_skipped_reason") == "different_session_frames"

    # dsh_nav_ctl CLI 接线
    spec = importlib.util.spec_from_file_location("dsh_ctl_zn", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    calls: list[tuple[str, str, object]] = []
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, p, params=None, **kw: (calls.append(("GET", p, params)) or {"ok": True, "zones": []}))
    monkeypatch.setattr(ctl.NavClient, "post", lambda self, p, body=None, **kw: (calls.append(("POST", p, body)) or {"ok": True}))
    assert ctl.main(["zones", "--limit", "4"]) == 0
    assert ctl.main(["goto-zone", "origin"]) == 0
    assert ctl.main(["goto-dir", "--dir", "left", "4.5"]) == 0
    assert ctl.main(["goto", "10", "20", "--clamp"]) == 0
    assert ctl.main(["recall-kf", "--zone", "Z1"]) == 0
    capsys.readouterr()
    assert calls[0][:2] == ("GET", "/worldmodel/navmesh/zones")
    assert calls[1] == ("POST", "/worldmodel/navmesh/goto_zone", {"id": "origin"})
    assert calls[2] == ("POST", "/worldmodel/navmesh/goto_relative", {"dist_m": 4.5, "direction": "left"})
    assert calls[3] == ("POST", "/worldmodel/navmesh/goto", {"x": 10.0, "y": 20.0, "clamp": True})
    assert calls[4][1] == "/worldmodel/navmesh/recall_kf" and calls[4][2]["zone"] == "Z1"


def test_spatial_context_digest_cache_split_and_query_rag(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """通用 L0 空间上下文：static/dynamic 分层保 KV cache、不重复跑前沿、历史标签缓存、query RAG 与 CLI。"""
    import importlib.util, json
    from types import SimpleNamespace
    from unittest import mock
    import backend.nav_memory as nm_mod
    from backend.nav_grid import FREE, UNK, GridMeta, NavGrid
    from backend.nav_memory import NavMemoryStore, world_dir_name
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from neko_anyadance_body.backend.service import BackendService

    store = NavMemoryStore(tmp_path / "mem")
    w_h, why = store.begin({"world_key": "wrld_ctx", "world_name": "Ctx", "world_source": "manual_id"}, {})
    assert w_h is not None and why is None
    wid = world_dir_name("wrld_ctx")
    h_dir, h_sid = w_h.dir, w_h.session_id
    store.end(None)
    (h_dir / "thumb").mkdir(parents=True, exist_ok=True)
    (h_dir / "thumb" / "000007.jpg").write_bytes(b"\xff\xd8\xffsnow")
    (h_dir / "semantic_obbs.json").write_text(json.dumps({
        "version": 1, "session_id": h_sid, "world_scale": 1.0,
        "entities": [
            {"entity_id": "ent_s", "label": "Snowman", "best_kf_id": 7, "kf_ids": [7]},
            {"entity_id": "ent_m", "label": "Mirror", "best_kf_id": 7, "kf_ids": [7]},
        ],
        "poses": {"7": [[1, 0, 0, 1.0], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]]},
    }), encoding="utf-8")
    with mock.patch.object(nm_mod, "_read_json", wraps=nm_mod._read_json) as spy_rj:
        lbls1 = store.world_label_summary(wid, exclude_session="cur_s")
        lbls2 = store.world_label_summary(wid, exclude_session="cur_s")
        assert lbls1 == ["mirror", "snowman"] and lbls2 == lbls1
        assert spy_rj.call_count == 1  # TTL 缓存命中，不重复读盘

    g = np.full((80, 80), UNK, np.uint8)
    g[10:70, 10:70] = FREE
    ng = NavGrid(g, GridMeta(0.1, (0.0, 0.0), 1.0))
    ng.build(0.25)
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0),
    )
    nav._reset()
    nav.session.ng = ng
    nav.session.last = {"grid": {"observed_free_m2": 36.4}}
    pose_xy = [3.0, 3.0]
    nav._est = lambda offset=None: {"state": "localized", "xy": list(pose_xy), "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._kf_poses_snap = {1: (2.0, 3.0, 0.0)}
    nav._mem = SimpleNamespace(
        thumb_ids=lambda: frozenset({1}),
        status=lambda: {"world_id": wid, "world_key": "wrld_ctx", "session_id": "cur_s"},
    )
    ents = [{"entity_id": "ent_1", "label": "sofa", "center_map_world": [5.5, 3.0, 0.4], "best_kf_id": 1, "kf_ids": [1]}]
    nav._semantic = SimpleNamespace(
        list_landmarks=lambda **kw: list(ents),
        query_landmark=lambda q, **kw: [e for e in ents if q.lower() in e["label"].lower()],
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))

    svc = object.__new__(BackendService)
    svc.navmesh = nav
    svc.navmesh_memory = store
    svc.world_model = None
    svc.autonomy = SimpleNamespace(snapshot=lambda: {"armed": True, "armed_left_s": 180.0})

    c1 = svc.navmesh_context()
    assert c1["available"] is True and c1["armed"] is True
    assert "armed=true(180s)" in c1["dynamic_text"]
    assert "PAST: mirror, snowman" in c1["static_text"]
    assert "sofa 2.5m(ent_1)" in c1["dynamic_text"]

    # 小幅位移不改 static_rev，且 refresh=False 不重跑 _build_frontier_list/_build_zone_list
    pose_xy[0] = 3.3
    with mock.patch.object(nav, "_build_frontier_list", side_effect=AssertionError("should reuse")) as _, \
         mock.patch.object(nav, "_build_zone_list", side_effect=AssertionError("should reuse")) as _:
        c2 = svc.navmesh_context(refresh=False)
    assert c2["static_rev"] == c1["static_rev"] and c2["static_text"] == c1["static_text"]
    assert c2["dynamic_text"] != c1["dynamic_text"]

    # query RAG 命中本场 sofa 与历史 snowman
    c_sofa = svc.navmesh_context(query="sofa")
    assert len(c_sofa["matched_landmarks"]) == 1 and "MATCH(sofa)" in c_sofa["dynamic_text"]
    c_snow = svc.navmesh_context(query="snowman")
    assert len(c_snow["matched_history"]) == 1 and "MATCH_PAST:" in c_snow["dynamic_text"]

    # CLI context --text 与 JSON
    spec = importlib.util.spec_from_file_location("dsh_ctl_ctx", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    got_q: list[object] = []
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, p, params=None, **kw: (got_q.append((p, params)) or {"text": "HI_CTX"}))
    assert ctl.main(["context", "-q", "sofa", "--text"]) == 0
    assert "HI_CTX" in capsys.readouterr().out
    assert got_q[0][0] == "/worldmodel/navmesh/context" and got_q[0][1]["q"] == "sofa"


def test_s11_isolated_pocket_context_and_legend_fit() -> None:
    """回归 s11：极小孤岛死角不误报 no_frontier 且总览保留主图 F#/Z#、context 剥离距离括号稳 rev、竖图图例不裁切。"""
    import base64
    from unittest import mock
    import cv2
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession, frontiers, major_frontiers, open_zones
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    # 1) 大厅 72.25 m² + 被 OCC 围死的 0.81 m² center-FREE 极小死角（>= 0.25 m² 不触发 _is_unk_island）
    meta = GridMeta(0.1, (0.0, 0.0), 1.0)
    g = np.full((120, 120), UNK, np.uint8)
    g[10:95, 10:95] = FREE
    g[100:119, 100:119] = OCC
    g[102:117, 102:117] = FREE
    ng = NavGrid(g.copy(), meta)
    ng.build(radius_m=0.25)
    pocket_xy = ng.to_world((109, 109))
    sn = ng.snap_to_center(pocket_xy, 0.5)
    assert sn is not None
    lbl_p = int(ng.labels[sn[0]])
    cw2 = float(ng.meta.cell_world_m) ** 2
    comp_m2 = int(((ng.labels == lbl_p) & (ng.grid == FREE)).sum()) * cw2
    tot_m2 = int((ng.grid == FREE).sum()) * cw2
    assert 0.25 <= comp_m2 < 1.5 and tot_m2 >= 15.0 and comp_m2 < 0.02 * tot_m2
    assert frontiers(ng, pocket_xy, limit=50) == []  # 底层 frontiers() 保持严格不跨分量

    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    m.rasterize = lambda extra=None: NavGrid(g.copy(), meta)  # type: ignore[method-assign]
    sess = NavSession(m, radius_m=0.25)
    sess.explore()
    est_p = {"state": "localized", "xy": pocket_xy, "theta": 0.0, "sigma_m": 0.1}
    info = sess.on_map_update(est_p)
    assert sess.mode == "explore" and info["accepted"] is False and info["reason"] == "start_isolated_pocket"
    picked, _, _ = major_frontiers(ng, pocket_xy, limit=6)
    zones = open_zones(ng, pocket_xy, limit=4)
    assert len(picked) >= 1 and all(f.goal_xy_m[0] < 9.8 and f.goal_xy_m[1] > 2.2 for f, *_ in picked)
    assert len(zones) >= 1 and all(xy[0] < 9.8 and xy[1] > 2.2 for xy, _ in zones)

    # 1b) 死角内全前沿被拉黑（复现 s11 R4 4/4）：同样保持 explore + start_isolated_pocket
    g2 = g.copy()
    g2[102:117, 117:119] = UNK
    ng2 = NavGrid(g2.copy(), meta)
    ng2.build(radius_m=0.25)
    fs_p = frontiers(ng2, pocket_xy, limit=50)
    assert len(fs_p) >= 1
    m2 = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    m2.rasterize = lambda extra=None: NavGrid(g2.copy(), meta)  # type: ignore[method-assign]
    sess2 = NavSession(m2, radius_m=0.25)
    sess2.explore()
    now_t = sess2._clock()
    for fr in fs_p:
        sess2._blacklist_frontier(fr.goal_xy_m, now_t)
    info2 = sess2.on_map_update(est_p)
    assert sess2.mode == "explore" and info2["accepted"] is False
    assert info2["reason"] == "start_isolated_pocket" and info2.get("all_frontiers_blacklisted") is True

    # 2) context static_text 剥离尾部 (X.Xm) 距离，不截断括号且 2.3m -> 2.4m 不抖动 static_rev
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0),
    )
    nav._reset()
    nav.session.ng = ng
    nav.session.last = {"grid": {"observed_free_m2": 72.0}}
    nav._est = lambda offset=None: {"state": "localized", "xy": [5.0, 5.0], "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._frontier_choices = {}
    nav._zone_choices = {
        "origin": {"id": "origin", "kind": "origin", "goal_xy_m": [5.0, 5.0], "near": "glowing blue pool (2.3m)"},
        "Z1": {"id": "Z1", "kind": "open_space", "goal_xy_m": [6.0, 5.0], "near": "(1.2m)"},
    }
    ctx1 = nav.spatial_context(refresh_lists=False)
    assert "ORG(glowing blue pool)" in ctx1["static_text"]
    assert "Z1(open)" in ctx1["static_text"]
    assert "(2.3" not in ctx1["static_text"]
    assert ctx1["static_text"].count("(") == ctx1["static_text"].count(")")
    nav._zone_choices["origin"]["near"] = "glowing blue pool (2.4m)"
    ctx2 = nav.spatial_context(refresh_lists=False)
    assert ctx2["static_rev"] == ctx1["static_rev"]

    # 3) 窄竖图与极窄图底部图例自动缩字号/切换紧凑文案，不超出 cW - 16
    for cols in (140, 70):
        gp = np.full((200, cols), FREE, np.uint8)
        ngp = NavGrid(gp, meta)
        ngp.build(radius_m=0.25)
        nav.session.ng = ngp
        drawn: list[tuple[str, int, float]] = []
        real_put = cv2.putText

        def _spy_put(img: np.ndarray, text: str, org: tuple[int, int], font_face: int, fscale: float, *a: object, **kw: object) -> np.ndarray:
            if str(text).startswith("Red"):
                drawn.append((str(text), int(font_face), float(fscale)))
            return real_put(img, text, org, font_face, fscale, *a, **kw)  # type: ignore[misc]

        with mock.patch.object(cv2, "putText", side_effect=_spy_put):
            gv = nav.grid_view(layer="tristate", annotate=True)
        assert gv is not None and len(drawn) == 1
        arr = np.frombuffer(base64.b64decode(gv["png_base64"]), np.uint8)
        dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert dec is not None
        cw_px = int(dec.shape[1])
        txt, fface, fsc = drawn[0]
        assert 0.24 <= fsc < 0.39
        assert cv2.getTextSize(txt, fface, fsc, 1)[0][0] <= cw_px - 16


def test_s12_avoid_clear_gate_obstacle_escape_and_clamp_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归 s12 #1：avoid_clear 禁推入 OCC/大夹角/过期 pivot；start_obstacle 朝最近 center 安全脱困；clamp/goto-dir 透传 start_obstacle。"""
    from types import SimpleNamespace
    from backend.nav_grid import FREE, OCC, GridMeta, NavGrid
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    # 北侧 y∈[3.0, 5.0] 为 OCC（row 0..20），南侧 y∈[0.0, 3.0] 为 FREE（row 20..50）
    meta = GridMeta(0.1, (0.0, 0.0), 1.0)
    g = np.full((50, 60), FREE, np.uint8)
    g[0:20, :] = OCC
    ng = NavGrid(g, meta)
    ng.build(radius_m=0.25)

    clk = [10.0]
    moves: list[float] = []
    turns: list[float] = []
    nav = OnlineNavigator(
        motion_history=lambda: [],
        send_move=lambda f, _ms: moves.append(float(f)),
        send_turn=lambda d: turns.append(float(d)),
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0, control_hz=10.0),
        clock=lambda: clk[0],
    )
    nav._reset()
    nav.session.ng = ng
    nav._vert_grounded = True
    nav._vert_grounded_at = clk[0]
    pose = {"xy": [3.0, 2.5], "theta": math.pi / 2.0}
    nav._est = lambda offset=None: {"state": "localized", "xy": list(pose["xy"]), "theta": pose["theta"], "sigma_m": 0.1}  # type: ignore[method-assign]
    nav.session.mode = "goto"
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))
    monkeypatch.setattr(type(nav.mapper), "__len__", lambda self: 2)

    def _set_stereo(dc: float = 2.5, dl: float = 2.0, dr: float = 2.0, near: bool = False, floor_ok: bool = True) -> None:
        nav._pose_at = nav._stereo_at = clk[0]
        nav._near = near
        nav._clearance = (dc, dl, dr)
        nav._floor_safe = (floor_ok, 120 if floor_ok else 0, 0, False)

    # 1a) 面朝北墙 OCC（y=2.5 -> 3.35 命中 OCC），刚从 near 释放时禁止开启 avoid_clear
    nav._avoid_stopped = True
    nav._avoid_pivot_used = True
    nav._avoid_pivot_sign = 1.0
    nav._avoid_pivot_since = clk[0] - 0.5
    _set_stereo(dc=2.0, near=False)
    nav.session.step = lambda est, local_stop=False: {"state": "turning", "reason": "align", "forward": 0.0, "turn_rate": -1.0}  # type: ignore[method-assign]
    nav._control_tick(clk[0])
    assert moves == [] and nav._avoid_clear_until == -math.inf

    # 1b) 面朝南侧开阔 FREE，但 pivot 已过期（6.1 s > 2.6 s，模拟 s12 _stall_scan 后）：仍禁止 avoid_clear
    pose["theta"] = -math.pi / 2.0
    nav._avoid_stopped = True
    nav._avoid_pivot_used = True
    nav._avoid_pivot_since = clk[0] - 6.1
    nav.session._follower_goal_err = lambda xy, th: (0.2, th + 0.2)  # type: ignore[method-assign]
    nav._control_tick(clk[0])
    assert moves == [] and nav._avoid_clear_until == -math.inf

    # 1c) 面朝南侧开阔 FREE 且 pivot 有效，但 A* 路径在右侧 94°（> 80°）：禁止 avoid_clear
    nav._avoid_stopped = True
    nav._avoid_pivot_used = True
    nav._avoid_pivot_since = clk[0] - 0.8
    nav.session._follower_goal_err = lambda xy, th: (-math.radians(94.0), th - math.radians(94.0))  # type: ignore[method-assign]
    nav._control_tick(clk[0])
    assert moves == [] and nav._avoid_clear_until == -math.inf

    # 1d) 面朝南侧 FREE、pivot 有效（0.8 s）、|err|=20° <= 80°：允许 avoid_clear 缓行
    nav._avoid_stopped = True
    nav._avoid_pivot_used = True
    nav._avoid_pivot_since = clk[0] - 0.8
    nav.session._follower_goal_err = lambda xy, th: (math.radians(20.0), th + math.radians(20.0))  # type: ignore[method-assign]
    nav._control_tick(clk[0])
    assert len(moves) == 1 and moves[0] >= 0.35 and nav._last_step.get("avoid_clear") is True

    # 2) 身处 OCC 深处 (3.0, 3.35)（距 center y≈2.65 约 0.70 m > 0.5 m）
    nav._reset_avoid()
    nav._obs_esc_used = False
    pose["xy"] = [3.0, 3.35]
    pose["theta"] = math.pi / 2.0  # 面朝北墙（远离 center）
    assert ng.snap_to_center((3.0, 3.35), 0.5) is None
    # goto --clamp 与 goto_relative 透传真实 start_obstacle（不掩盖为 no_reachable_point_toward_goal）
    rc = nav.goto(40.0, 40.0, clamp=True)
    assert rc["ok"] is False and rc["reason"] == "start_obstacle" and rc["clamped"] is False
    rr = nav.goto_relative(direction="back", dist_m=2.0)
    assert rr["ok"] is False and rr["reason"] == "start_obstacle"

    # 面朝北墙触发 start_obstacle：必须先原地转向（不前进撞墙）
    moves.clear(); turns.clear()
    nav.session.mode = "goto"
    nav.session.step = lambda est, local_stop=False: {"state": "blocked", "reason": "start_obstacle", "forward": 0.0, "turn_rate": 0.0}  # type: ignore[method-assign]
    _set_stereo(dc=0.4, near=True, floor_ok=False)
    nav._control_tick(clk[0])
    assert moves == [] and len(turns) == 1 and nav._last_step["reason"] == "start_obstacle_scan"

    # 转回面朝南侧 FREE（指向 center），双目净空充足 -> 缓行脱困
    pose["theta"] = -math.pi / 2.0
    clk[0] += 1.0
    _set_stereo(dc=2.2, dl=1.5, dr=1.5, near=False, floor_ok=True)
    moves.clear(); turns.clear()
    nav._control_tick(clk[0])
    assert nav._last_step["state"] == "obstacle_escape" and moves == [0.30]

    # 走到 center 附近（<= 0.35 m）后停止缓行并进入 obstacle_escape_wait_map 等待刷新
    pose["xy"] = [3.0, 2.70]
    clk[0] += 1.0
    _set_stereo(dc=2.2, near=False, floor_ok=True)
    moves.clear()
    nav._control_tick(clk[0])
    assert nav._last_step["reason"] == "obstacle_escape_wait_map" and moves == [] and nav._obs_esc_used is True

    # 新一次 goto 重置 _obs_esc_used
    nav.goto(3.0, 1.5)
    assert nav._obs_esc_used is False


def test_s12_semantic_rebuild_unlocked_and_loop_mapper_coalesce(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归 s12 #2：语义重聚类期间不阻塞 self._lock 读者；高频小回环按间隔/累计位移合并 mapper.update_poses。"""
    import threading
    from backend import nav_semantic as ns_mod
    from backend.nav_semantic import IncrementalSemanticMap, LocalObservation, SemanticConfig
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    # 1) 语义 merge_map_obbs 移出 self._lock：在 rebuild 卡住期间，hazard_fingerprint 与小幅 update_poses 立即可获锁
    sm = IncrementalSemanticMap(SemanticConfig(enabled=True, world_scale=1.0), session_id="s_lock")
    sm._poses[0] = np.eye(4, dtype=np.float64)
    sm._observations["obs_1"] = LocalObservation(
        obs_id="obs_1", kf_id=0, frame_yaw_deg=0.0, pitch_up_deg=0.0, floor_z=-1.0,
        label="wooden stool", canonical_family="stool", category="furniture",
        fit_mode="solid_obb", hazard_level="none", blocks_nav=False, coverage=0.8,
        quality_score=1.0, clipped=False, cam_dist_m=2.0, created_t=1.0,
        local_corners_lvl_world=[[1.8, -0.2, -1.0], [2.2, -0.2, -1.0], [2.2, 0.2, -1.0], [1.8, 0.2, -1.0],
                                 [1.8, -0.2, -0.5], [2.2, -0.2, -0.5], [2.2, 0.2, -0.5], [1.8, 0.2, -0.5]],
        local_size_lwh=[0.4, 0.4, 0.5],
        local_pts_lvl_world=[[2.0, 0.0, -0.8]],
        local_z_lvl_range=[-1.0, -0.5],
    )
    entered = threading.Event()
    release = threading.Event()
    real_merge = ns_mod.merge_map_obbs

    def _slow_merge(*a: object, **kw: object):
        entered.set()
        release.wait(timeout=3.0)
        return real_merge(*a, **kw)  # type: ignore[misc]

    monkeypatch.setattr(ns_mod, "merge_map_obbs", _slow_merge)
    th = threading.Thread(target=lambda: sm.update_poses({0: np.eye(4)}, force_rebuild=True), daemon=True)
    th.start()
    assert entered.wait(timeout=2.0)
    # 锁必须未被 merge_map_obbs 占用，hazard_fingerprint 与无位移 update_poses 立即返回
    assert sm._lock.acquire(blocking=False)
    sm._lock.release()
    assert isinstance(sm.hazard_fingerprint(), tuple)
    assert sm.update_poses({99: np.eye(4)})["rebuilt"] is False
    release.set()
    th.join(timeout=3.0)
    assert not th.is_alive() and len(sm.list_landmarks()) == 1

    # 2) 高频小回环合并：3.0 s 内连续小修正（< 0.25 m）推迟 update_poses，超时后一次性合并同步
    clk = [10.0]
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(
            loop_closure=False, stereo_prewarm=False, world_scale=1.0,
            map_min_interval_s=0.0, loop_mapper_min_interval_s=3.0, loop_mapper_immediate_shift_m=0.25,
        ),
        clock=lambda: clk[0],
    )
    nav._reset()
    nav._mem_flushed_at = clk[0]
    up_calls: list[float] = []
    monkeypatch.setattr(nav.mapper, "update_poses", lambda poses: (up_calls.append(clk[0]), 0.05)[1])
    monkeypatch.setattr(nav.session, "compute", lambda est, snap: {"ng": None, "mode": "idle", "anchor": None, "follower": None, "contract": None, "gen": snap["gen"], "info": {}})
    monkeypatch.setattr(nav.session, "apply", lambda res: {})

    class _LoopStub:
        def __init__(self) -> None:
            self._p: dict[int, np.ndarray] = {}
            self._off = np.zeros(2)

        def add_keyframe(self, k: int, T: np.ndarray, dist: float, feat: object):
            self._p[int(k)] = np.asarray(T, float).copy()
            self._off = np.array([0.05 * k, 0.0])
            if k in (1, 2, 3):
                return [{"a": 0, "b": k, "correction_m": 0.05}]
            return []

        def pose(self, k: int) -> np.ndarray:
            return self._p[int(k)]

        def poses(self) -> dict[int, np.ndarray]:
            return dict(self._p)

        def offset(self) -> np.ndarray:
            return self._off

        def status(self) -> dict[str, int]:
            return {"count": 3}

    nav.loops = _LoopStub()  # type: ignore[assignment]
    pts = np.array([[2.0, 0.0, -1.0], [2.5, 0.0, -1.0]], dtype=np.float32)
    stage = [0]

    class _Ev(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            s = stage[0]; stage[0] += 1
            if s == 0:
                clk[0] = 10.0; nav._commit_keyframe(1, pts, np.eye(4), None, 0.0, "new", None, None, None, None, map_ev=self)
            elif s == 1:
                clk[0] = 10.5; nav._commit_keyframe(2, pts, np.eye(4), None, 0.5, "new", None, None, None, None, map_ev=self)
            elif s == 2:
                clk[0] = 11.0; nav._commit_keyframe(3, pts, np.eye(4), None, 1.0, "new", None, None, None, None, map_ev=self)
            elif s == 3:
                clk[0] = 13.2  # 超过 3.0 s，无新帧也应按 timeout 唤醒并合并同步
            else:
                nav._stop.set()
            return True

    ev = _Ev()
    nav._mapping_loop(nav._gen, nav._stop, ev)
    # 首回环 t=10.0 立即同步；t=10.5/11.0 均推迟合并；t=13.2 统一补同步 -> 共 2 次（而非 3 次）
    assert up_calls == [10.0, 13.2]


def test_s12_pivot_no_jitter_and_explore_saturation(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归 s12 复盘：avoid_pivot 与 local_obstacle_turn 在 20° 边界不打架；探索长尾饱和收敛及大边界放行。"""
    import importlib.util
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    import backend.nav_mapping as nm_mod
    from backend.nav_mapping import Frontier, KeyframeGridMapper, MapperConfig, NavSession
    from backend.nav_online import OnlineNavConfig, OnlineNavigator

    # 1) avoid_pivot vs local_obstacle_turn 互斥
    clk = [10.0]
    turns: list[float] = []
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda d: turns.append(float(d)),
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0, control_hz=10.0, local_avoid=True),
        clock=lambda: clk[0],
    )
    nav._reset()
    nav.session.mode = "goto"
    nav._est = lambda offset=None: {"state": "localized", "xy": [0.0, 0.0], "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._stereo_at = clk[0]; nav._near = True; nav._clearance = (0.5, 0.6, 2.2)
    nav._avoid_stopped = True; nav._avoid_pivot_locked = True
    nav._avoid_pivot_sign = -1.0; nav._avoid_pivot_since = clk[0]; nav._avoid_pivot_used = True
    # |err|=22° (<= 75°) 时 local_obstacle_turn (+90°/s) 试图反向甩回：必须由 avoid_pivot (-45°/s) 稳住
    nav.session.step = lambda est, local_stop=False: {"state": "turning", "reason": "local_obstacle_turn", "forward": 0.0, "turn_rate": math.radians(90.0)}  # type: ignore[method-assign]
    nav.session._follower_goal_err = lambda xy, th: (math.radians(22.0), math.radians(22.0))  # type: ignore[method-assign]
    clk[0] = 10.5; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert len(turns) == 1 and turns[0] == pytest.approx(-4.5) and "avoid_pivot" in nav._last_step

    # |err|=95° (> 75°) 大角度绕行：让位给 local_obstacle_turn，并关闭本次 pivot（防止回到 20° 再反弹）
    turns.clear()
    nav.session._follower_goal_err = lambda xy, th: (math.radians(95.0), math.radians(95.0))  # type: ignore[method-assign]
    clk[0] = 10.8; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert len(turns) == 1 and turns[0] == pytest.approx(9.0)
    assert nav._avoid_pivot_used is False and nav._avoid_pivot_since == -math.inf

    # 同一停顿内落回 stopped / local_obstacle：因 _avoid_pivot_since 已清，不重新抢回抖动
    turns.clear()
    nav.session.step = lambda est, local_stop=False: {"state": "stopped", "reason": "local_obstacle", "forward": 0.0, "turn_rate": 0.0}  # type: ignore[method-assign]
    clk[0] = 10.9; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert turns == []

    # 超过 2.2 s 窗：同样让位给 local_obstacle_turn
    nav._avoid_pivot_since = 20.0; nav._avoid_pivot_used = True
    nav.session.step = lambda est, local_stop=False: {"state": "turning", "reason": "local_obstacle_turn", "forward": 0.0, "turn_rate": math.radians(90.0)}  # type: ignore[method-assign]
    nav.session._follower_goal_err = lambda xy, th: (math.radians(25.0), math.radians(25.0))  # type: ignore[method-assign]
    clk[0] = 22.5; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert len(turns) == 1 and turns[0] == pytest.approx(9.0) and nav._avoid_pivot_used is False

    # 2) 探索长尾收敛（explore_saturated）
    meta = GridMeta(0.1, (0.0, 0.0), 1.0)
    g = np.full((100, 100), OCC, np.uint8)
    g[5:95, 5:95] = FREE  # 81.0 m²
    g[45:55, 95:100] = UNK
    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    T0 = np.eye(4); T0[0, 3] = 5.0; T0[1, 3] = 5.0
    m.add_keyframe(0, np.array([[2.0, 0.0, -1.0]], np.float32), T0)
    m.rasterize = lambda extra=None: NavGrid(g.copy(), meta)  # type: ignore[method-assign]
    now = [100.0]
    sess = NavSession(m, radius_m=0.25, clock=lambda: now[0])
    fake_fs = [
        Frontier((2.0, 2.0), 1.0, 3.0),
        Frontier((2.2, 2.0), 1.0, 3.0),
        Frontier((2.0, 2.2), 1.0, 3.0),
        Frontier((2.2, 2.2), 1.0, 3.0),
        Frontier((8.5, 5.0), 1.0, 3.5),
        Frontier((8.5, 5.2), 1.0, 3.6),
    ]
    monkeypatch.setattr(nm_mod, "frontiers", lambda ng, xy, limit=500: list(fake_fs))
    edge_val = [1.8]
    monkeypatch.setattr(NavSession, "_frontier_metrics", staticmethod(lambda ng, fs: [(4.0, edge_val[0], 0.8) for _ in fs]))
    est = {"state": "localized", "xy": (5.0, 5.0), "theta": 0.0, "sigma_m": 0.1}
    sess.explore()
    sess._blacklist_frontier((2.1, 2.1), now[0])  # 命中 4/6 (67% >= 35%)

    # (a) 首次初始化水位 -> 保持 explore
    info0 = sess.on_map_update(est)
    assert sess.mode == "explore" and sess._exp_sat_free_m2 == pytest.approx(81.0)

    # (b) 走满 50 m / 55 s 但仍有宽敞边界 (5.0 > 3.5) -> 不提前停
    sess._exp_sat_dist_m = 50.0; sess._exp_sat_s = 55.0
    edge_val[0] = 5.0
    sess.on_map_update(est)
    assert sess.mode == "explore"

    # (c) 走满硬阈值 80 m / 95 s（即使边界 5.0）-> 收敛为 done / explore_saturated，且 apply 后重置水位
    sess._exp_sat_dist_m = 80.0; sess._exp_sat_s = 95.0
    info_h = sess.on_map_update(est)
    assert sess.mode == "done" and info_h["reason"] == "explore_saturated" and info_h.get("explore_saturated") is True
    assert sess.step(est) == {"state": "explore_done", "reason": "explore_saturated", "forward": 0.0, "turn_rate": 0.0}
    assert sess._exp_sat_free_m2 is None and sess._exp_sat_dist_m == 0.0

    # (d) 再次 explore() + 标准档 (50 m / 55 s, edge=1.8 <= 3.5) -> 先验证增图 6 m² 会清零水位，再验证收敛
    sess.explore()
    sess._exp_sat_free_m2 = 75.0; sess._exp_sat_dist_m = 50.0; sess._exp_sat_s = 55.0
    edge_val[0] = 1.8
    sess.on_map_update(est)
    assert sess.mode == "explore" and sess._exp_sat_dist_m == 0.0 and sess._exp_sat_free_m2 == pytest.approx(81.0)
    sess._exp_sat_dist_m = 50.0; sess._exp_sat_s = 55.0
    info_s = sess.on_map_update(est)
    assert sess.mode == "done" and info_s["reason"] == "explore_saturated"

    # (e) step() 仅累计合法位移/时长，忽略 >1.5 m 跳变与 >2 s 空档；cancel->explore 保留，goto 清零
    sess.explore()
    sess.on_map_update(est)
    sess._exp_sat_dist_m = 0.0; sess._exp_sat_s = 0.0
    sess._exp_sat_step_xy = None; sess._exp_sat_step_t = None
    sess.follower = type("_F", (), {"step": lambda self, e, local_stop=False: {"state": "following", "forward": 0.5, "turn_rate": 0.0}})()
    sess.step({**est, "xy": (5.0, 5.0)})
    now[0] += 1.0
    sess.step({**est, "xy": (5.8, 5.0)})  # +0.8 m, +1.0 s
    now[0] += 5.0  # > 2.0 s 忽略 dt
    sess.step({**est, "xy": (8.5, 5.0)})  # +2.7 m > 1.5 m 忽略跳变
    assert sess._exp_sat_dist_m == pytest.approx(0.8) and sess._exp_sat_s == pytest.approx(1.0)
    sess.cancel()
    sess.explore()
    assert sess._exp_sat_dist_m == pytest.approx(0.8)
    sess.goto((6.0, 5.0))
    assert sess._exp_sat_dist_m == 0.0 and sess._exp_sat_free_m2 is None

    # (f) dsh_nav_ctl.wait_for_nav 识别 explore_saturated 为 ok=True
    spec = importlib.util.spec_from_file_location("dsh_ctl_sat", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    cli = type("_C", (), {"get": lambda self, p, **kw: {
        "running": True, "mode": "done", "pose": {"xy_m": [5.0, 5.0], "theta_rad": 0.0},
        "last_step": {"state": "explore_done", "reason": "explore_saturated"},
        "last_plan": {"reason": "explore_saturated"},
    }})()
    wr = ctl._wait_loop(cli, timeout_s=5.0, poll_s=0.25, stall_s=10.0)
    assert wr["ok"] is True and wr["done_reason"] == "explore_saturated"


def test_scene_understanding_step1_summaries_tiers_and_zone_semantics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """场景理解第 1 步：scene_summary/note 入库落盘、major/prop 实体分级、Z# 区域语义摘要与 context/CLI 降噪。"""
    import importlib.util
    from types import SimpleNamespace
    from backend.nav_grid import FREE, UNK, GridMeta, NavGrid
    from backend.nav_obb import PinholeIntrinsics
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from backend.nav_semantic import (
        IncrementalSemanticMap, SemanticConfig, classify_entity_tier,
    )
    from backend.nav_semantic_vlm import SemanticVlmWorker

    # 1) 实体分级规则
    assert classify_entity_tier("furniture", "solid_obb", [0.4, 0.4, 0.5]) == "major"
    assert classify_entity_tier("mirror", "wall_plane", [0.4, 0.05, 0.4]) == "major"
    assert classify_entity_tier("prop", "solid_obb", [0.25, 0.18, 0.15]) == "prop"
    assert classify_entity_tier("prop", "solid_obb", [0.7, 0.7, 2.2]) == "major"
    assert classify_entity_tier("decor", "wall_plane", [0.8, 0.08, 0.9]) == "major"
    assert classify_entity_tier("decor", "wall_plane", [0.3, 0.05, 0.3]) == "prop"

    # 2) SemanticVlmWorker 透传 scene_summary，note 保留、支持 note 检索、save/load 往返一致
    intr = PinholeIntrinsics(width=720, height=405, fx=360.0, fy=360.0, cx=360.0, cy=202.5)
    rng = np.random.default_rng(7)
    floor = np.column_stack([rng.uniform(0.8, 3.8, 600), rng.uniform(-1.5, 1.5, 600), np.full(600, -1.2)])
    # 左侧大木桌（furniture -> major），右侧小瓶子（prop 0.16x0.16x0.24 -> prop）
    table = np.column_stack([rng.uniform(2.0, 2.8, 400), rng.uniform(0.3, 1.1, 400), rng.uniform(-1.15, -0.45, 400)])
    bottle = np.column_stack([rng.uniform(2.0, 2.16, 250), rng.uniform(-0.76, -0.60, 250), rng.uniform(-1.15, -0.90, 250)])
    pts = np.vstack([floor, table, bottle]).astype(np.float32)

    def _bbox(p: np.ndarray) -> list[int]:
        u = intr.fx * (-p[:, 1] / p[:, 0]) + intr.cx
        v = intr.fy * (-p[:, 2] / p[:, 0]) + intr.cy
        return [
            max(0, int(round(u.min() / intr.width * 1000.0)) - 10),
            max(0, int(round(v.min() / intr.height * 1000.0)) - 10),
            min(1000, int(round(u.max() / intr.width * 1000.0)) + 10),
            min(1000, int(round(v.max() / intr.height * 1000.0)) + 10),
        ]

    sm = IncrementalSemanticMap(
        SemanticConfig(enabled=True, world_scale=1.0, default_eye_height_m=1.2, min_points_for_vlm=200),
        session_id="s_u1",
    )
    tk = sm.try_reserve_keyframe(1, pts, np.eye(4, dtype=np.float64), now_s=1.0, skip_novelty_gate=True)
    assert tk is not None

    lms_in = [
        {"label": "wooden worktable", "category": "furniture", "bbox_2d": _bbox(table), "note": "stained oak desk"},
        {"label": "glass bottle", "category": "prop", "bbox_2d": _bbox(bottle), "note": "cobalt pigment jar"},
    ]
    done_ev = __import__("threading").Event()
    worker = SemanticVlmWorker(
        base_url="", api_key="", model="stub", max_workers=1, dim_far=False,
        vlm_fn=lambda img, **kw: ("Bright indoor art studio with oak worktable", lms_in, {}),
    )
    rgb = np.full((64, 64, 3), 120, np.uint8)
    assert worker.submit(tk, rgb, pts, intr, sm, on_committed=lambda _r: done_ev.set())
    assert done_ev.wait(timeout=3.0)
    worker.shutdown(wait=True)

    assert sm.keyframe_summaries() == {1: "Bright indoor art studio with oak worktable"}
    st_sm = sm.status()
    assert st_sm["entities_major"] == 1 and st_sm["entities_prop"] == 1 and st_sm["kf_summaries"] == 1
    all_lms = sm.list_landmarks(include_props=True)
    maj_lms = sm.list_landmarks(include_props=False)
    assert len(all_lms) == 2 and len(maj_lms) == 1 and maj_lms[0]["label"] == "wooden worktable"
    assert maj_lms[0]["tier"] == "major" and maj_lms[0]["note"] == "stained oak desk"
    # 按 note 也能搜到（含 prop）
    hit_note = sm.query_landmark("cobalt pigment")
    assert len(hit_note) == 1 and hit_note[0]["label"] == "glass bottle" and hit_note[0]["tier"] == "prop"

    # save/load 持久化往返
    p_json = tmp_path / "semantic_obbs.json"
    sm.save(p_json)
    sm2 = IncrementalSemanticMap.load(p_json)
    assert sm2.keyframe_summaries() == {1: "Bright indoor art studio with oak worktable"}
    maj2 = sm2.list_landmarks(include_props=False)
    assert len(maj2) == 1 and maj2[0]["note"] == "stained oak desk" and maj2[0]["tier"] == "major"

    # 3) OnlineNavigator：Z# 区域摘要、context 主地标降噪 + SCENE 行 + static_rev 稳定 + CLI --major-only
    g = np.full((100, 100), UNK, np.uint8)
    g[10:90, 10:90] = FREE
    ng = NavGrid(g, GridMeta(0.1, (0.0, 0.0), 1.0))
    ng.build(0.25)
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0),
    )
    nav._reset()
    nav.session.ng = ng
    nav.session.last = {"grid": {"observed_free_m2": 64.0}}
    pose_xy = [3.0, 3.0]
    nav._est = lambda offset=None: {"state": "localized", "xy": list(pose_xy), "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._kf_poses_snap = {1: (3.0, 3.0, 0.0)}
    nav._mem = SimpleNamespace(
        thumb_ids=lambda: frozenset({1}),
        status=lambda: {"world_id": "wrld_s1", "world_key": "wrld_s1", "session_id": "s1"},
    )
    fake_ents = [
        {"entity_id": "ent_p1", "label": "rolled paper", "category": "prop", "tier": "prop", "note": "near stool",
         "center_map_world": [3.5, 3.0, 0.2], "kf_ids": [1], "best_kf_id": 1},
        {"entity_id": "ent_p2", "label": "glass bottle", "category": "prop", "tier": "prop", "note": "blue tint",
         "center_map_world": [3.8, 3.1, 0.2], "kf_ids": [1], "best_kf_id": 1},
        {"entity_id": "ent_m1", "label": "wooden easel", "category": "furniture", "tier": "major", "note": "large canvas",
         "center_map_world": [4.5, 3.0, 0.8], "kf_ids": [1, 2], "best_kf_id": 1},
        {"entity_id": "ent_m2", "label": "wooden worktable", "category": "furniture", "tier": "major", "note": "",
         "center_map_world": [5.0, 3.2, 0.6], "kf_ids": [1], "best_kf_id": 1},
    ]
    nav._semantic = SimpleNamespace(
        revision=3,
        list_landmarks=lambda include_props=True, **kw: [e for e in fake_ents if include_props or e["tier"] != "prop"],
        query_landmark=lambda q, **kw: [e for e in fake_ents if q.lower() in e["label"].lower() or q.lower() in e["note"].lower()],
        keyframe_summaries=lambda: {1: "Bright sunlit studio corner with easel and worktable"},
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))

    lz = nav.list_zones(limit=4)
    z0 = lz["zones"][0]
    assert z0["id"] == "origin" and z0["near"].startswith("wooden easel")  # 优先选 major 而非更近的 prop
    assert z0["landmarks"] == ["wooden easel", "wooden worktable"]
    assert z0["summary"] == "Bright sunlit studio corner with easel and worktable"

    ctx1 = nav.spatial_context(refresh_lists=False, query="bottle")
    assert "entities=4(major=2)" in ctx1["static_text"]
    assert "ORG(wooden easel, wooden worktable)" in ctx1["static_text"]
    assert "SCENE: ORG: Bright sunlit studio corner with easel and worktable" in ctx1["static_text"]
    assert "wooden easel 1.5m(ent_m1)" in ctx1["dynamic_text"]
    assert "(+2 props)" in ctx1["dynamic_text"] and "rolled paper" not in ctx1["dynamic_text"]
    assert ctx1["near_props_omitted"] == 2
    assert len(ctx1["matched_landmarks"]) == 1 and ctx1["matched_landmarks"][0]["tier"] == "prop"
    assert ctx1["matched_landmarks"][0]["note"] == "blue tint"

    # 位移不变动 static_rev
    pose_xy[0] = 3.2
    ctx2 = nav.spatial_context(refresh_lists=False)
    assert ctx2["static_rev"] == ctx1["static_rev"]

    # semantic_landmarks(include_props=False) 过滤 prop
    sl_maj = nav.semantic_landmarks(include_props=False)
    assert [e["entity_id"] for e in sl_maj["entities"]] == ["ent_m1", "ent_m2"]

    # CLI landmarks --major-only 透传 include_props=0 且输出含 tier/note
    spec = importlib.util.spec_from_file_location("dsh_ctl_s1", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    got_p: list[object] = []
    monkeypatch.setattr(
        ctl.NavClient, "get",
        lambda self, p, params=None, **kw: (got_p.append((p, params)) or {
            "available": True, "revision": 3, "entities": fake_ents[2:], "frontiers": [], "active_landmark": None,
        }),
    )
    assert ctl.main(["landmarks", "--major-only"]) == 0
    out_cli = __import__("json").loads(capsys.readouterr().out)
    assert got_p[0][1]["include_props"] == "0"
    assert out_cli["entities"][0]["tier"] == "major" and out_cli["entities"][0]["note"] == "large canvas"


def test_scene_understanding_step2_players_and_step3_v4_affordances_bumps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """场景理解第 2+3 步：双目 3D 玩家测距桥接与动态过滤、v4 room_zone/affordances/INTERACT 与物理碰壁记忆。"""
    import importlib.util
    import json
    import math
    import threading
    from types import SimpleNamespace
    from backend import nav_semantic_vlm
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_mapping import KeyframeGridMapper, MapperConfig, NavSession
    from backend.nav_obb import PinholeIntrinsics
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from backend.nav_semantic import IncrementalSemanticMap, SemanticConfig, normalize_affordances
    from backend.nav_semantic_vlm import (
        SemanticVlmWorker, build_semantic_system_prompt, query_cloud_vlm_landmarks,
    )
    from tests import _bootstrap  # noqa: F401
    from neko_anyadance_body.backend.service import BackendService

    # 1) Step 2A: estimate_bbox_world 双目 3D 测距（35 分位抗背景穿透）+ 陈旧回退 bbox_angle
    clk = [10.0]
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0),
        clock=lambda: clk[0],
    )
    nav._reset()
    pose_xy = [1.0, 2.0]
    pose_th = [math.pi / 2.0]
    nav._est = lambda offset=None: {  # type: ignore[method-assign]
        "state": "localized", "xy": list(pose_xy), "theta": pose_th[0], "sigma_m": 0.1,
    }
    intr = PinholeIntrinsics(width=720, height=405, fx=360.0, fy=360.0, cx=360.0, cy=202.5)
    rng = np.random.default_rng(19)
    # 目标人物在前方 x=2.5 m、左侧 y=0.6 m（60 点），肩后远景墙 x=6.0 m（30 点）
    fg_pts = np.column_stack([
        rng.uniform(2.45, 2.55, 60), rng.uniform(0.55, 0.65, 60), rng.uniform(-0.2, 0.2, 60),
    ])
    bg_pts = np.column_stack([
        rng.uniform(5.9, 6.1, 30), rng.uniform(1.35, 1.55, 30), rng.uniform(-0.3, 0.3, 30),
    ])
    snap_pts = np.vstack([fg_pts, bg_pts]).astype(np.float32)
    u_fg = intr.fx * (-fg_pts[:, 1] / fg_pts[:, 0]) + intr.cx
    v_fg = intr.fy * (-fg_pts[:, 2] / fg_pts[:, 0]) + intr.cy
    p_bbox_norm = [
        max(0.0, float(u_fg.min() / intr.width) - 0.08),
        max(0.0, float(v_fg.min() / intr.height) - 0.12),
        min(1.0, float(u_fg.max() / intr.width) + 0.08),
        min(1.0, float(v_fg.max() / intr.height) + 0.12),
    ]
    nav._stereo_pts_snap = (clk[0], snap_pts, (intr.fx, intr.cx, intr.cy, intr.width, intr.height))
    r3d = nav.estimate_bbox_world(p_bbox_norm)
    assert r3d is not None and r3d["range_source"] == "stereo_3d"
    assert abs(float(r3d["dist_m"]) - math.hypot(2.5, 0.6)) < 0.25
    assert r3d["bearing_deg"] > 0 and r3d["dir"] in ("front", "front-left", "left")
    # theta=pi/2 时前向 +y、左侧 -x -> wx ≈ 1.0 - 0.6 = 0.4, wy ≈ 2.0 + 2.5 = 4.5
    assert r3d["xy_m"] is not None and abs(r3d["xy_m"][0] - 0.4) < 0.25 and abs(r3d["xy_m"][1] - 4.5) < 0.25

    # 双目超时回退 bbox_angle
    clk[0] = 20.0
    r_fb = nav.estimate_bbox_world(p_bbox_norm, max_age_s=2.0)
    assert r_fb is not None and r_fb["range_source"] == "bbox_angle" and r_fb["dist_m"] is None and r_fb["bearing_deg"] > 0
    clk[0] = 10.5

    # 2) Step 2B: BackendService.navmesh_context() 玩家/头像桥接仅进 dynamic_text，不破坏 static_rev
    g = np.full((100, 100), UNK, np.uint8)
    g[10:90, 10:90] = FREE
    ng = NavGrid(g, GridMeta(0.1, (0.0, 0.0), 1.0))
    ng.build(0.25)
    nav.session.ng = ng
    nav.session.last = {"grid": {"observed_free_m2": 64.0}}
    nav._kf_poses_snap = {1: (1.0, 2.0, math.pi / 2.0)}
    nav._mem = SimpleNamespace(
        thumb_ids=lambda: frozenset({1}),
        status=lambda: {"world_id": "wrld_s23", "world_key": "wrld_s23", "session_id": "s23"},
    )
    fake_ents = [
        {
            "entity_id": "ent_b1", "label": "wooden bench", "category": "furniture", "tier": "major",
            "affordances": ["sit"], "note": "near wall", "center_map_world": [2.5, 2.0, 0.4],
            "kf_ids": [1, 2], "best_kf_id": 1,
        },
        {
            "entity_id": "ent_m1", "label": "avatar mirror", "category": "mirror", "tier": "major",
            "affordances": ["mirror"], "note": "", "center_map_world": [3.5, 2.0, 1.0],
            "kf_ids": [1], "best_kf_id": 1,
        },
    ]
    nav._semantic = SimpleNamespace(
        revision=5,
        list_landmarks=lambda include_props=True, affordance=None, **kw: [
            e for e in fake_ents
            if (include_props or e["tier"] != "prop")
            and (not affordance or str(affordance).lower() in (e.get("affordances") or ()))
        ],
        query_landmark=lambda q, **kw: [
            e for e in fake_ents
            if q.lower() in e["label"].lower() or q.lower() in (e.get("affordances") or ())
        ],
        keyframe_summaries=lambda: {1: "Bright art studio with mirror and bench"},
        keyframe_room_zones=lambda: {1: "art studio"},
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))

    vision_ents: list[dict[str, object]] = [
        {"id": "vrchat:player:usr_self", "label": "Me", "attributes": {"is_local": True, "display_name": "Me"}},
        {"id": "vrchat:player:usr_alice", "label": "Alice", "attributes": {"display_name": "Alice"}},
        {"id": "vrchat:player:usr_bob", "label": "Bob", "attributes": {"display_name": "Bob"}},
        {
            "id": "avatar:session:trk_99", "label": "avatar", "visible": True,
            "bbox": p_bbox_norm, "state": "idle", "age_ms": 200.0, "attributes": {},
        },
        {
            "id": "avatar:session:trk_old", "label": "avatar", "visible": False,
            "bbox": [0.1, 0.1, 0.2, 0.2], "state": "gone", "age_ms": 5000.0, "attributes": {},
        },
    ]
    svc = BackendService.__new__(BackendService)
    svc.navmesh = nav
    svc.vision = SimpleNamespace(snapshot=lambda: {"entities": list(vision_ents)})
    svc.world_state = SimpleNamespace(snapshot=lambda: {"entities": []})
    svc.autonomy = SimpleNamespace(snapshot=lambda: {"armed": True, "armed_left_s": 120.0})
    svc.world_model = None
    svc.navmesh_memory = SimpleNamespace()

    # _visible_person_bboxes_norm 仅返回可见人物框
    vis_boxes = svc._visible_person_bboxes_norm()
    assert len(vis_boxes) == 1 and abs(vis_boxes[0][0] - p_bbox_norm[0]) < 1e-6

    ctx_svc1 = svc.navmesh_context(include_history=False)
    assert ctx_svc1["players"]["in_world_count"] == 2
    assert ctx_svc1["players"]["roster"] == ["Alice", "Bob"]
    assert len(ctx_svc1["players"]["visible"]) == 1
    assert ctx_svc1["players"]["visible"][0]["range_source"] == "stereo_3d"
    assert "PLAYERS(in_world=2, visible=1):" in ctx_svc1["dynamic_text"]
    assert "roster: Alice, Bob" in ctx_svc1["dynamic_text"]
    assert "PLAYERS(" not in ctx_svc1["static_text"]
    # Step 3: ZONES 带 room_zone、INTERACT 索引落入 static_text
    assert "ORG[art studio](" in ctx_svc1["static_text"]
    assert "INTERACT:" in ctx_svc1["static_text"]
    assert "avatar mirror[mirror](ent_m1)" in ctx_svc1["static_text"]
    assert "wooden bench[sit](ent_b1)" in ctx_svc1["static_text"]
    assert len(ctx_svc1["interactive_landmarks"]) == 2

    # 玩家进出与位移不改动 static_rev（保 KV cache）
    vision_ents.append({"id": "vrchat:player:usr_carol", "label": "Carol", "attributes": {"display_name": "Carol"}})
    pose_xy[0] = 1.4
    ctx_svc2 = svc.navmesh_context(include_history=False)
    assert ctx_svc2["static_rev"] == ctx_svc1["static_rev"]
    assert ctx_svc2["players"]["in_world_count"] == 3

    # 3) Step 2C + Step 3A: v4 提示词、动态人物标签过滤（保留雕像）、exclude_bboxes_norm、room_zone & affordances 持久化
    prompt_v4 = build_semantic_system_prompt()
    assert "room_zone" in prompt_v4 and "affordances" in prompt_v4 and "OTHER PLAYERS" in prompt_v4
    assert normalize_affordances(["SIT", "bogus", "mirror"], label="couch", category="furniture") == ["sit", "mirror"]
    assert normalize_affordances([], label="wooden chair", category="furniture") == ["sit"]

    fake_vlm_reply = {
        "choices": [{
            "message": {
                "content": json.dumps({
                    "room_zone": "Art Studio",
                    "scene_summary": "Bright art studio with bench and statue",
                    "landmarks": [
                        {"label": "person standing", "category": "prop", "bbox_2d": [100, 100, 300, 800]},
                        {"label": "marble statue", "category": "decor", "bbox_2d": [120, 150, 260, 700]},
                        {"label": "wooden bench", "category": "furniture", "bbox_2d": [400, 500, 700, 850], "affordances": ["sit", "invalid_x"]},
                    ],
                })
            }
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50},
    }
    monkeypatch.setattr(nav_semantic_vlm, "_post_json", lambda *a, **kw: fake_vlm_reply)
    rgb = np.full((64, 64, 3), 120, np.uint8)
    s_txt, v_lms, u_meta = query_cloud_vlm_landmarks(rgb, base_url="http://stub", api_key="k", model="m")
    assert s_txt == "Bright art studio with bench and statue"
    assert u_meta.get("room_zone") == "art studio"
    got_labels = [lm["label"] for lm in v_lms]
    assert "person standing" not in got_labels
    assert "marble statue" in got_labels and "wooden bench" in got_labels
    bench_lm = next(lm for lm in v_lms if lm["label"] == "wooden bench")
    assert bench_lm["affordances"] == ["sit"]

    # SemanticVlmWorker 透传 room_zone 与 exclude_bboxes_norm（屏蔽与人物框重叠的误标物体）
    floor = np.column_stack([rng.uniform(0.8, 3.8, 600), rng.uniform(-1.5, 1.5, 600), np.full(600, -1.2)])
    bench_pts = np.column_stack([rng.uniform(2.0, 2.8, 400), rng.uniform(0.4, 1.1, 400), rng.uniform(-1.15, -0.55, 400)])
    ghost_pts = np.column_stack([rng.uniform(2.0, 2.5, 350), rng.uniform(-0.9, -0.4, 350), rng.uniform(-1.15, -0.20, 350)])
    pts_all = np.vstack([floor, bench_pts, ghost_pts]).astype(np.float32)

    def _bbox_1000(p: np.ndarray) -> list[int]:
        u = intr.fx * (-p[:, 1] / p[:, 0]) + intr.cx
        v = intr.fy * (-p[:, 2] / p[:, 0]) + intr.cy
        return [
            max(0, int(round(u.min() / intr.width * 1000.0)) - 10),
            max(0, int(round(v.min() / intr.height * 1000.0)) - 10),
            min(1000, int(round(u.max() / intr.width * 1000.0)) + 10),
            min(1000, int(round(v.max() / intr.height * 1000.0)) + 10),
        ]

    b_bench = _bbox_1000(bench_pts)
    b_ghost = _bbox_1000(ghost_pts)
    ghost_norm = (b_ghost[0] / 1000.0, b_ghost[1] / 1000.0, b_ghost[2] / 1000.0, b_ghost[3] / 1000.0)

    sm = IncrementalSemanticMap(
        SemanticConfig(enabled=True, world_scale=1.0, default_eye_height_m=1.2, min_points_for_vlm=200),
        session_id="s_u23",
    )
    tk = sm.try_reserve_keyframe(1, pts_all, np.eye(4, dtype=np.float64), now_s=1.0, skip_novelty_gate=True)
    assert tk is not None
    commit_out: list[dict[str, object]] = []
    done_ev = threading.Event()
    worker = SemanticVlmWorker(
        base_url="", api_key="", model="stub", max_workers=1, dim_far=False,
        vlm_fn=lambda img, **kw: (
            "Art studio corner",
            [
                {"label": "wooden bench", "category": "furniture", "bbox_2d": b_bench, "affordances": ["sit"]},
                {"label": "blue coat rack", "category": "furniture", "bbox_2d": b_ghost},
            ],
            {"room_zone": "art studio"},
        ),
    )
    assert worker.submit(
        tk, rgb, pts_all, intr, sm,
        exclude_bboxes_norm=[ghost_norm],
        on_committed=lambda r: (commit_out.append(r) or done_ev.set()),
    )
    assert done_ev.wait(timeout=3.0)
    worker.shutdown(wait=True)

    assert commit_out and commit_out[0]["rejected"] == 1
    assert sm.keyframe_room_zones() == {1: "art studio"}
    st_sm = sm.status()
    assert st_sm["rejected_reasons"].get("dynamic_person_mask") == 1
    assert st_sm["entities_interactive"] == 1 and st_sm["kf_room_zones"] == 1
    sit_lms = sm.list_landmarks(affordance="sit")
    assert len(sit_lms) == 1 and sit_lms[0]["label"] == "wooden bench" and sit_lms[0]["affordances"] == ["sit"]
    assert len(sm.list_landmarks(affordance="portal")) == 0
    assert len(sm.query_landmark("sit")) == 1

    # save / load 往返保留 room_zone 与 affordances
    p_json = tmp_path / "semantic_v4.json"
    sm.save(p_json)
    sm_loaded = IncrementalSemanticMap.load(p_json)
    assert sm_loaded.keyframe_room_zones() == {1: "art studio"}
    sit_loaded = sm_loaded.list_landmarks(affordance="sit")
    assert len(sit_loaded) == 1 and sit_loaded[0]["affordances"] == ["sit"]

    # CLI landmarks -a sit 透传 affordance 并输出 aff
    spec = importlib.util.spec_from_file_location("dsh_ctl_s23", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    got_p: list[object] = []
    monkeypatch.setattr(
        ctl.NavClient, "get",
        lambda self, p, params=None, **kw: (got_p.append((p, params)) or {
            "available": True, "revision": 5, "entities": fake_ents[:1], "frontiers": [], "active_landmark": None,
        }),
    )
    assert ctl.main(["landmarks", "-a", "sit"]) == 0
    out_cli = json.loads(capsys.readouterr().out)
    assert got_p[0][1]["affordance"] == "sit"
    assert out_cli["entities"][0]["aff"] == ["sit"]

    # 4) Step 3B: NavSession 物理碰壁升级、刷写 OCC 与穿行证伪自清
    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    # 注入一个平地关键帧使 rasterize 有可用 FREE 区域
    g_pts = np.column_stack([
        rng.uniform(0.5, 4.5, 2500), rng.uniform(-2.0, 2.0, 2500), np.full(2500, -1.2),
    ]).astype(np.float32)
    m.add_keyframe(0, g_pts, np.eye(4, dtype=np.float64))
    sess = NavSession(m, radius_m=0.25, clock=lambda: clk[0])
    # 首次碰壁（promote_hits=2）仅候选不激活；第二次命中升级激活
    assert sess.note_physical_bump(2.5, 0.0, radius_m=0.35, promote_hits=2) is False
    res0 = sess.compute({"state": "localized", "xy": (1.0, 0.0), "theta": 0.0}, sess.snapshot())
    assert res0["info"].get("bump_barriers", 0) == 0
    rc_b = res0["ng"].to_cell((2.5, 0.0))
    assert int(res0["ng"].grid[rc_b[0], rc_b[1]]) != OCC

    assert sess.note_physical_bump(2.55, 0.05, radius_m=0.35, promote_hits=2) is True
    res1 = sess.compute({"state": "localized", "xy": (1.0, 0.0), "theta": 0.0}, sess.snapshot())
    sess.apply(res1)
    assert res1["info"].get("bump_barriers") == 1
    rc_b1 = res1["ng"].to_cell((2.5, 0.0))
    assert int(res1["ng"].grid[rc_b1[0], rc_b1[1]]) == OCC

    # 身体实际走过 (2.5, 0.0) -> 自动清除
    res2 = sess.compute({"state": "localized", "xy": (2.5, 0.0), "theta": 0.0}, sess.snapshot())
    sess.apply(res2)
    assert len(sess._bump_barriers) == 0
    assert res2["info"].get("bump_barriers", 0) == 0

    # 5) Step 3B: OnlineNavigator._control_tick 透明玻璃/空气墙推墙失速检测
    nav_b = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0, bump_barrier_detect=True),
        clock=lambda: clk[0],
    )
    nav_b._reset()
    nav_b.session.ng = ng
    nav_b.session.mode = "goto"
    nav_b._stereo_at = clk[0]
    nav_b._near = False
    nav_b._clearance = (3.0, 3.0, 3.0)
    nav_b._floor_safe = (True, 200, 0, False)
    nav_b._est = lambda offset=None: {  # type: ignore[method-assign]
        "state": "localized", "xy": (3.0, 3.0), "theta": 0.0, "sigma_m": 0.1,
    }
    monkeypatch.setattr(
        nav_b.session, "step",
        lambda _est, local_stop=False: {"state": "following", "forward": 0.55, "turn_rate": 0.0},
    )
    req_cnt = [0]
    monkeypatch.setattr(nav_b, "_request_map_update", lambda: req_cnt.__setitem__(0, req_cnt[0] + 1))

    t0 = 100.0
    seen_added: list[object] = []
    for i in range(12):  # 0.0..2.2s（每步 0.2s），第 10 步达到 1.8s，后续处于 2.5s 冷却不重复添加
        clk[0] = t0 + i * 0.2
        nav_b._stereo_at = clk[0]
        nav_b._control_tick(clk[0])
        if nav_b._last_step.get("bump_barrier_added") is not None:
            seen_added.append(nav_b._last_step["bump_barrier_added"])
    assert len(nav_b.session._bump_barriers) == 1
    bx, by, br, bhits = nav_b.session._bump_barriers[0]
    assert bhits >= 2 and abs(bx - 3.75) < 0.05 and abs(by - 3.0) < 0.05 and abs(br - 0.35) < 1e-6
    assert seen_added == [[3.75, 3.0]]
    assert req_cnt[0] >= 1


def test_s13_fixes_player_fp_gate_interact_trim_backswing_and_hard_sat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """s13 实测 4 项修复回归：单人房玩家误检门控、interact 静物防泛化、static_text 词边界截断、following 回摆拦截与密集家具饱和收敛。"""
    import math
    from types import SimpleNamespace
    import backend.nav_mapping as nm_mod
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_mapping import Frontier, KeyframeGridMapper, MapperConfig, NavSession
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from backend.nav_semantic import normalize_affordances
    from backend.nav_semantic_vlm import build_semantic_system_prompt
    from tests import _bootstrap  # noqa: F401
    from neko_anyadance_body.backend.service import BackendService

    # 1) 单人房日志权威门控 + 独立模式 YOLO 置信度/尺寸门控
    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: "test",
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0),
    )
    nav._reset()
    g = np.full((100, 100), UNK, np.uint8)
    g[10:90, 10:90] = FREE
    ng = NavGrid(g, GridMeta(0.1, (0.0, 0.0), 1.0))
    ng.build(0.25)
    nav.session.ng = ng
    nav.session.last = {"grid": {"observed_free_m2": 64.0}}
    nav._est = lambda offset=None: {"state": "localized", "xy": [2.0, 2.0], "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._kf_poses_snap = {1: (2.0, 2.0, 0.0)}
    nav._mem = SimpleNamespace(
        thumb_ids=lambda: frozenset({1}),
        status=lambda: {"world_id": "wrld_s13", "world_key": "wrld_s13", "session_id": "s13"},
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))

    vis_snap: dict[str, object] = {"entities": []}
    svc = BackendService.__new__(BackendService)
    svc.navmesh = nav
    svc.vision = SimpleNamespace(snapshot=lambda: dict(vis_snap))
    svc.world_state = SimpleNamespace(snapshot=lambda: {"entities": []})
    svc.autonomy = SimpleNamespace(snapshot=lambda: {"armed": True, "armed_left_s": None})
    svc.world_model = None
    svc.navmesh_memory = SimpleNamespace()

    # (a) VRChat 日志已接入且仅本机玩家 -> 权威确认空房，即便高置信大框也屏蔽
    vis_snap["entities"] = [
        {"id": "vrchat:player:usr_self", "label": "Me", "source": ["vrchat_log"], "attributes": {"is_local": True}},
        {"id": "avatar:session:8", "label": "person", "visible": True, "confidence": 0.85, "bbox": [0.4, 0.2, 0.6, 0.8], "age_ms": 100.0},
    ]
    assert svc._visible_person_bboxes_norm() == []
    ctx_solo = svc.navmesh_context(include_history=False)
    assert ctx_solo["players"]["vrchat_log_active"] is True
    assert ctx_solo["players"]["in_world_count"] == 0 and ctx_solo["players"]["visible"] == []
    assert "PLAYERS(" not in ctx_solo["dynamic_text"]

    # (b) 独立模式（无 vrchat_log）：低置信（0.38）与墙面小头像（bh=0.09）被滤掉，近处高置信真人保留
    vis_snap["entities"] = [
        {"id": "avatar:session:low", "label": "person", "visible": True, "confidence": 0.38, "bbox": [0.4, 0.2, 0.6, 0.8], "age_ms": 100.0},
        {"id": "avatar:session:icon", "label": "person", "visible": True, "confidence": 0.88, "bbox": [0.70, 0.40, 0.78, 0.49], "age_ms": 100.0},
        {"id": "avatar:session:real", "label": "person", "visible": True, "confidence": 0.82, "bbox": [0.35, 0.20, 0.55, 0.70], "age_ms": 100.0},
    ]
    boxes_sa = svc._visible_person_bboxes_norm()
    assert len(boxes_sa) == 1 and abs(boxes_sa[0][0] - 0.35) < 1e-6
    ctx_sa = svc.navmesh_context(include_history=False)
    assert ctx_sa["players"]["vrchat_log_active"] is False
    assert [p["id"] for p in ctx_sa["players"]["visible"]] == ["avatar:session:real"]

    # 2) v4 interact 提示词收紧 + 普通静物 interact 过滤
    p_v4 = build_semantic_system_prompt()
    assert "NEVER tag ordinary passive furniture" in p_v4
    assert normalize_affordances(["interact"], label="wooden easel", category="furniture") == []
    assert normalize_affordances(["interact"], label="wooden worktable", category="furniture") == []
    assert normalize_affordances(["interact"], label="stack of books", category="prop") == []
    assert normalize_affordances(["interact"], label="art supplies", category="prop") == []
    assert normalize_affordances(["door", "interact"], label="dark door", category="doorway") == ["door", "interact"]
    assert normalize_affordances(["interact"], label="control panel", category="prop") == ["interact"]

    # 3) static_text 词边界截断（不劈开英文单词、不留悬空连接词）
    fake_ents_t = [
        {"entity_id": "e1", "label": "indoor grass patch", "category": "hazard_zone", "tier": "major", "center_map_world": [2.2, 2.0, 0.1], "kf_ids": [1], "best_kf_id": 1},
        {"entity_id": "e2", "label": "wooden worktable", "category": "furniture", "tier": "major", "center_map_world": [2.4, 2.0, 0.5], "kf_ids": [1], "best_kf_id": 1},
        {"entity_id": "e3", "label": "framed painting", "category": "decor", "tier": "major", "center_map_world": [2.6, 2.0, 1.0], "kf_ids": [1], "best_kf_id": 1},
    ]
    nav._semantic = SimpleNamespace(
        revision=9,
        list_landmarks=lambda include_props=True, **kw: list(fake_ents_t),
        query_landmark=lambda q, **kw: [],
        keyframe_summaries=lambda: {1: "An open-air art studio with easels, artwork, tables, shelving, and a patch of overgrown grass."},
        keyframe_room_zones=lambda: {1: "art studio"},
    )
    ctx_tr = nav.spatial_context(refresh_lists=True)
    assert "framed pai)" not in ctx_tr["static_text"] and not ctx_tr["static_text"].endswith("and a pat")
    assert "ORG[art studio](indoor grass patch, wooden worktable, framed painting)" in ctx_tr["static_text"]
    scene_ln = next(ln for ln in ctx_tr["static_text"].splitlines() if ln.startswith("SCENE:"))
    assert scene_ln.endswith("and a patch") and not scene_ln.endswith((" a", " an", " the", " and", " pat"))

    # 4) _stall_scan 转离受阻方向 >=10° 后，PathFollower 的 following 回摆必须被即时拦截
    now = [100.0]
    m = KeyframeGridMapper(MapperConfig(res_m=0.1, world_scale=1.0))
    T0 = np.eye(4); T0[0, 3] = 5.0; T0[1, 3] = 5.0
    m.add_keyframe(0, np.array([[2.0, 0.0, -1.0]], np.float32), T0)
    g_sat = np.full((100, 100), OCC, np.uint8)
    g_sat[5:95, 5:95] = FREE  # 81.0 m²
    g_sat[45:55, 95:100] = UNK
    m.rasterize = lambda extra=None: NavGrid(g_sat.copy(), GridMeta(0.1, (0.0, 0.0), 1.0))  # type: ignore[method-assign]
    sess = NavSession(m, radius_m=0.25, clock=lambda: now[0])
    sess.ng = NavGrid(g_sat.copy(), GridMeta(0.1, (0.0, 0.0), 1.0))
    sess.goto((8.0, 5.0))
    sess._awaiting = False
    sess._stuck_key = ("stopped", "local_obstacle")
    sess._stuck_since = now[0] - 3.0
    sess._scan_turn_since = now[0] - 0.5
    sess._stuck_fwd = (1.0, 0.0)
    sess._stuck_xy = (5.0, 5.0)
    sess.follower = SimpleNamespace(
        path=np.array([[5.0, 5.0], [8.0, 5.0]]),
        cfg=SimpleNamespace(goal_tol_m=0.3),
        local_goal=lambda xy, th: (
            -math.sin(0.0 - th) * 3.0,
            math.cos(0.0 - th) * 3.0,
        ),
        step=lambda est, local_stop=False: {"state": "following", "forward": 0.4, "turn_rate": -1.5},
    )
    # 机身已左转 25° 脱离近距锥 -> following 想回摆向 0° 必须触发 replan_after_local_block
    out_blk = sess.step({"state": "localized", "xy": (5.0, 5.0), "theta": math.radians(25.0), "sigma_m": 0.1}, local_stop=False)
    assert out_blk["state"] == "wait_map" and out_blk["reason"] == "replan_after_local_block"

    # 若未转向（theta=0°，说明前方障碍自己走开了）-> 正常放行 following
    sess2 = NavSession(m, radius_m=0.25, clock=lambda: now[0])
    sess2.ng = sess.ng
    sess2.goto((8.0, 5.0))
    sess2._awaiting = False
    sess2._stuck_key = ("stopped", "local_obstacle")
    sess2._stuck_since = now[0] - 3.0
    sess2._scan_turn_since = now[0] - 0.5
    sess2._stuck_fwd = (1.0, 0.0)
    sess2._stuck_xy = (5.0, 5.0)
    sess2.follower = sess.follower
    out_go = sess2.step({"state": "localized", "xy": (5.0, 5.0), "theta": 0.0, "sigma_m": 0.1}, local_stop=False)
    assert out_go["state"] == "following"

    # 5) 密集家具房间（25 个小前沿仅 2 个在冷却表，8% < 25%）走满硬阈值 60 m / 70 s 仍能干净饱和收敛
    many_fs = [Frontier((2.0 + 0.1 * i, 2.0), 1.0, 3.0) for i in range(2)] + [
        Frontier((7.5, 2.0 + 0.25 * i), 1.0, 3.5) for i in range(23)
    ]
    monkeypatch.setattr(nm_mod, "frontiers", lambda ng_, xy, limit=500: list(many_fs))
    monkeypatch.setattr(NavSession, "_frontier_metrics", staticmethod(lambda ng_, fs_: [(4.0, 4.5, 0.8) for _ in fs_]))
    est_s = {"state": "localized", "xy": (5.0, 5.0), "theta": 0.0, "sigma_m": 0.1}
    sess.explore()
    sess._blacklist_frontier((2.05, 2.0), now[0])  # 仅命中 2/25 = 8%
    sess.on_map_update(est_s)
    assert sess.mode == "explore"
    sess._exp_sat_dist_m = 50.0; sess._exp_sat_s = 55.0
    sess.on_map_update(est_s)
    assert sess.mode == "explore"
    sess._exp_sat_dist_m = 62.0; sess._exp_sat_s = 72.0
    info_sat = sess.on_map_update(est_s)
    assert sess.mode == "done" and info_sat["reason"] == "explore_saturated"


def test_llm_fast_loop_som_brief_events_find_and_goto_act(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """高层 LLM 低延迟闭环：第一人称 3D SoM 标注与 #1 导航、brief 一跳包与 KV Cache、事件流长轮询、find_and_goto 无缝衔接与 navmesh_act 回执。"""
    import base64
    import importlib.util
    import json
    import threading
    import time
    from types import SimpleNamespace
    import cv2
    from backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from tests import _bootstrap  # noqa: F401
    from neko_anyadance_body.backend.service import BackendService

    nav = OnlineNavigator(
        motion_history=lambda: [], send_move=lambda _f, _ms: None, send_turn=lambda _r: None,
        stop_motion=lambda: None, drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0),
    )
    nav._reset()
    g = np.full((100, 100), UNK, np.uint8)
    g[10:90, 10:90] = FREE
    ng = NavGrid(g, GridMeta(0.1, (0.0, 0.0), 1.0))
    # 在 x=5.0, y=2.0 处立一面薄墙，遮挡其后 x=6.8 处的穿墙地标
    rc_w = ng.to_cell((5.0, 2.0))
    ng.grid[rc_w[0] - 3 : rc_w[0] + 4, rc_w[1] - 2 : rc_w[1] + 3] = OCC
    ng.build(0.25)
    nav.session.ng = ng
    nav.session.last = {"grid": {"observed_free_m2": 64.0}}
    nav.mapper.add_keyframe(0, np.array([[2.0, 0.0, -1.2]], np.float32), np.eye(4, dtype=np.float64))
    nav._est = lambda offset=None: {"state": "localized", "xy": [2.0, 2.0], "theta": 0.0, "sigma_m": 0.1}  # type: ignore[method-assign]
    nav._clearance = (1.8, 2.4, 0.7)
    nav._kf_poses_snap = {1: (2.0, 2.0, 0.0)}
    nav._mem = SimpleNamespace(
        thumb_ids=lambda: frozenset({1}),
        status=lambda: {"world_id": "wrld_fast", "world_key": "wrld_fast", "session_id": "s_fast"},
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))

    live_ents: list[dict[str, object]] = [
        {
            "entity_id": "ent_00001", "label": "dark door", "category": "doorway", "tier": "major",
            "affordances": ["door", "interact"], "navigable": True, "center_map_world": [4.0, 2.0, -0.05],
            "kf_ids": [1], "best_kf_id": 1,
        },
        {
            "entity_id": "ent_00002", "label": "wooden stool", "category": "furniture", "tier": "major",
            "affordances": ["sit"], "navigable": True, "center_map_world": [4.2, 2.35, -0.10],
            "kf_ids": [1], "best_kf_id": 1,
        },
        {
            "entity_id": "ent_00003", "label": "rear painting", "category": "decor", "tier": "major",
            "affordances": [], "navigable": True, "center_map_world": [0.5, 2.0, 0.0],  # 在身后，不可入镜
            "kf_ids": [1], "best_kf_id": 1,
        },
        {
            "entity_id": "ent_00004", "label": "occluded painting", "category": "decor", "tier": "major",
            "affordances": [], "navigable": True, "center_map_world": [6.8, 2.0, 0.0],  # 被 x=5.0 墙体遮挡，不可穿墙投出
            "kf_ids": [1], "best_kf_id": 1,
        },
    ]

    class _FakeSem:
        revision = 5
        session_id = "s_fast"
        def status(self):
            return {"active": True, "entities": len(live_ents), "revision": self.revision}
        def list_landmarks(self, include_props=True, affordance=None, category=None, navigable_only=False, **kw):
            out = []
            for e in live_ents:
                if not include_props and e.get("tier") == "prop":
                    continue
                if category and str(e.get("category")).lower() != str(category).lower():
                    continue
                if affordance and str(affordance).lower() not in (e.get("affordances") or ()):
                    continue
                if navigable_only and not e.get("navigable", True):
                    continue
                out.append(e)
            return out
        def query_landmark(self, q, **kw):
            ql = str(q).lower()
            return [e for e in live_ents if ql in str(e["label"]).lower() or ql in (e.get("affordances") or ())]
        def viewing_pose_world(self, eid):
            for e in live_ents:
                if e["entity_id"] == eid:
                    cx, cy = e["center_map_world"][:2]
                    return {
                        "entity_id": eid, "label": e["label"], "category": e["category"],
                        "best_kf_id": 1, "view_xy_world": [max(1.5, float(cx) - 1.0), float(cy)],
                        "view_yaw_deg": 0.0, "entity_xy_world": [float(cx), float(cy)],
                        "navigable": True, "blocks_nav": False,
                    }
            return None
        def keyframe_summaries(self):
            return {1: "Art studio with dark door and wooden stool"}
        def keyframe_room_zones(self):
            return {1: "art studio"}

    nav._semantic = _FakeSem()  # type: ignore[assignment]

    # 准备合成第一人称 JPEG 帧与可见真人
    raw_bgr = np.full((405, 720, 3), 90, np.uint8)
    ok_j, raw_buf = cv2.imencode(".jpg", raw_bgr)
    assert ok_j
    raw_jpg = raw_buf.tobytes()

    svc = BackendService.__new__(BackendService)
    svc.navmesh = nav
    svc.vision = SimpleNamespace(
        latest_frame=lambda max_age_ms=3000, overlay=False: {"available": True, "data": raw_jpg, "frame_id": "f1", "age_ms": 50.0},
        snapshot=lambda: {
            "entities": [
                {"id": "vrchat:player:usr_alice", "label": "Alice", "source": ["vrchat_log"], "attributes": {"display_name": "Alice"}},
                {"id": "avatar:session:1", "label": "person", "visible": True, "confidence": 0.88, "bbox": [0.65, 0.25, 0.82, 0.80], "age_ms": 80.0},
            ],
        },
    )
    svc.world_state = SimpleNamespace(snapshot=lambda: {"entities": []})
    svc.autonomy = SimpleNamespace(snapshot=lambda: {"armed": True, "armed_left_s": 200.0})
    svc.world_model = None
    svc.navmesh_memory = SimpleNamespace()

    # 1) 第一人称 3D SoM 标注图：眼高系 Z 居中对齐、排除身后与墙后遮挡地标、邻近胶囊零重叠、支持 #1 导航
    som = svc.navmesh_som_frame(max_width=480)
    assert som["ok"] is True and som["available"] is True and som["image_size"][0] == 480
    assert isinstance(som.get("data_base64"), str) and len(base64.b64decode(som["data_base64"])) > 500
    mark_eids = [m["entity_id"] for m in som["marks"]]
    assert "ent_00001" in mark_eids and "ent_00002" in mark_eids
    assert "ent_00003" not in mark_eids and "ent_00004" not in mark_eids
    # 眼高系 ez=-0.05 应落在画面纵中附近（不再因多减 cam_h 掉到底边）
    m_door = next(m for m in som["marks"] if m["entity_id"] == "ent_00001")
    m_stool = next(m for m in som["marks"] if m["entity_id"] == "ent_00002")
    assert abs(m_door["px"][1] - som["image_size"][1] * 0.5) < 25
    # 两个邻近标点的胶囊矩形必须零重叠
    b1x1, b1y1, b1x2, b1y2 = m_door["pill_box"]
    b2x1, b2y1, b2x2, b2y2 = m_stool["pill_box"]
    assert not (b1x1 < b2x2 and b1x2 > b2x1 and b1y1 < b2y2 and b1y2 > b2y1)
    assert som["clearance_m"] == [1.8, 2.4, 0.7] and len(som["players"]) == 1
    assert nav.resolve_som_mark("#1")["entity_id"] == som["marks"][0]["entity_id"]  # type: ignore[index]
    r_mk = nav.goto_landmark(entity_id="#1")
    assert r_mk["ok"] is True and r_mk["landmark"]["entity_id"] == som["marks"][0]["entity_id"]
    assert r_mk["est_dist_m"] is not None and r_mk["est_eta_s"] is not None

    # 2) brief 一跳决策包：首调返回静文+增量+SoM，二调命中 static_rev 省去静文保 KV Cache
    b1 = svc.navmesh_brief(with_image="som", include_history=False)
    assert b1["ok"] is True and b1["static_unchanged"] is False and b1["static_text"] is not None
    assert b1["delta"]["new_landmarks_total"] == 4 and b1["cursors"]["entity_seq"] == 4
    assert "SOM_MARKS:" in b1["prompt_text"] and "DELTA:" in b1["prompt_text"]
    b2 = svc.navmesh_brief(
        since_static_rev=b1["cursors"]["static_rev"],
        since_entity_seq=b1["cursors"]["entity_seq"],
        since_event_seq=b1["cursors"]["event_seq"],
        include_history=False,
    )
    assert b2["static_unchanged"] is True and b2["static_text"] is None
    assert b2["delta"]["new_landmarks"] == [] and "[MAP world=" not in b2["prompt_text"]

    # 3) 事件流长轮询：后台等待并在事件发射后即时唤醒（远小于 3.0 s 超时）
    ev_seq0 = nav.event_seq()
    ev_box: list[dict[str, object]] = []
    t_wait0 = time.monotonic()
    th_ev = threading.Thread(
        target=lambda: ev_box.append(svc.navmesh_events(since=ev_seq0, wait_s=3.0, kinds="arrived")),
        daemon=True,
    )
    th_ev.start()
    time.sleep(0.05)
    nav._emit_nav_event("arrived", {"reason": "test_wake"})
    th_ev.join(timeout=2.0)
    assert (time.monotonic() - t_wait0) < 1.2
    assert ev_box and ev_box[0]["timed_out"] is False and ev_box[0]["events"][0]["reason"] == "test_wake"  # type: ignore[index]

    # 4) 复合技能 find_and_goto：已有直达 + 未有自动探索并在 VLM 认出后毫秒级无缝转导航 + 探完未找到
    fg_hit = svc.navmesh_find_and_goto(affordance="door")
    assert fg_hit["ok"] is True and fg_hit["phase"] == "approaching" and fg_hit["found_immediately"] is True
    assert fg_hit["landmark"]["entity_id"] == "ent_00001"

    ev_before_find = nav.event_seq()
    fg_miss = svc.navmesh_find_and_goto(query="avatar mirror", auto_explore=True)
    assert fg_miss["ok"] is True and fg_miss["phase"] == "searching" and fg_miss["found_immediately"] is False
    assert nav.session.mode == "explore" and nav._find_goal is not None and nav._find_goal["state"] == "searching"
    # 模拟后台 VLM 提交新发现的 avatar mirror -> 自动切到 goto_landmark 并发 target_found 事件
    live_ents.append({
        "entity_id": "ent_00010", "label": "avatar mirror", "category": "mirror", "tier": "major",
        "affordances": ["mirror"], "navigable": True, "center_map_world": [5.0, 2.0, 1.1],
        "kf_ids": [1], "best_kf_id": 1,
    })
    nav._semantic.revision = 6  # type: ignore[union-attr]
    nav._on_semantic_committed({"accepted": True, "added": 1, "entities": 4, "revision": 6})
    assert nav.session.mode == "goto"
    assert nav._active_landmark is not None and nav._active_landmark["entity_id"] == "ent_00010"
    assert nav._find_goal is not None and nav._find_goal["state"] == "found_approaching"
    ev_after = nav.wait_events(since=ev_before_find, wait_s=0.0)["events"]
    assert any(e["kind"] == "target_found" and e["landmark"]["entity_id"] == "ent_00010" for e in ev_after)

    # 探完仍未找到 -> target_not_found
    fg_nf = svc.navmesh_find_and_goto(query="invisible unicorn", auto_explore=True)
    assert fg_nf["ok"] is True and fg_nf["phase"] == "searching"
    ev_nf0 = nav.event_seq()
    nav.session.mode = "done"
    nav.session.last = {"reason": "explore_saturated"}
    nav._control_tick(nav._clock())
    assert nav._find_goal is not None and nav._find_goal["state"] == "not_found"
    assert any(e["kind"] == "target_not_found" for e in nav.wait_events(since=ev_nf0, wait_s=0.0)["events"])

    # 5) 统一高层动作门面 navmesh_act：异步快返 + 服务端事件等待附完整终态回执 + 失败附带 recovery_options
    act_async = svc.navmesh_act({"action": "goto", "mark": "#1", "wait_s": 0})
    assert act_async["ok"] is True and act_async["async"] is True and act_async["est_dist_m"] is not None

    act_fail = svc.navmesh_act({"action": "goto", "query": "nonexistent_object_xyz"})
    assert act_fail["ok"] is False and len(act_fail["recovery_options"]) >= 1

    # 事件驱动等待：50 ms 后发射 arrived，act 在 <1.2 s 内携完整 receipt + som_frame 返回
    def _fire_arrive() -> None:
        time.sleep(0.06)
        nav._emit_nav_event("arrived", {"reason": "landmark_arrived"})

    th_arr = threading.Thread(target=_fire_arrive, daemon=True)
    th_arr.start()
    t_a0 = time.monotonic()
    act_sync = svc.navmesh_act({"action": "goto", "mark": "#1", "wait_s": 4.0, "with_image": "som"})
    th_arr.join(timeout=2.0)
    assert (time.monotonic() - t_a0) < 1.5
    assert act_sync["ok"] is True and act_sync["async"] is False and act_sync["done_reason"] == "landmark_arrived"
    assert "receipt" in act_sync and act_sync["receipt"]["som_frame"]["available"] is True

    # 6) CLI 新子命令（snap --annotate / brief / act / find-goto）落盘图片不泄 base64
    spec = importlib.util.spec_from_file_location("dsh_ctl_fast", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    som_b64 = som["data_base64"]
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, p, params=None, **kw: (
        {"ok": True, "available": True, "data_base64": som_b64, "marks": som["marks"]}
        if p == "/worldmodel/navmesh/som"
        else {"ok": True, "static_rev": "abc", "prompt_text": "P", "som_frame": {"available": True, "data_base64": som_b64, "marks": som["marks"]}}
    ))
    monkeypatch.setattr(ctl.NavClient, "post", lambda self, p, body=None, **kw: {
        "ok": True, "done_reason": "landmark_arrived",
        "receipt": {"som_frame": {"available": True, "data_base64": som_b64, "marks": som["marks"]}},
    })
    som_p1 = tmp_path / "som1.jpg"
    assert ctl.main(["snap", "--annotate", "--out", str(som_p1)]) == 0
    j1 = json.loads(capsys.readouterr().out)
    assert som_p1.exists() and "data_base64" not in j1 and j1["marks"][0]["mark"] == "#1"

    som_p2 = tmp_path / "som2.jpg"
    assert ctl.main(["brief", "--since-rev", "abc", "--som-out", str(som_p2)]) == 0
    j2 = json.loads(capsys.readouterr().out)
    assert som_p2.exists() and "data_base64" not in j2["som_frame"]

    som_p3 = tmp_path / "som3.jpg"
    assert ctl.main(["act", "goto", "--mark", "#1", "--wait-s", "5", "--som-out", str(som_p3)]) == 0
    j3 = json.loads(capsys.readouterr().out)
    assert som_p3.exists() and "data_base64" not in j3["receipt"]["som_frame"]

    som_p4 = tmp_path / "som4.jpg"
    assert ctl.main(["find-goto", "-a", "mirror", "--wait", "--som-out", str(som_p4)]) == 0
    j4 = json.loads(capsys.readouterr().out)
    assert som_p4.exists() and j4["done_reason"] == "landmark_arrived"


def test_social_follow_companion_loop_hysteresis_facing_reacquire_and_act(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """社交跟随 10 Hz 闭环：空房拒收、社交距离滞回防抖、停驻自动面向、拐角追寻与离屏方向扫视找回、超时丢失与 approach_once。"""
    import importlib.util
    import json
    import math
    import threading
    from types import SimpleNamespace
    from backend.nav_grid import FREE, UNK, GridMeta, NavGrid
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
    from tests import _bootstrap  # noqa: F401
    from neko_anyadance_body.backend.service import BackendService

    clk = [100.0]
    turns: list[float] = []
    moves: list[float] = []
    nav = OnlineNavigator(
        motion_history=lambda: [],
        send_move=lambda f, _ms: moves.append(float(f)),
        send_turn=lambda deg: turns.append(float(deg)),
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(stereo_prewarm=False, loop_closure=False, world_scale=1.0),
        clock=lambda: clk[0],
    )
    nav._reset()
    g = np.full((120, 120), UNK, np.uint8)
    g[5:115, 5:115] = FREE
    ng = NavGrid(g, GridMeta(0.1, (0.0, 0.0), 1.0))
    ng.build(0.25)
    nav.session.ng = ng
    nav.session.last = {"grid": {"observed_free_m2": 100.0}}
    nav.mapper.add_keyframe(0, np.array([[2.0, 0.0, -1.2]], np.float32), np.eye(4, dtype=np.float64))
    pose_xy = [2.0, 2.0]
    pose_th = [0.0]
    nav._est = lambda offset=None: {  # type: ignore[method-assign]
        "state": "localized", "xy": list(pose_xy), "theta": pose_th[0], "sigma_m": 0.1,
    }
    nav._stereo_at = clk[0]
    nav._clearance = (3.0, 3.0, 3.0)
    nav._mem = SimpleNamespace(
        thumb_ids=lambda: frozenset(),
        status=lambda: {"world_id": "wrld_flw", "world_key": "wrld_flw", "session_id": "s_flw"},
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda self: True))

    players_state: dict[str, object] = {
        "in_world_count": 0, "vrchat_log_active": True, "roster": [], "visible": [],
    }
    nav._players_provider = lambda: dict(players_state)

    # 1) 权威空房拒收
    r_empty = nav.follow_player(target="Alice")
    assert r_empty["ok"] is False and r_empty["reason"] == "no_other_players_in_world"

    # 2) 追近（standoff=1.6 m）、舒适区滞回（resume=2.2 m）、停驻自动面向与动态上下文显示
    players_state.update({
        "in_world_count": 1, "roster": ["Alice"],
        "visible": [{"id": "avatar:session:1", "tag": "Alice", "dist_m": 4.0, "bearing_deg": 0.0, "xy_m": [6.0, 2.0]}],
    })
    r_fl = nav.follow_player(target="Alice", stop_dist_m=1.6, resume_dist_m=2.2, max_lost_s=10.0)
    assert r_fl["ok"] is True and r_fl["state"] == "chasing" and r_fl["locked_id"] == "avatar:session:1"
    g_xy = nav.session.goal_xy()
    assert g_xy is not None and abs(g_xy[0] - 4.4) < 0.15 and abs(g_xy[1] - 2.0) < 0.15

    # 走到 (4.35, 2.0)，距 Alice 1.65 m -> 自动进入 holding、停掉 session 并发射 player_reached
    ev0 = nav.event_seq()
    pose_xy[:] = [4.35, 2.0]
    clk[0] = 102.0; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert nav._follow_goal is not None and nav._follow_goal["state"] == "holding"
    assert nav.session.mode == "idle"
    assert any(e["kind"] == "player_reached" for e in nav.wait_events(since=ev0, wait_s=0.0)["events"])
    ctx_fl = nav.spatial_context(refresh_lists=False)
    assert "follow->Alice(holding)" in ctx_fl["dynamic_text"]

    # 玩家小幅挪到 1.95 m（仍 < resume_dist=2.2 m）-> 保持 holding，不抖动追步
    players_state["visible"] = [{"id": "avatar:session:1", "tag": "Alice", "dist_m": 1.95, "bearing_deg": 0.0, "xy_m": [6.3, 2.0]}]
    clk[0] = 102.5; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert nav._follow_goal["state"] == "holding" and nav.session.mode == "idle"

    # 玩家绕到左前方（bearing +45°、仍在舒适区内）-> 原地左转面向玩家（turns > 0，零前进）
    turns.clear(); moves.clear()
    players_state["visible"] = [{"id": "avatar:session:1", "tag": "Alice", "dist_m": 1.6, "bearing_deg": 45.0, "xy_m": [5.48, 3.13]}]
    clk[0] = 103.0; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert nav._follow_goal["state"] == "holding" and nav._last_step["state"] == "follow_facing"
    assert len(turns) == 1 and turns[0] > 0.0 and moves == []

    # 玩家走远到 3.5 m（>= resume_dist 2.2 m）-> 切回 chasing 并发 player_resumed，下发 standoff 目标
    ev1 = nav.event_seq()
    players_state["visible"] = [{"id": "avatar:session:1", "tag": "Alice", "dist_m": 3.5, "bearing_deg": -30.0, "xy_m": [7.85, 2.0]}]
    clk[0] = 104.0; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert nav._follow_goal["state"] == "chasing" and nav.session.mode == "goto"
    assert any(e["kind"] == "player_resumed" for e in nav.wait_events(since=ev1, wait_s=0.0)["events"])

    # 3) 玩家拐弯出视野（最后离屏方向 -30° 右侧）-> 先追最后已知 3D 点，到达后优先向右扫视找回，重见发 player_reacquired，超时发 player_lost
    players_state["visible"] = []
    nav.session.cancel()  # 模拟当前段结束，触发 seeking_last_known 重新朝 last_xy 下发 goto
    clk[0] = 105.0; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert nav._follow_goal["state"] == "seeking_last_known" and nav.session.mode == "goto"

    # 走到最后已知点附近 -> 转入 scanning 且优先向右（scan_dir < 0 -> turns < 0）
    turns.clear()
    pose_xy[:] = [7.4, 2.0]
    clk[0] = 106.0; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert nav._follow_goal["state"] == "scanning" and nav._last_step["state"] == "follow_scanning"
    assert len(turns) == 1 and turns[0] < 0.0

    # 扫视中找到玩家 -> 发射 player_reacquired
    ev2 = nav.event_seq()
    players_state["visible"] = [{"id": "avatar:session:1", "tag": "Alice", "dist_m": 1.5, "bearing_deg": 0.0, "xy_m": [8.9, 2.0]}]
    clk[0] = 106.5; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert nav._follow_goal["state"] == "holding"
    assert any(e["kind"] == "player_reacquired" for e in nav.wait_events(since=ev2, wait_s=0.0)["events"])

    # 再次丢失超过 max_lost_s (10s) -> 发射 player_lost 并清空 _follow_goal
    ev3 = nav.event_seq()
    players_state["visible"] = []
    clk[0] = 117.5; nav._stereo_at = clk[0]
    nav._control_tick(clk[0])
    assert nav._follow_goal is None and nav._last_step["state"] == "player_lost"
    assert any(e["kind"] == "player_lost" for e in nav.wait_events(since=ev3, wait_s=0.0)["events"])

    # 4) approach_once=True + BackendService.navmesh_act("approach_player") 到达即停并带回执
    svc = BackendService.__new__(BackendService)
    svc.navmesh = nav
    svc.vision = SimpleNamespace(snapshot=lambda: {"entities": []})
    svc.world_state = SimpleNamespace(snapshot=lambda: {"entities": []})
    svc.autonomy = SimpleNamespace(snapshot=lambda: {"armed": True, "armed_left_s": 120.0})
    svc.world_model = None
    svc.navmesh_memory = SimpleNamespace()
    players_state["visible"] = [{"id": "avatar:session:1", "tag": "Alice", "dist_m": 1.4, "bearing_deg": 5.0, "xy_m": [8.8, 2.0]}]
    pose_xy[:] = [7.4, 2.0]; pose_th[0] = 0.0

    # 单独跑用例时，首次查询空间状态可能比一拍更久。等真实目标装入后才执行唯一一次控制。
    goal_ready = threading.Event()
    follow_player = nav.follow_player

    def _follow_and_notify(*args, **kwargs):
        result = follow_player(*args, **kwargs)
        goal_ready.set()
        return result

    monkeypatch.setattr(nav, "follow_player", _follow_and_notify)

    def _tick_once_bg() -> None:
        if not goal_ready.wait(timeout=3.0):
            return
        clk[0] = 118.0; nav._stereo_at = clk[0]
        nav._control_tick(clk[0])

    th_ap = threading.Thread(target=_tick_once_bg, daemon=True)
    th_ap.start()
    r_ap = svc.navmesh_act({"action": "approach_player", "player": "Alice", "wait_s": 3.0})
    th_ap.join(timeout=2.0)
    assert r_ap["ok"] is True and r_ap["done_reason"] == "player_approached"
    assert nav._follow_goal is None and "receipt" in r_ap

    # 5) CLI follow 与 act follow 路由校验
    spec = importlib.util.spec_from_file_location("dsh_ctl_flw", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    posted: list[tuple[str, object]] = []
    monkeypatch.setattr(ctl.NavClient, "post", lambda self, p, body=None, **kw: (posted.append((p, body)) or {"ok": True, "mode": "follow_player"}))
    assert ctl.main(["follow", "Alice", "--stop-dist", "1.8"]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert posted[-1][0] == "/worldmodel/navmesh/follow" and posted[-1][1]["target"] == "Alice"
    assert ctl.main(["act", "follow", "--player", "P1", "--wait-s", "0"]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert posted[-1][0] == "/worldmodel/navmesh/act" and posted[-1][1]["action"] == "follow" and posted[-1][1]["player"] == "P1"


def test_mirror_plane_guard_barrier_clipping_clearance_reflection_and_standoff() -> None:
    """镜面防护全链路回归：镜面封墙 + 幻影房回溯抹除 + 独立镜背面保护 + walked 证伪 + 点云裁剪 + 玻璃近距防撞 + 多人房倒影过滤 + 照镜安全退距。"""
    from types import SimpleNamespace
    from tests import _bootstrap  # noqa: F401
    from neko_anyadance_body.backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
    from neko_anyadance_body.backend.nav_online import (
        OnlineNavConfig,
        OnlineNavigator,
        clip_points_behind_mirrors,
        mirror_corridor_clearance,
        mirror_view_coverage,
    )
    from neko_anyadance_body.backend.nav_semantic import IncrementalSemanticMap, SemanticConfig, SemanticEntity
    from neko_anyadance_body.backend.service import BackendService

    # 1) 构造一面位于 x=3.0, y∈[-1.5, +1.5] 的立式镜（从 (0, 0) 朝 +x 观测）
    sm = IncrementalSemanticMap(SemanticConfig(world_scale=1.0), session_id="s_mirror")
    T_obs = np.eye(4, dtype=np.float64)
    T_obs[0, 3], T_obs[1, 3] = 0.0, 0.0
    sm._poses[1] = T_obs
    m_ent = SemanticEntity(
        entity_id="ent_m1",
        label="avatar mirror",
        canonical_family="mirror",
        category="mirror",
        tier="major",
        affordances=["mirror"],
        confidence=0.92,
        center_map_world=[3.0, 0.0, 0.0],
        size_lwh=[3.0, 0.14, 2.2],
        footprint_map_world=[[2.93, -1.5], [3.07, -1.5], [3.07, 1.5], [2.93, 1.5]],
        corners_8_map_world=[
            [2.93, -1.5, -1.1], [3.07, -1.5, -1.1], [3.07, 1.5, -1.1], [2.93, 1.5, -1.1],
            [2.93, -1.5, 1.1], [3.07, -1.5, 1.1], [3.07, 1.5, 1.1], [2.93, 1.5, 1.1],
        ],
        navigable=True,
        blocks_nav=False,
        is_overhead=False,
        min_height_m=-1.1,
        hazard_level="none",
        fit_mode="wall_plane",
        kf_ids=[1],
        best_kf_id=1,
        best_obs_id="obs_m1",
        obs_ids=["obs_m1"],
        last_seen_t=1.0,
    )
    sm._entities["ent_m1"] = m_ent
    mirrors = sm.mirror_planes()
    assert len(mirrors) == 1
    m0 = mirrors[0]
    assert abs(m0["length_m"] - 3.0) < 0.05
    assert m0["normal_xy"][0] < -0.95  # 法向朝观测者所在的 -x 侧
    assert sm.mirror_fingerprint() != ()
    assert sm.hazard_fingerprint() == ()  # 不破坏纯硬危险指纹契约

    # 2) stamp_mirror_barriers：封墙 OCC + 回溯抹除镜后幻影 FREE -> UNK；保留镜前 FREE
    def _make_open_grid() -> NavGrid:
        arr = np.full((120, 140), FREE, dtype=np.uint8)
        return NavGrid(arr, GridMeta(0.10, (-1.0, -6.0), 1.0))

    g1 = _make_open_grid()
    front_walk = [np.array([[0.0, 0.0], [2.0, 0.0]], dtype=np.float64)]
    res1 = sm.stamp_mirror_barriers(g1, walked=front_walk)
    assert res1["mirrors"] == 1 and res1["wall_cells"] > 10 and res1["erased_cells"] > 50
    assert g1.grid[g1.to_cell((3.0, 0.0))] == OCC
    assert g1.grid[g1.to_cell((4.8, 0.0))] == UNK      # 镜后幻影房被回溯清空
    assert g1.grid[g1.to_cell((1.5, 0.0))] == FREE     # 镜前真实房间完整保留

    # 2b) 独立立式镜若已有真实关键帧到过背面：保留镜面 OCC 墙，绝不抹除背面真实房间
    g2 = _make_open_grid()
    res2 = sm.stamp_mirror_barriers(g2, walked=front_walk, kf_xy_world=[(5.0, 0.0)])
    assert res2["wall_cells"] > 10 and res2["erased_cells"] == 0
    assert g2.grid[g2.to_cell((3.0, 0.0))] == OCC
    assert g2.grid[g2.to_cell((5.0, 0.0))] == FREE

    # 2c) 仅贴近镜前站立（未穿镜）不撤销防护；真实走穿镜面线段则永久证伪撤销
    g_near = _make_open_grid()
    res_near = sm.stamp_mirror_barriers(g_near, walked=[np.array([[1.0, 0.0], [2.75, 0.0]], dtype=np.float64)])
    assert res_near["cleared"] == 0 and len(sm.mirror_planes()) == 1
    g_cross = _make_open_grid()
    res_cross = sm.stamp_mirror_barriers(g_cross, walked=[np.array([[2.0, 0.0], [4.0, 0.0]], dtype=np.float64)])
    assert res_cross["cleared"] >= 1 and sm.mirror_planes() == []
    # 恢复镜面供后续阶段测试
    sm._mirror_cleared_obs.clear()
    mirrors = sm.mirror_planes()
    assert len(mirrors) == 1

    # 3) clip_points_behind_mirrors：裁剪镜后虚像，保留镜前实物、镜框玻璃点与镜旁真实墙面
    pts_test = np.array([
        [1.5, 0.0, -0.5],   # 镜前实物 -> 保留
        [3.0, 0.0, 0.0],    # 镜框平面点 -> 保留
        [4.5, 0.2, -1.0],   # 镜后反射地面 -> 裁剪
        [5.5, -0.3, 0.1],   # 镜后反射人像 -> 裁剪
        [4.5, 2.5, 0.0],    # 镜旁（y=2.5 超过 1.5）真实墙面 -> 保留
    ], dtype=np.float32)
    pts_clean, n_clip = clip_points_behind_mirrors(
        pts_test, (0.0, 0.0), np.eye(3, dtype=np.float32), scale=1.0, mirrors=mirrors,
    )
    assert n_clip == 2 and len(pts_clean) == 3
    assert np.allclose(pts_clean[:, 0], [1.5, 3.0, 4.5]) and np.allclose(pts_clean[:, 1], [0.0, 0.0, 2.5])

    # 3b) 高位洗手台镜（z_lo > 0.25）：仅裁剪镜面高度内的反射，保留镜子下方台面
    high_mirror = [{**m0, "z_range": [0.40, 1.30]}]
    pts_vanity = np.array([
        [4.0, 0.0, -0.4],   # 镜下方台面 -> 保留
        [4.0, 0.0, 0.9],    # 穿透镜面高度 -> 裁剪
    ], dtype=np.float32)
    pts_vc, n_vc = clip_points_behind_mirrors(
        pts_vanity, (0.0, 0.0), np.eye(3, dtype=np.float32), scale=1.0, mirrors=high_mirror,
    )
    assert n_vc == 1 and len(pts_vc) == 1 and abs(float(pts_vc[0, 2]) + 0.4) < 1e-4

    # 4) 近距玻璃防撞 + 满屏照镜 ORB 抑制 + _apply_live_mirror_guard
    dc, dl, dr = mirror_corridor_clearance((2.1, 0.0), 0.0, mirrors, center_half_w_m=0.35)
    assert abs(dc - 0.90) < 0.06 and abs(dl - 0.90) < 0.08 and abs(dr - 0.90) < 0.08
    cov_face, d_face = mirror_view_coverage((2.1, 0.0), 0.0, mirrors)
    cov_away, _ = mirror_view_coverage((2.1, 0.0), math.pi, mirrors)
    assert cov_face >= 0.45 and d_face is not None and d_face < 1.0 and cov_away == 0.0

    nav = OnlineNavigator(
        motion_history=lambda: [],
        send_move=lambda f, ms: None,
        send_turn=lambda d: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(world_scale=1.0),
    )
    nav._mirror_planes_snap = tuple(mirrors)
    T_near = np.eye(4, dtype=np.float64)
    T_near[0, 3], T_near[1, 3] = 2.1, 0.0
    pts_eff, m_clr, suppress_orb = nav._apply_live_mirror_guard(
        np.array([[3.2, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float32),
        T_near, np.eye(3, dtype=np.float32), stop_hw=0.35, scale=1.0,
    )
    assert len(pts_eff) == 1 and m_clr is not None and abs(m_clr[0] - 0.90) < 0.06 and suppress_orb is True
    assert nav.status()["mirror_guard"]["active_mirrors"] == 1
    assert nav.status()["mirror_guard"]["points_clipped"] == 1

    # 5) 多人房倒影过滤：镜前真人保留，镜后 3D 倒影与已裁剪 2D 框倒影全部剔除
    nav._pose = np.eye(4, dtype=np.float64)
    nav._pose_at = nav._clock()
    nav._stereo_pts_snap = (nav._clock(), np.zeros((0, 3), dtype=np.float32), (320.0, 320.0, 240.0, 640, 480))
    svc = BackendService.__new__(BackendService)
    svc.navmesh = nav
    world_ents = [
        {"id": "vrchat:player:alice", "label": "Alice", "attributes": {"display_name": "Alice"}},
        # 真人 Alice 站在镜前 x=1.6
        {"id": "avatar:session:real", "label": "person", "visible": True, "confidence": 0.90,
         "age_ms": 100.0, "bbox": [0.10, 0.25, 0.25, 0.85], "attributes": {"display_name": "RealAlice"}},
        # 镜中 3D 倒影落在镜后 x=4.8
        {"id": "avatar:session:refl3d", "label": "person", "visible": True, "confidence": 0.90,
         "age_ms": 100.0, "bbox": [0.42, 0.25, 0.58, 0.85], "attributes": {"display_name": "Refl3D"}},
        # 镜中倒影因点云被裁剪回落到 bbox_angle，框中心落在镜面 3D 投影内
        {"id": "avatar:session:refl2d", "label": "person", "visible": True, "confidence": 0.90,
         "age_ms": 100.0, "bbox": [0.44, 0.30, 0.56, 0.80], "attributes": {"display_name": "Refl2D"}},
    ]
    svc.vision = SimpleNamespace(snapshot=lambda: {"entities": world_ents})
    svc.world_state = SimpleNamespace(snapshot=lambda: {"entities": world_ents})

    def _fake_est_bbox(bx):
        cx_b = 0.5 * (bx[0] + bx[2])
        if cx_b < 0.30:
            return {"dist_m": 1.6, "dir": "front-left", "bearing_deg": 25.0, "xy_m": [1.5, 0.6], "range_source": "stereo_3d"}
        if abs(bx[0] - 0.42) < 0.01:
            return {"dist_m": 4.8, "dir": "front", "bearing_deg": 0.0, "xy_m": [4.8, 0.1], "range_source": "stereo_3d"}
        return {"dist_m": None, "dir": "front", "bearing_deg": 0.0, "xy_m": None, "range_source": "bbox_angle"}

    nav.estimate_bbox_world = _fake_est_bbox  # type: ignore[method-assign]
    pctx = svc._collect_players_context()
    assert [p["tag"] for p in pctx["visible"]] == ["RealAlice"]
    assert pctx.get("reflections_filtered") == 2
    # _visible_person_bboxes_norm 同样只保留镜前真人框，不因镜内倒影误遮罩镜子本体
    mask_boxes = svc._visible_person_bboxes_norm()
    assert len(mask_boxes) == 1 and abs(mask_boxes[0][0] - 0.10) < 1e-4

    # 6) _pick_landmark_goal 照镜安全站位：主视点太近（0.8 m）时自动沿前向法向退至 >= 1.85 m
    g_stand = _make_open_grid()
    g_stand.grid[g_stand.to_cell((3.0, 0.0))] = OCC
    g_stand.build(radius_m=0.30, walked=[np.array([[0.0, 0.0], [2.5, 0.0]], dtype=np.float64)])
    close_vp = {
        "entity_id": "ent_m1",
        "label": "avatar mirror",
        "category": "mirror",
        "best_kf_id": 1,
        "view_xy_world": [2.2, 0.0],  # 仅距镜面 0.8 m，过近
        "view_yaw_deg": 0.0,
        "entity_xy_world": [3.0, 0.0],
        "navigable": True,
        "blocks_nav": False,
    }
    chosen_vp, (gx, gy), _sd = nav._pick_landmark_goal(sm, close_vp, g_stand, (0.5, 0.0))
    assert math.hypot(gx - 3.0, gy - 0.0) >= 1.85 and gx < 1.2
    assert abs(chosen_vp["view_xy_world"][0] - gx) < 0.02


def test_backend_vrchat_log_watcher_solo_gate_both_images_and_thin_shell(tmp_path: Path, monkeypatch, capsys) -> None:
    """后端内置 VRChatLogWatcher 单人房门控/多人增删/切房/文件轮转 + brief(both) + CLI 状态透出 + 薄外壳代理回归。"""
    import base64
    import importlib.util
    import json
    import os
    import time
    from types import SimpleNamespace
    from tests import _bootstrap  # noqa: F401
    from neko_anyadance_body.backend.client import BackendClient, RemoteNavmesh
    from neko_anyadance_body.backend.nav_online import OnlineNavConfig, OnlineNavigator
    from neko_anyadance_body.backend.service import BackendService
    from neko_anyadance_body.backend.vrchat_log import VRChatLogWatcher
    from neko_anyadance_body.backend.world_state import WorldStateStore

    # 1) 后端内置 VRChatLogWatcher：首扫单人房 -> 权威门控 YOLO 幽灵 av_7 & follow 拒收
    log_dir = tmp_path / "vrc_logs"
    log_dir.mkdir()
    log1 = log_dir / "output_log_2026-12-20_01-00-00.txt"
    log1.write_text(
        "\n".join([
            "2026.12.20 01:00:01 Debug      -  [Behaviour] Joining wrld_aaaaaaaa-1111:12345~private",
            "2026.12.20 01:00:01 Debug      -  [Behaviour] Entering Room: Spring and you",
            "2026.12.20 01:00:02 Debug      -  [Behaviour] OnPlayerJoined HostMe (usr_local-0001)",
            '2026.12.20 01:00:03 Debug      -  [Behaviour] Initialized PlayerAPI "HostMe" is local',
        ]) + "\n",
        encoding="utf-8",
    )
    ws = WorldStateStore()
    watcher = VRChatLogWatcher(ws, log_dir=log_dir, poll_interval_s=0.1)
    st0 = watcher.poll_once()
    assert st0["active"] is True
    assert st0["world_id"] == "wrld_aaaaaaaa-1111"
    assert st0["room_name"] == "Spring and you"
    assert st0["local_player"] == "HostMe"
    assert st0["other_players_count"] == 0

    nav = OnlineNavigator(
        motion_history=lambda: [],
        send_move=lambda f, ms: None,
        send_turn=lambda d: None,
        stop_motion=lambda: None,
        drive_block_reason=lambda: None,
        cfg=OnlineNavConfig(world_scale=1.0),
    )
    monkeypatch.setattr(OnlineNavigator, "running", property(lambda _s: True))
    svc = BackendService.__new__(BackendService)
    svc.navmesh = nav
    svc.world_state = ws
    svc.vrchat_log = watcher
    # 注入一个单人房 YOLO 误检幽灵 av_7，验证被 vrchat_log 单人房门控彻底挡住
    ws.ingest(entities=[{
        "id": "avatar:session:7",
        "label": "person",
        "confidence": 0.85,
        "bbox": [0.35, 0.20, 0.55, 0.85],
        "source": ["yolo"],
        "ttl_s": 30.0,
    }], source="yolo")
    svc.vision = SimpleNamespace(snapshot=ws.snapshot)
    nav._players_provider = svc._collect_players_context

    p_solo = svc._collect_players_context()
    assert p_solo["vrchat_log_active"] is True
    assert p_solo["in_world_count"] == 0
    assert p_solo["visible"] == []  # 单人房幽灵 av_7 被权威屏蔽
    assert p_solo["vrchat_world_id"] == "wrld_aaaaaaaa-1111"
    fl_refuse = nav.follow_player()
    assert fl_refuse["ok"] is False and fl_refuse["reason"] == "no_other_players_in_world"

    # 2) 好友进房 -> 放行名单与视觉；好友离房 -> 恢复单人房门控；切房 + 日志轮转
    with log1.open("a", encoding="utf-8") as f:
        f.write("2026.12.20 01:02:00 Debug      -  [Behaviour] OnPlayerJoined Alice (usr_alice-0002)\n")
    st1 = watcher.poll_once()
    assert st1["other_players_count"] == 1 and st1["other_players"] == ["Alice"]
    p_multi = svc._collect_players_context()
    assert p_multi["in_world_count"] == 1 and p_multi["roster"] == ["Alice"]
    assert len(p_multi["visible"]) == 1  # 多人房正常放行视觉人物

    with log1.open("a", encoding="utf-8") as f:
        f.write("2026.12.20 01:03:00 Debug      -  [Behaviour] OnPlayerLeft Alice (usr_alice-0002)\n")
    st2 = watcher.poll_once()
    assert st2["other_players_count"] == 0
    assert svc._collect_players_context()["visible"] == []

    # 新日志文件轮转（VRChat 重启）
    log2 = log_dir / "output_log_2026-12-20_02-00-00.txt"
    log2.write_text(
        "2026.12.20 02:00:01 Debug      -  [Behaviour] Joining wrld_bbbbbbbb-2222:999\n"
        "2026.12.20 02:00:01 Debug      -  [Behaviour] Entering Room: Mirror Lounge\n",
        encoding="utf-8",
    )
    t_future = time.time() + 10.0
    os.utime(log2, (t_future, t_future))
    st3 = watcher.poll_once()
    assert st3["log_file"] == log2.name and st3["world_id"] == "wrld_bbbbbbbb-2222" and st3["room_name"] == "Mirror Lounge"

    # 3) navmesh_status 暴露 vrchat_log + navmesh_brief(with_image="both") 同时返回 som_frame 与 overview
    ns = svc.navmesh_status()
    assert ns["vrchat_log"]["active"] is True and ns["vrchat_log"]["world_id"] == "wrld_bbbbbbbb-2222"
    svc.autonomy = SimpleNamespace(snapshot=lambda: {"armed": True, "armed_left_s": 100.0})
    svc.world_model = None
    svc.navmesh_memory = SimpleNamespace()
    monkeypatch.setattr(svc, "navmesh_som_frame", lambda **kw: {"available": True, "jpeg_base64": base64.b64encode(b"fakejpg").decode("ascii"), "marks": []})
    monkeypatch.setattr(nav, "grid_view", lambda **kw: {"available": True, "png_base64": base64.b64encode(b"fakepng").decode("ascii")})
    br_both = svc.navmesh_brief(with_image="both")
    assert br_both["som_frame"]["available"] is True and br_both["overview"]["available"] is True

    # 4) dsh_nav_ctl.py _compact_status 透出 mirror_guard/follow_goal/vrchat_log & --som-out + --ov-out 走 both
    spec = importlib.util.spec_from_file_location("dsh_ctl_vl", Path("research/tools/dsh_nav_ctl.py"))
    assert spec and spec.loader
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    comp = ctl._compact_status({
        "running": True,
        "mode": "idle",
        "mirror_guard": {"active_mirrors": 1, "points_clipped": 42},
        "follow_goal": {"state": "holding", "tag": "Alice"},
        "vrchat_log": {"active": True, "other_players_count": 1},
    })
    assert comp["mirror_guard"]["active_mirrors"] == 1
    assert comp["follow_goal"]["state"] == "holding"
    assert comp["vrchat_log"]["active"] is True
    got_calls: list[tuple[str, object]] = []
    monkeypatch.setattr(ctl.NavClient, "get", lambda self, p, params=None, **kw: (got_calls.append((p, params)) or {"ok": True}))
    assert ctl.main(["brief", "--som-out", str(tmp_path / "a.jpg"), "--ov-out", str(tmp_path / "b.png")]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert got_calls[-1][0] == "/worldmodel/navmesh/brief" and got_calls[-1][1]["with_image"] == "both"

    # 5) RemoteNavmesh 并发 HTTP 转发代理
    bc = BackendClient({}, tmp_path, state_dir=tmp_path)
    assert isinstance(bc.navmesh, RemoteNavmesh)
    reqs: list[tuple[str, str, object, bool]] = []
    monkeypatch.setattr(
        bc, "request",
        lambda m, p, payload=None, *, timeout_s=3.0, concurrent=False: (
            reqs.append((m, p, payload, concurrent)) or {"ok": True}
        ),
    )
    assert bc.navmesh.brief(with_image="som", query="mirror")["ok"] is True
    assert reqs[-1][0] == "GET" and "with_image=som" in reqs[-1][1] and reqs[-1][3] is True
    assert bc.navmesh.act({"action": "follow", "player": "Alice", "wait_s": 5.0})["ok"] is True
    assert reqs[-1][0] == "POST" and reqs[-1][1] == "/worldmodel/navmesh/act" and reqs[-1][3] is True

    # 6) apply_near_depth_dimming 保留近墙封闭镜面空洞亮度 + VLM 无边框镜面提示 + brief.with_image 回显
    from neko_anyadance_body.backend.nav_obb import PinholeIntrinsics
    from neko_anyadance_body.backend.nav_semantic_vlm import apply_near_depth_dimming, build_semantic_system_prompt

    assert br_both["with_image"] == "both"
    prompt_txt = build_semantic_system_prompt()
    assert "frameless" in prompt_txt.lower() and 'category="mirror"' in prompt_txt

    # 构造 200x200 图像：四周边界有远景留空，中间有一圈 2.0 m 近墙围住一个 6.0 m 镜面空洞
    intr_d = PinholeIntrinsics(fx=100.0, fy=100.0, cx=100.0, cy=100.0, width=200, height=200)
    rgb_d = np.full((200, 200, 3), 200, dtype=np.uint8)
    wall_pts: list[list[float]] = []
    # 近墙环带：u∈[40..160], v∈[40..160] 去掉中心镜洞 u∈[78..122], v∈[78..122]
    for vv in range(40, 161, 4):
        for uu in range(40, 161, 4):
            if 78 <= uu <= 122 and 78 <= vv <= 122:
                continue
            y_c = -(uu - 100.0) / 100.0 * 2.0
            z_c = -(vv - 100.0) / 100.0 * 2.0
            wall_pts.append([2.0, y_c, z_c])
    dimmed = apply_near_depth_dimming(
        rgb_d, np.asarray(wall_pts, dtype=np.float32), intr_d, world_scale=1.0, max_range_world_m=3.775,
    )
    # 封闭镜面中心（100, 100）不被压暗，图像外角远景（5, 5）正常柔和压暗
    assert int(dimmed[100, 100, 0]) >= 195
    assert int(dimmed[5, 5, 0]) <= 140
