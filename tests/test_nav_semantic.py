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


def _pose(x: float = 0.0, y: float = 0.0, z: float = 0.0, yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    # pitch_up > 0 令相机 +x 抬向 +z（绕 -y）
    Ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry
    T[:3, 3] = [x, y, z]
    return T


def _make_scene_pts(
    rng: np.random.Generator,
    *,
    floor_z: float = -1.26,
    box_xyz: tuple[float, float, float, float, float, float] | None = (2.0, 2.4, -0.25, 0.25, -1.0, -0.4),
    n_floor: int = 8000,
    n_wall: int = 8000,
    wall_x: float = 3.6,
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
        world_scale=1.0, min_points_for_vlm=2000,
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
    pts_b = _make_scene_pts(rng, box_xyz=bottle_box, wall_x=3.8)
    b_pts = np.column_stack([rng.uniform(1.6, 1.8, 100), rng.uniform(-0.1, 0.1, 100), rng.uniform(-0.7, -0.45, 100)]).astype(np.float32)
    tk_b = sm2.try_reserve_keyframe(100, pts_b, _pose(0.0, 0.0, yaw_deg=90.0), now_s=50.0, skip_novelty_gate=True)
    assert tk_b is not None
    sm2.commit_vlm_result(tk_b, [{"label": "green bottle", "category": "prop", "bbox_2d": _bbox_for_pts(b_pts, intr)}], pts_b, intr, now_s=51.0)
    assert len(sm2.query_landmark("green bottle")) == 1

    pts_empty = _make_scene_pts(rng, box_xyz=None, wall_x=3.8)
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
    # 默认 hazard_min_kfs=2：单帧未证实的蓝池不刷入 NavGrid，显式 min_kfs=1 时才刷
    assert sm2.stamp_hard_hazards(grid, into_grid=True) == 0
    stamped = sm2.stamp_hard_hazards(grid, into_grid=True, min_kfs=1)
    assert stamped > 0
    # 蓝池对应位置（y < 0, x > 0）应有 OCC / PIT；草坪对应位置（y < 0, x < 0）保持 FREE
    pool_ents = sm2.query_landmark("pool")
    grass_ents = sm2.query_landmark("grass")
    assert pool_ents and pool_ents[0]["blocks_nav"] is True
    assert grass_ents and grass_ents[0]["blocks_nav"] is False


def test_semantic_vlm_worker_config_and_online_navigator_wiring(tmp_path: Path) -> None:
    from dataclasses import fields
    import time
    import config as plugin_cfg
    from backend.nav_online import OnlineNavConfig, OnlineNavigator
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
    from backend.nav_online import local_clearance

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

