# -*- coding: utf-8 -*-
"""Batch 4 语义 OBB 几何（``backend/nav_obb.py``）与 VLM 工作线程（``backend/nav_semantic_vlm.py``）单元测试。"""
from __future__ import annotations

from dataclasses import dataclass
from email.message import Message
import inspect
import io
import math
from pathlib import Path
import sys
import threading
import time
import urllib.error

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.nav_obb import (
    PinholeIntrinsics,
    _box_corners_from_rect,
    _clip_box_near_plane,
    _lvl_to_map_points,
    _project_lvl_points_to_image,
    classify_hazard_level,
    depitch_points,
    extract_frame_obbs,
    extract_obb_3d_for_frame,
    merge_map_obbs,
)
import backend.nav_semantic_vlm as nav_vlm
from backend.nav_semantic_vlm import (
    SemanticVlmWorker,
    VlmAbortedError,
    apply_near_depth_dimming,
    build_semantic_system_prompt,
    query_cloud_vlm_landmarks,
)


def _intr() -> PinholeIntrinsics:
    return PinholeIntrinsics(width=1080, height=606, fx=303.75, fy=303.75, cx=540.0, cy=303.0)


def _make_floor(rng: np.random.Generator, z_val: float = -1.26, n: int = 800, r_max: float = 3.5) -> np.ndarray:
    return np.column_stack(
        [
            rng.uniform(0.8, r_max, n),
            rng.uniform(-1.6, 1.6, n),
            np.full(n, z_val) + rng.normal(0.0, 0.01, n),
        ]
    ).astype(np.float32)


def _bbox_norm(pts_lvl: np.ndarray, intr: PinholeIntrinsics, pad_n: float = 0.0) -> list[float]:
    uv, ok = _project_lvl_points_to_image(pts_lvl, intr)
    assert np.any(ok)
    u = uv[ok, 0] / intr.width * 1000.0
    v = uv[ok, 1] / intr.height * 1000.0
    return [
        float(u.min()) - pad_n,
        float(v.min()) - pad_n,
        float(u.max()) + pad_n,
        float(v.max()) + pad_n,
    ]


def _mk_map_obs(
    kf: int,
    label: str,
    cx: float,
    cy: float,
    *,
    category: str = "furniture",
    fit_mode: str = "solid_obb",
    lx: float = 0.40,
    ly: float = 0.30,
    z0: float = -1.26,
    z1: float = -0.76,
    q: float = 1.0,
    obs_id: str | None = None,
) -> dict:
    rect = np.array(
        [
            [cx - 0.5 * lx, cy - 0.5 * ly],
            [cx + 0.5 * lx, cy - 0.5 * ly],
            [cx + 0.5 * lx, cy + 0.5 * ly],
            [cx - 0.5 * lx, cy + 0.5 * ly],
        ],
        dtype=np.float64,
    )
    c8, fp4, ctr, lwh, _ = _box_corners_from_rect(rect, z0, z1)
    d = {
        "kf_id": kf,
        "label": label,
        "category": category,
        "fit_mode": fit_mode,
        "size_lwh": lwh,
        "coverage": 0.6,
        "quality_score": q,
        "center_map_world": list(ctr),
        "footprint_map_world": fp4,
        "corners_8_map_world": c8,
        "_pts_map": np.asarray(c8, dtype=np.float32),
    }
    if obs_id is not None:
        d["obs_id"] = obs_id
    return d


@dataclass(frozen=True)
class _FakeTicket:
    session_id: str
    kf_id: int
    reserved_t: float = 0.0


class _FakeCfg:
    world_scale: float = 0.755
    max_range_world_m: float = 3.775


class _FakeSemanticMap:
    def __init__(self, session_id: str = "s1") -> None:
        self._session_id = session_id
        self.cfg = _FakeCfg()
        self.released: list[_FakeTicket] = []
        self.committed: list[_FakeTicket] = []
        self.lock = threading.Lock()

    def release_ticket(self, ticket: _FakeTicket) -> None:
        with self.lock:
            self.released.append(ticket)

    def commit_vlm_result(self, ticket: _FakeTicket, lms, pts, intr) -> dict:
        with self.lock:
            self.committed.append(ticket)
        return {"accepted": True, "added": len(lms)}


def _wait_until(pred, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.01)
    assert pred(), "condition timed out"


# ---------------------------------------------------------------------------
# SM-1: classify_hazard_level & merge_map_obbs hard_hazard_kf_ids
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label",
    [
        "water bottle",
        "water bottles",
        "water glass",
        "water dispenser",
        "glass of water",
        "bottled water",
        "pool table",
        "pool cue",
        "pool balls",
        "lava lamp",
        "cliff poster",
        "cliff painting",
        "pond painting",
        "framed pond photo",
        "barrier tape",
        "drop cloth",
        "drop ceiling",
        "pit bull",
        "rain drop",
        "water drop",
        "water drops",
        "eye drop",
        "backdrop",
        "back drop",
        "glass bottle",
        "glass cup",
        "glass table",
        "rocking chair",
        "fountain pen",
        "cliff warning sign",
    ],
)
def test_sm1_compound_exclusions_not_hard(label: str) -> None:
    for cat in ("", "prop", "furniture", "decor", "hazard_zone", "barrier", "structure"):
        lvl, blk = classify_hazard_level(label, cat)
        assert lvl != "hard", f"{label!r} ({cat!r}) unexpectedly hard"
        assert blk is False, f"{label!r} ({cat!r}) unexpectedly blocks_nav"


@pytest.mark.parametrize("cat", ["prop", "decoration", "decor", "wall_art"])
@pytest.mark.parametrize("label", ["water", "pool", "cliff", "lava", "pond", "barrier", "void", "pit"])
def test_sm1_non_hazard_categories_not_hard(label: str, cat: str) -> None:
    lvl, blk = classify_hazard_level(label, cat)
    assert (lvl, blk) == ("none", False)


@pytest.mark.parametrize(
    "label,cat",
    [
        ("water", "hazard_zone"),
        ("deep water", "hazard_zone"),
        ("pool", "hazard_zone"),
        ("swimming pool", "hazard_zone"),
        ("glowing blue pool", "hazard_zone"),
        ("pond", "hazard_zone"),
        ("cliff", "hazard_zone"),
        ("cliff edge", "hazard_zone"),
        ("lava", "hazard_zone"),
        ("void", "hazard_zone"),
        ("pit", "hazard_zone"),
        ("ravine", "hazard_zone"),
        ("chasm", "hazard_zone"),
        ("glass barrier", "barrier"),
        ("glass barrier", "structure"),
        ("glass barrier", "hazard_zone"),
        ("rock barrier", "structure"),
        ("barrier", "barrier"),
        ("abyss", "hazard_zone"),
        ("drop-off", "hazard_zone"),
        ("drop-off", "structure"),
        ("rocky terrain", "hazard_zone"),
    ],
)
def test_sm1_genuine_hard_hazards_preserved(label: str, cat: str) -> None:
    assert classify_hazard_level(label, cat) == ("hard", True)


def test_sm1_merge_map_obbs_tracks_hard_hazard_kfs_and_obs_count() -> None:
    # 1 帧硬危险 + 2 帧良性（同 hazard_zone 类别且 3D 高度重合）
    obs = [
        _mk_map_obs(1, "glowing blue pool", 0.0, 0.0, category="hazard_zone", obs_id="o1"),
        _mk_map_obs(2, "dark floor mat", 0.02, 0.0, category="hazard_zone", obs_id="o2"),
        _mk_map_obs(3, "dark floor mat", -0.02, 0.0, category="hazard_zone", obs_id="o3"),
    ]
    merged = merge_map_obbs(obs)
    assert len(merged) == 1
    m = merged[0]
    assert m["kf_ids"] == [1, 2, 3]
    # 仅 kf=1 为硬危险观测（避免单帧传染伪装成 3 帧硬危险）
    assert m["hard_hazard_kf_ids"] == [1]
    assert m["hard_hazard_obs_count"] == 1
    # 保留 backward-compat 字段供 nav_semantic.py 使用
    assert m["blocks_nav"] is True
    assert m["hazard_level"] == "hard"

    # 同帧 2 条硬危险观测 + 另一帧 1 条 → hard_hazard_kf_ids 去重排序，obs_count=3
    obs2 = [
        _mk_map_obs(5, "water", 0.0, 0.0, category="hazard_zone", obs_id="a1"),
        _mk_map_obs(5, "deep water", 0.0, 0.0, category="hazard_zone", obs_id="a2"),
        _mk_map_obs(2, "water pool", 0.01, 0.0, category="hazard_zone", obs_id="a3"),
    ]
    m2 = merge_map_obbs(obs2)[0]
    assert m2["hard_hazard_kf_ids"] == [2, 5]
    assert m2["hard_hazard_obs_count"] == 3


# ---------------------------------------------------------------------------
# SM-4: merge_map_obbs fixed 0.65 m drift cap & co_exclude
# ---------------------------------------------------------------------------


def test_sm4_drift_threshold_fixed_at_065_and_tightened_gates() -> None:
    sig = inspect.signature(merge_map_obbs)
    assert sig.parameters["drift_thr_m"].default == pytest.approx(0.65)

    # 即使 min_dkf=500，相距 1.2m 的小凳子（旧逻辑会放到 2.05m 误并）也不再合并
    far = [
        _mk_map_obs(0, "wooden stool", 0.0, 0.0, lx=0.40, ly=0.30, obs_id="s1"),
        _mk_map_obs(500, "wooden stool", 1.20, 0.0, lx=0.40, ly=0.30, obs_id="s2"),
    ]
    assert len(merge_map_obbs(far)) == 2
    # 显式调大 drift_thr_m 可合并（保留回环残差调参能力）
    assert len(merge_map_obbs(far, drift_thr_m=1.30)) == 1

    # 在 drift 分支边界（gap_xy > 0.55，cdist <= 0.65）：0.06m 宽小块，cdist=0.62 -> gap=0.56 > 0.55
    near_ok = [
        _mk_map_obs(0, "small lamp", 0.0, 0.0, lx=0.06, ly=0.06, z0=0.0, z1=0.20, obs_id="l1"),
        _mk_map_obs(300, "small lamp", 0.62, 0.0, lx=0.06, ly=0.06, z0=0.0, z1=0.20, obs_id="l2"),
    ]
    assert len(merge_map_obbs(near_ok)) == 1

    # cdist=0.68 > 0.65 → 不合并
    near_over = [
        _mk_map_obs(0, "small lamp", 0.0, 0.0, lx=0.06, ly=0.06, z0=0.0, z1=0.20, obs_id="l1"),
        _mk_map_obs(300, "small lamp", 0.68, 0.0, lx=0.06, ly=0.06, z0=0.0, z1=0.20, obs_id="l2"),
    ]
    assert len(merge_map_obbs(near_over)) == 2

    # dz = 0.34 > 0.30 → 收紧后的漂移门拒绝合并
    bad_dz = [
        _mk_map_obs(0, "small lamp", 0.0, 0.0, lx=0.06, ly=0.06, z0=0.0, z1=0.20, obs_id="l1"),
        _mk_map_obs(300, "small lamp", 0.62, 0.0, lx=0.06, ly=0.06, z0=0.34, z1=0.54, obs_id="l2"),
    ]
    assert len(merge_map_obbs(bad_dz)) == 2

    # size_ratio = 2.0 > 1.75 → 漂移门拒绝合并（使用 drift_thr_m=0.95 避开 gap_xy <= 0.55）
    bad_ratio = [
        _mk_map_obs(0, "small lamp", 0.0, 0.0, lx=0.10, ly=0.10, obs_id="r1"),
        _mk_map_obs(300, "small lamp", 0.85, 0.0, lx=0.20, ly=0.10, obs_id="r2"),
    ]
    assert len(merge_map_obbs(bad_ratio, drift_thr_m=0.95)) == 2

    # 异 fit_mode（solid_obb vs wall_plane）不走漂移合并
    diff_mode = [
        _mk_map_obs(0, "canvas", 0.0, 0.0, category="decor", fit_mode="solid_obb", lx=0.06, ly=0.06, obs_id="p1"),
        _mk_map_obs(300, "framed painting", 0.62, 0.0, category="decor", fit_mode="wall_plane", lx=0.06, ly=0.06, obs_id="p2"),
    ]
    assert len(merge_map_obbs(diff_mode)) == 2


def test_sm4_co_exclude_blocks_merge_and_propagates_across_clusters() -> None:
    # 两个不同关键帧（模拟 Top-K 淘汰共现帧后 kf_set 变为 disjoint）的相邻凳子，默认会合并
    a = _mk_map_obs(1, "wooden stool", 0.0, 0.0, obs_id="obs_b")
    b = _mk_map_obs(20, "wooden stool", 0.30, 0.0, obs_id="obs_a")
    assert len(merge_map_obbs([a, b])) == 1

    # 传入 canonical (min, max) 互斥对（set 与 frozenset 均支持）→ 禁止合并
    excl = {("obs_a", "obs_b")}
    assert len(merge_map_obbs([a, b], co_exclude=excl)) == 2
    assert len(merge_map_obbs([a, b], co_exclude=frozenset(excl))) == 2

    # 传递性：obs_c 与 obs_a 先合并，仍携带 obs_a，不得再与 obs_b 合并
    c = _mk_map_obs(21, "wooden stool", 0.25, 0.0, obs_id="obs_c")
    res = merge_map_obbs([a, b, c], co_exclude=excl)
    assert len(res) == 2
    oid_groups = [set(m["obs_ids"]) for m in res]
    assert {"obs_b"} in oid_groups and {"obs_a", "obs_c"} in oid_groups


# ---------------------------------------------------------------------------
# SM-6: claimed_depth (prop on table, prop between legs, near-plane clipping)
# ---------------------------------------------------------------------------


def test_sm6_prop_on_table_and_under_table_survive_claimed_depth() -> None:
    rng = np.random.default_rng(42)
    intr = _intr()
    floor = _make_floor(rng, z_val=-1.26, n=4000, r_max=3.6)

    # 大桌子：桌面 z=-0.46，x in [1.7, 2.7], y in [-0.6, 0.6] + 四条细腿
    top = np.column_stack(
        [
            rng.uniform(1.7, 2.7, 1400),
            rng.uniform(-0.6, 0.6, 1400),
            rng.uniform(-0.49, -0.45, 1400),
        ]
    ).astype(np.float32)
    legs = []
    for lx in (1.75, 2.65):
        for ly in (-0.55, 0.55):
            legs.append(
                np.column_stack(
                    [
                        rng.uniform(lx - 0.03, lx + 0.03, 120),
                        rng.uniform(ly - 0.03, ly + 0.03, 120),
                        rng.uniform(-1.26, -0.48, 120),
                    ]
                ).astype(np.float32)
            )
    table_pts = np.vstack([top, *legs])

    # 桌上道具（比桌前沿 1.7m 更远，因此桌子先被处理）
    mug_pts = np.column_stack(
        [
            rng.uniform(2.15, 2.35, 350),
            rng.uniform(-0.10, 0.10, 350),
            rng.uniform(-0.44, -0.18, 350),
        ]
    ).astype(np.float32)

    # 桌下腿间道具（桌腿间空隙，无桌面/桌腿内点命中）
    box_under_pts = np.column_stack(
        [
            rng.uniform(2.10, 2.35, 350),
            rng.uniform(-0.14, 0.14, 350),
            rng.uniform(-1.08, -0.80, 350),
        ]
    ).astype(np.float32)

    scene = np.vstack([floor, table_pts, mug_pts, box_under_pts])
    # 桌子 2D 框故意包住桌上杯子与桌下箱子（复现旧代码被 2D 框 + 凸包抹杀的场景）
    b_table = _bbox_norm(np.vstack([table_pts, mug_pts, box_under_pts]), intr, pad_n=5.0)
    b_mug = _bbox_norm(mug_pts, intr)
    b_under = _bbox_norm(box_under_pts, intr)

    accepted, rejected, _ = extract_frame_obbs(
        [
            {"label": "wooden worktable", "category": "furniture", "navigable": True, "bbox_2d": b_table},
            {"label": "ceramic mug", "category": "prop", "navigable": True, "bbox_2d": b_mug},
            {"label": "wooden crate", "category": "prop", "navigable": True, "bbox_2d": b_under},
        ],
        scene,
        intr,
        world_scale=1.0,
        max_range_world_m=3.775,
        default_eye_height_m=1.26,
    )
    labels = {lm["label"] for lm, _, _ in accepted}
    assert "wooden worktable" in labels, rejected
    assert "ceramic mug" in labels, rejected
    assert "wooden crate" in labels, rejected


def test_sm6_foreground_occluder_still_blocks_empty_background_box() -> None:
    rng = np.random.default_rng(7)
    intr = _intr()
    floor = _make_floor(rng, z_val=-1.26, n=800)
    easel = np.column_stack(
        [
            rng.uniform(1.8, 2.2, 600),
            rng.uniform(-0.25, 0.25, 600),
            rng.uniform(-1.10, 0.20, 600),
        ]
    ).astype(np.float32)
    ex1, ey1, ex2, ey2 = _bbox_norm(easel, intr)
    acc, rej, _ = extract_frame_obbs(
        [
            {"label": "wooden easel", "category": "prop", "navigable": True, "bbox_2d": [ex1, ey1, ex2, ey2]},
            {"label": "metal shelving", "category": "furniture", "navigable": True, "bbox_2d": [ex1 - 20, ey1 - 20, ex2 + 20, ey2 + 20]},
        ],
        np.vstack([easel, floor]),
        intr,
        world_scale=1.0,
        max_range_world_m=3.775,
    )
    assert [lm["label"] for lm, _, _ in acc] == ["wooden easel"]
    assert any(r["label"] == "metal shelving" for r in rej)


def test_sm6_near_plane_3d_clipping() -> None:
    # 跨相机近平面（x=-0.5 到 x=1.5）的 8 角点框
    c8 = np.array(
        [
            [-0.5, -0.4, -0.4], [1.5, -0.4, -0.4], [1.5, 0.4, -0.4], [-0.5, 0.4, -0.4],
            [-0.5, -0.4, 0.4], [1.5, -0.4, 0.4], [1.5, 0.4, 0.4], [-0.5, 0.4, 0.4],
        ],
        dtype=np.float32,
    )
    clipped = _clip_box_near_plane(c8, min_x=0.05)
    assert len(clipped) == 8  # 4 个前顶点 + 4 条跨近平面棱交点
    assert np.all(clipped[:, 0] >= 0.05 - 1e-6)
    assert np.all(np.isfinite(clipped))

    # 完全在近平面后方
    behind = c8.copy()
    behind[:, 0] -= 2.0
    assert len(_clip_box_near_plane(behind, min_x=0.05)) == 0

    # _project_lvl_points_to_image 默认按 x > 0.05 过滤
    intr = _intr()
    pts = np.array([[-1.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.05, 0.0, 0.0], [0.08, 0.0, 0.0]], dtype=np.float32)
    uv, ok = _project_lvl_points_to_image(pts, intr)
    assert ok.tolist() == [False, False, False, True]
    assert np.allclose(uv[3], [intr.cx, intr.cy])


# ---------------------------------------------------------------------------
# SM-7: wall_plane opening classes (rim_mask priority & depth/extrapolation gate)
# ---------------------------------------------------------------------------


def test_sm7_opening_prefers_rim_mask_over_distant_mirror_or_back_wall() -> None:
    rng = np.random.default_rng(19)
    intr = _intr()
    floor = _make_floor(rng, z_val=-1.26, n=800, r_max=3.7)

    # 门/镜框外墙在 x = 2.0m（含开口外沿环带），内部是大量 x = 3.4m 的后墙/镜中虚像点
    d_front = 2.0
    d_back = 3.4
    yy_f = rng.uniform(-1.0, 1.0, 1600)
    zz_f = rng.uniform(-1.26, 0.90, 1600)
    # 挖掉门洞中心 y in [-0.36, 0.36], z in [-0.90, 0.45]
    hole = (np.abs(yy_f) < 0.36) & (zz_f > -0.90) & (zz_f < 0.45)
    front_wall = np.column_stack([np.full(np.count_nonzero(~hole), d_front), yy_f[~hole], zz_f[~hole]]).astype(np.float32)

    # 远墙/镜中虚像点数远多于前景门框
    back_wall = np.column_stack(
        [
            np.full(2400, d_back),
            rng.uniform(-0.7, 0.7, 2400),
            rng.uniform(-1.0, 0.6, 2400),
        ]
    ).astype(np.float32)

    scene = np.vstack([floor, front_wall, back_wall])
    # 开口 2D 框对应门洞 y in [-0.45, 0.45], z in [-1.05, 0.60] @ x=2.0
    opening_corners = np.array(
        [
            [d_front, -0.45, -1.05],
            [d_front, 0.45, -1.05],
            [d_front, 0.45, 0.60],
            [d_front, -0.45, 0.60],
        ],
        dtype=np.float32,
    )
    box = tuple(_bbox_norm(opening_corners, intr))

    obb, _, reason = extract_obb_3d_for_frame(
        box, "avatar mirror", "mirror", scene, intr, world_scale=1.0, max_range_world_m=3.775, floor_z_override=-1.26
    )
    assert obb is not None, reason
    assert obb.fit_mode == "wall_plane"
    # 必须锁定在前景镜框 x≈2.0m，而非被 2400 个 3.4m 虚像点拉走
    assert obb.center_xyz[0] == pytest.approx(d_front, abs=0.18)


def test_sm7_opening_rejects_depth_mismatch_on_sparse_rim_fallback() -> None:
    rng = np.random.default_rng(23)
    intr = _intr()
    # 稀疏前景门框（15 点 < 25，触发回退 in_box，但足以校验中位深度）
    d_front = 1.8
    rim_pts = np.column_stack(
        [
            np.full(15, d_front),
            rng.choice([-0.42, 0.42], size=15),
            rng.uniform(-0.8, 0.4, 15),
        ]
    ).astype(np.float32)
    # 框内大量 3.4m 远墙点
    back_wall = np.column_stack(
        [
            np.full(1500, 3.4),
            rng.uniform(-0.45, 0.45, 1500),
            rng.uniform(-0.8, 0.5, 1500),
        ]
    ).astype(np.float32)
    opening_corners = np.array(
        [
            [d_front, -0.40, -0.90],
            [d_front, 0.40, -0.90],
            [d_front, 0.40, 0.50],
            [d_front, -0.40, 0.50],
        ],
        dtype=np.float32,
    )
    box = tuple(_bbox_norm(opening_corners, intr))
    obb, _, reason = extract_obb_3d_for_frame(
        box, "open doorway", "doorway", np.vstack([rim_pts, back_wall]), intr,
        world_scale=1.0, max_range_world_m=3.775, floor_z_override=-1.26,
    )
    assert obb is None
    assert "opening_plane_depth_mismatch" in reason


def test_sm7_opening_clamps_extreme_corner_extrapolation() -> None:
    rng = np.random.default_rng(31)
    intr = _intr()
    # 极端斜墙（法线偏 72°，中心仍在合法范围内，但远端角点射线若不限幅会外推到很远）
    ang = math.radians(72.0)
    nv = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
    tv = np.array([nv[1], -nv[0]], dtype=np.float64)
    dv = 1.2
    ss = rng.uniform(0.6, 1.5, 1500)
    zz = rng.uniform(-0.9, 0.4, 1500)
    xy = nv[None, :] * dv + tv[None, :] * ss[:, None]
    wall = np.column_stack([xy, zz]).astype(np.float32)
    # 故意把 2D 框往左/右拉得很宽以诱导远端射线极端外推
    b = _bbox_norm(wall, intr)
    wide_box = (max(0.0, b[0] - 250.0), max(0.0, b[1] - 120.0), min(1000.0, b[2] + 50.0), min(1000.0, b[3] + 120.0))
    obb, _, _ = extract_obb_3d_for_frame(
        wide_box, "large window", "window", wall, intr,
        world_scale=1.0, max_range_world_m=5.0, floor_z_override=-1.26,
    )
    if obb is not None:
        max_r = max(math.hypot(p[0], p[1]) for p in obb.corners_8)
        assert max_r < 5.2, f"extrapolated too far: {max_r}"
        assert obb.size_lwh[0] <= 3.0


def test_sm7_opening_falls_back_to_in_box_when_rim_empty() -> None:
    rng = np.random.default_rng(37)
    intr = _intr()
    # 实心门内有密集 2.2m 点，外沿完全无点（rim_mask 为空 → 回退 in_box）
    door = np.column_stack(
        [
            np.full(1000, 2.2),
            rng.uniform(-0.30, 0.30, 1000),
            rng.uniform(-0.80, 0.40, 1000),
        ]
    ).astype(np.float32)
    b = _bbox_norm(door, intr, pad_n=25.0)
    obb, _, reason = extract_obb_3d_for_frame(
        tuple(b), "wooden door", "doorway", door, intr,
        world_scale=1.0, max_range_world_m=3.775, floor_z_override=-1.26,
    )
    assert obb is not None, reason
    assert obb.center_xyz[0] == pytest.approx(2.2, abs=0.12)


# ---------------------------------------------------------------------------
# SM-8: depitch_points exact inverse with non-zero pitch & roll
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pitch,roll",
    [(20.0, 20.0), (-25.0, 17.5), (35.0, -40.0), (-12.3, -18.7), (0.0, 22.0), (19.0, 0.0)],
)
def test_sm8_depitch_points_roundtrip_and_inverse_helpers(pitch: float, roll: float) -> None:
    rng = np.random.default_rng(101)
    pts = rng.uniform([-2.0, -2.0, -1.5], [4.0, 2.0, 1.5], size=(200, 3)).astype(np.float32)
    pts[:, 0] = np.abs(pts[:, 0]) + 0.8  # 确保在相机前方

    lvl = depitch_points(pts, pitch, roll)
    back = depitch_points(lvl, pitch, roll, inverse=True)
    assert back.dtype == np.float32
    assert np.allclose(back, pts, atol=1e-4, rtol=1e-4)

    if abs(pitch) >= 10.0 and abs(roll) >= 10.0:
        wrong = depitch_points(lvl, -pitch, -roll)
        assert float(np.max(np.abs(wrong - pts))) > 0.05

    # 空数组
    empty = np.empty((0, 3), dtype=np.float32)
    assert depitch_points(empty, pitch, roll, inverse=True).shape == (0, 3)

    # _project_lvl_points_to_image 精确反投影
    intr = _intr()
    uv, ok = _project_lvl_points_to_image(lvl, intr, pitch, roll)
    assert np.all(ok)
    exp_u = intr.fx * (-pts[:, 1] / pts[:, 0]) + intr.cx
    exp_v = intr.fy * (-pts[:, 2] / pts[:, 0]) + intr.cy
    assert np.allclose(uv[:, 0], exp_u, atol=1e-2)
    assert np.allclose(uv[:, 1], exp_v, atol=1e-2)

    # _lvl_to_map_points 透传 roll_ccw_deg
    ws = 0.755
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [1.0, -2.0, 0.5]
    pts_map = _lvl_to_map_points(lvl * ws, T, ws, pitch, roll)
    exp_map = (pts.astype(np.float64) + T[:3, 3][None, :]) * ws
    assert np.allclose(pts_map, exp_map, atol=1e-3)


# ---------------------------------------------------------------------------
# SM-3: VLM worker & query_cloud_vlm_landmarks robustness
# ---------------------------------------------------------------------------


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    hdrs = Message()
    if retry_after is not None:
        hdrs["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://example.invalid/chat", code, f"err{code}", hdrs, io.BytesIO(b"fail"))


@pytest.mark.parametrize("code", [401, 403, 404])
def test_sm3_fast_fail_on_401_403_404(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    calls = 0
    sleeps: list[float] = []

    def _fake_post(*_a, **_kw):
        nonlocal calls
        calls += 1
        raise RuntimeError(f"http_{code}: nope")

    monkeypatch.setattr(nav_vlm, "_post_json", _fake_post)
    monkeypatch.setattr(nav_vlm.time, "sleep", sleeps.append)
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    with pytest.raises(RuntimeError, match=f"http_{code}"):
        query_cloud_vlm_landmarks(rgb, base_url="https://example.invalid", api_key="sk-x", model="m")
    assert calls == 1
    assert sleeps == []


def test_sm3_429_respects_and_caps_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    attempt = 0

    def _fake_urlopen(req, timeout=25.0):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            raise _http_error(429, retry_after="999")
        if attempt == 2:
            raise _http_error(429, retry_after="1.5")

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return b'{"choices":[{"message":{"content":"{\\"scene_summary\\":\\"ok\\",\\"landmarks\\":[]}"}}],"usage":{}}'

        return _Resp()

    monkeypatch.setattr(nav_vlm.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(nav_vlm.time, "sleep", sleeps.append)
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    summary, lms, _ = query_cloud_vlm_landmarks(
        rgb, base_url="https://example.invalid", api_key="sk-x", model="m", timeout_s=60.0
    )
    assert summary == "ok" and lms == []
    assert attempt == 3
    assert sleeps == [pytest.approx(nav_vlm._MAX_RETRY_AFTER_S), pytest.approx(1.5)]


def test_sm3_429_without_retry_after_and_urlopen_401_and_read_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)

    # 1) 429 无 Retry-After 头：指数退避 2.0s, 4.0s
    sleeps: list[float] = []
    calls = 0

    def _always_429(_req, timeout=25.0):
        nonlocal calls
        calls += 1
        raise _http_error(429, retry_after=None)

    monkeypatch.setattr(nav_vlm.urllib.request, "urlopen", _always_429)
    monkeypatch.setattr(nav_vlm.time, "sleep", sleeps.append)
    with pytest.raises(RuntimeError, match="http_429"):
        query_cloud_vlm_landmarks(rgb, base_url="https://example.invalid", api_key="sk-x", model="m", timeout_s=60.0)
    assert calls == 3
    assert sleeps == [pytest.approx(2.0), pytest.approx(4.0)]

    # 2) 真实 HTTPError 401 经 urlopen 立即失败且不泄露 api_key
    calls = 0
    sleeps.clear()
    secret = "sk-topsecret-12345"

    def _url_401(_req, timeout=25.0):
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError("https://example.invalid/chat", 401, "unauth", Message(), io.BytesIO(f"bad {secret}".encode()))

    monkeypatch.setattr(nav_vlm.urllib.request, "urlopen", _url_401)
    with pytest.raises(RuntimeError) as ei:
        query_cloud_vlm_landmarks(rgb, base_url="https://example.invalid", api_key=secret, model="m")
    assert calls == 1 and sleeps == []
    assert secret not in str(ei.value)

    # 3) urlopen 返回后、resp.read() 前触发 should_abort → 跳过 read 并抛 VlmAbortedError
    flag = [False]
    read_called = [False]

    class _AbortResp:
        def __enter__(self):
            flag[0] = True
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            read_called[0] = True
            return b"{}"

    monkeypatch.setattr(nav_vlm.urllib.request, "urlopen", lambda _req, timeout=25.0: _AbortResp())
    with pytest.raises(VlmAbortedError):
        query_cloud_vlm_landmarks(
            rgb, base_url="https://example.invalid", api_key="sk-x", model="m", should_abort=lambda: flag[0]
        )
    assert read_called[0] is False


def test_sm3_400_strips_both_response_format_and_reasoning_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_keys: list[set[str]] = []

    def _fake_post(_url, body, _key, **_kw):
        seen_keys.append(set(body.keys()))
        if "response_format" in body or "reasoning_effort" in body:
            raise RuntimeError("http_400: invalid parameter")
        return {"choices": [{"message": {"content": '{"scene_summary":"ok","landmarks":[]}'}}], "usage": {}}

    monkeypatch.setattr(nav_vlm, "_post_json", _fake_post)
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    summary, _, _ = query_cloud_vlm_landmarks(
        rgb, base_url="https://example.invalid", api_key="sk-x", model="m", reasoning_effort="low"
    )
    assert summary == "ok"
    assert len(seen_keys) == 3
    assert "response_format" not in seen_keys[1]
    assert "reasoning_effort" not in seen_keys[2]


def test_sm3_bounded_total_retry_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    assert inspect.signature(query_cloud_vlm_landmarks).parameters["timeout_s"].default == pytest.approx(25.0)
    assert inspect.signature(SemanticVlmWorker.__init__).parameters["timeout_s"].default == pytest.approx(25.0)

    # 即使调用方传入 timeout_s=75.0，单次 timeout 与总耗时也绝不膨胀到 229.5s
    now = [1000.0]
    seen_timeouts: list[float] = []
    sleeps: list[float] = []

    def _fake_mono() -> float:
        return now[0]

    def _fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    def _fake_post(_url, _body, _key, *, timeout_s: float = 25.0, **_kw):
        seen_timeouts.append(timeout_s)
        now[0] += timeout_s  # 模拟每次请求吃满单次超时
        raise RuntimeError("net_TimeoutError: timed out")

    monkeypatch.setattr(nav_vlm.time, "monotonic", _fake_mono)
    monkeypatch.setattr(nav_vlm.time, "sleep", _fake_sleep)
    monkeypatch.setattr(nav_vlm, "_post_json", _fake_post)

    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="TimeoutError"):
        query_cloud_vlm_landmarks(
            rgb, base_url="https://example.invalid", api_key="sk-x", model="m", timeout_s=75.0
        )
    elapsed = now[0] - 1000.0
    assert elapsed <= 75.0 + 1e-6
    assert all(t <= 25.0 + 1e-6 for t in seen_timeouts)


def test_sm3_should_abort_before_and_between_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    calls = 0

    def _fake_post(*_a, **_kw):
        nonlocal calls
        calls += 1
        raise RuntimeError("http_502: bad gateway")

    monkeypatch.setattr(nav_vlm, "_post_json", _fake_post)

    # 发送前即中止 → 0 次调用
    with pytest.raises(VlmAbortedError):
        query_cloud_vlm_landmarks(
            rgb, base_url="https://example.invalid", api_key="sk-x", model="m", should_abort=lambda: True
        )
    assert calls == 0

    # 第 1 次失败后进入重试退避前/中触发中止 → 仅 1 次调用且迅速返回
    flag = [False]

    def _abort_after_first() -> bool:
        if calls >= 1:
            flag[0] = True
        return flag[0]

    t0 = time.monotonic()
    with pytest.raises(VlmAbortedError):
        query_cloud_vlm_landmarks(
            rgb, base_url="https://example.invalid", api_key="sk-x", model="m", should_abort=_abort_after_first
        )
    assert calls == 1
    assert time.monotonic() - t0 < 0.5


def test_sm3_worker_circuit_breaker_daemon_and_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb = np.full((32, 32, 3), 100, dtype=np.uint8)
    pts = np.zeros((0, 3), dtype=np.float32)
    intr = _intr()
    sm = _FakeSemanticMap("s1")

    should_fail = [True]
    vlm_calls = 0

    def _vlm(_img, **_kw):
        nonlocal vlm_calls
        vlm_calls += 1
        if should_fail[0]:
            raise RuntimeError("http_503: unavailable")
        return "ok", [], {}

    w = SemanticVlmWorker(
        max_workers=2,
        dim_far=False,
        vlm_fn=_vlm,
        breaker_threshold=2,
        breaker_base_s=0.12,
        breaker_max_s=1.0,
    )
    try:
        # 连续失败 2 次 → 触发熔断
        for kf in (1, 2):
            assert w.submit(_FakeTicket("s1", kf), rgb, pts, intr, sm) is True
            _wait_until(lambda k=kf: w.status()["calls_err"] == k and w.status()["in_flight"] == 0)
        # 所有工作线程均为 daemon
        assert len(w._threads) >= 1 and all(t.daemon for t in w._threads)

        st = w.status()
        assert st["breaker_open"] is True
        assert st["consecutive_failures"] == 2
        assert st["breaker_trips"] == 1
        # 熔断期间快速拒绝 submit（不调用 vlm_fn）
        assert w.submit(_FakeTicket("s1", 3), rgb, pts, intr, sm) is False
        assert vlm_calls == 2
        assert w.status()["calls_rejected_breaker"] == 1

        # 等待退避窗口过去，半开探测再失败 → 退避翻倍（>= 0.24s）
        time.sleep(0.15)
        assert w.submit(_FakeTicket("s1", 4), rgb, pts, intr, sm) is True
        _wait_until(lambda: w.status()["calls_err"] == 3 and w.status()["in_flight"] == 0)
        st2 = w.status()
        assert st2["breaker_open"] is True and st2["breaker_trips"] == 2
        assert w.status()["breaker_retry_in_s"] >= 0.14  # 0.24s > 0.12s

        # 退避后探测成功 → 熔断器复位
        time.sleep(0.28)
        should_fail[0] = False
        assert w.submit(_FakeTicket("s1", 5), rgb, pts, intr, sm) is True
        _wait_until(lambda: w.status()["calls_ok"] == 1 and w.status()["in_flight"] == 0)
        st3 = w.status()
        assert st3["breaker_open"] is False and st3["consecutive_failures"] == 0

        # should_abort 在执行前中止：不调 vlm_fn、释放票据、不触发熔断
        prev_calls = vlm_calls
        assert w.submit(_FakeTicket("s1", 6), rgb, pts, intr, sm, should_abort=lambda: True) is True
        _wait_until(lambda: w.status()["in_flight"] == 0 and any(t.kf_id == 6 for t in sm.released))
        assert vlm_calls == prev_calls
        assert w.status()["consecutive_failures"] == 0 and w.status()["calls_aborted"] >= 1

        # 会话 ID 变化时自动中止且释放票据
        sm._session_id = "s2"
        assert w.submit(_FakeTicket("s1", 7), rgb, pts, intr, sm) is True
        _wait_until(lambda: w.status()["in_flight"] == 0 and any(t.kf_id == 7 for t in sm.released))
        assert vlm_calls == prev_calls
    finally:
        w.shutdown(wait=True)


def test_sm3_shutdown_cancels_queued_tasks_and_releases_tickets(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb = np.full((16, 16, 3), 100, dtype=np.uint8)
    pts = np.zeros((0, 3), dtype=np.float32)
    intr = _intr()
    sm = _FakeSemanticMap("s1")

    # 阻止后台线程启动，使已提交任务确定性停留在待执行队列中
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    w = SemanticVlmWorker(max_workers=4, dim_far=False, vlm_fn=lambda *_a, **_kw: ("ok", [], {}))
    t1, t2 = _FakeTicket("s1", 10), _FakeTicket("s1", 11)
    assert w.submit(t1, rgb, pts, intr, sm) is True
    assert w.submit(t2, rgb, pts, intr, sm) is True
    assert w.status()["in_flight"] == 2

    w.shutdown(wait=False)
    assert w.status()["in_flight"] == 0
    assert w.status()["closed"] is True
    assert {t.kf_id for t in sm.released} == {10, 11}
    # 关闭后 submit 立即返回 False
    assert w.submit(_FakeTicket("s1", 12), rgb, pts, intr, sm) is False


def test_sm3_worker_abort_in_flight_skips_commit() -> None:
    rgb = np.full((16, 16, 3), 100, dtype=np.uint8)
    pts = np.zeros((0, 3), dtype=np.float32)
    intr = _intr()
    # 会话关闭 / should_abort 在请求返回后触发 → 跳过 commit_vlm_result 与 on_committed 并释放票据
    sm2 = _FakeSemanticMap("s9")
    entered = threading.Event()
    release_vlm = threading.Event()
    abort_now = [False]
    committed_cb = [False]

    def _slow_vlm(_img, **_kw):
        entered.set()
        release_vlm.wait(timeout=2.0)
        return "late", [{"label": "chair", "category": "furniture", "bbox_2d": [100, 100, 200, 200]}], {}

    w2 = SemanticVlmWorker(max_workers=1, dim_far=False, vlm_fn=_slow_vlm)
    try:
        assert w2.submit(
            _FakeTicket("s9", 99), rgb, pts, intr, sm2,
            on_committed=lambda _r: committed_cb.__setitem__(0, True),
            should_abort=lambda: abort_now[0],
        ) is True
        assert entered.wait(timeout=2.0)
        abort_now[0] = True
        release_vlm.set()
        _wait_until(lambda: w2.status()["in_flight"] == 0)
        assert sm2.committed == []
        assert committed_cb[0] is False
        assert [t.kf_id for t in sm2.released] == [99]
        assert w2.status()["consecutive_failures"] == 0
    finally:
        w2.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Semantic range alignment (3.8m prompt, 3.775 world m defaults)
# ---------------------------------------------------------------------------


def test_semantic_range_prompt_and_defaults_aligned() -> None:
    prompt = build_semantic_system_prompt(dimmed_far=True)
    assert "> 3.8m" in prompt
    assert "> 5.5m" not in prompt
    assert "4.8" not in prompt

    assert inspect.signature(apply_near_depth_dimming).parameters["max_range_world_m"].default == pytest.approx(3.775)
    assert inspect.signature(extract_obb_3d_for_frame).parameters["max_range_world_m"].default == pytest.approx(3.775)
    assert inspect.signature(extract_frame_obbs).parameters["max_range_world_m"].default == pytest.approx(3.775)


# ---------------------------------------------------------------------------
# Semantic OBB dedup: family rules, non-parallel wall_plane, decor<->prop, sliver
# ---------------------------------------------------------------------------


def test_canonical_label_family_rules_and_table_boundary() -> None:
    from neko_anyadance_body.backend.nav_obb import canonical_label_family

    # table 否定前瞻：不把桌上摆件误归为 table
    assert canonical_label_family("wooden coffee table") == "table"
    assert canonical_label_family("service counter") == "table"
    assert canonical_label_family("table ornament") != "table"
    assert canonical_label_family("table lamp") != "table"
    assert canonical_label_family("tabletop prop") != "table"

    # 新增同义族
    for lbl in ("ottoman", "cream pouf", "round ottoman", "footstool"):
        assert canonical_label_family(lbl) == "ottoman", lbl
    for lbl in ("illuminated poster display", "illuminated signboard", "illuminated display", "signpost", "menu board"):
        assert canonical_label_family(lbl) == "signboard", lbl
    assert canonical_label_family("anime poster") == "painting"
    assert canonical_label_family("framed painting") == "painting"
    assert canonical_label_family("display plinth") != "signboard"
    assert canonical_label_family("display pedestal") != "signboard"

    assert canonical_label_family("glowing mushroom") == "mushroom"
    assert canonical_label_family("glowing blue mushroom") == "mushroom"
    for lbl in ("large boulder", "rock formation", "stone outcrop"):
        assert canonical_label_family(lbl) == "rock", lbl
    assert canonical_label_family("rocking chair") == "chair"
    assert canonical_label_family("leafy planting bed") == "planting_bed"
    assert canonical_label_family("planting bed") == "planting_bed"


def test_merge_map_obbs_wall_plane_nonparallel_close_vs_corner() -> None:
    # 垂直交叉且极近（cd=0.45m, gap_xy=0, gap_z=0）的同族 wall_plane -> 合并
    a = _mk_map_obs(1, "signboard", 0.0, 0.0, lx=1.20, ly=0.14, z0=0.0, z1=1.6, category="prop", fit_mode="wall_plane", obs_id="s1")
    b = _mk_map_obs(2, "signboard", 0.35, 0.25, lx=0.14, ly=1.20, z0=0.0, z1=1.6, category="prop", fit_mode="wall_plane", obs_id="s2")
    assert len(merge_map_obbs([a, b])) == 1

    # 拐角两扇独立窗（cd = hypot(0.5, 0.5) = 0.707m > 0.65m）-> 保持分开
    w1 = _mk_map_obs(1, "large window", 0.50, 0.0, lx=1.00, ly=0.14, z0=0.0, z1=1.0, category="decor", fit_mode="wall_plane", obs_id="w1")
    w2 = _mk_map_obs(2, "large window", 0.0, 0.50, lx=0.14, ly=1.00, z0=0.0, z1=1.0, category="decor", fit_mode="wall_plane", obs_id="w2")
    assert len(merge_map_obbs([w1, w2])) == 2

    # 高度错开 gap_z = 0.45m > 0.35m 或同帧或互斥 -> 保持分开
    b_hi = _mk_map_obs(2, "signboard", 0.20, 0.0, lx=0.14, ly=1.20, z0=2.05, z1=3.0, category="prop", fit_mode="wall_plane", obs_id="s3")
    assert len(merge_map_obbs([a, b_hi])) == 2
    b_same_kf = _mk_map_obs(1, "signboard", 0.20, 0.0, lx=0.14, ly=1.20, z0=0.0, z1=1.6, category="prop", fit_mode="wall_plane", obs_id="s4")
    assert len(merge_map_obbs([a, b_same_kf])) == 2
    assert len(merge_map_obbs([a, b], co_exclude={("s1", "s2")})) == 2


def test_merge_map_obbs_cross_cat_decor_prop_and_thin_plane_padding() -> None:
    # 同一发光海报屏（decor wall_plane + prop wall_plane + prop solid_obb）-> 合并为 1
    p1 = _mk_map_obs(1, "illuminated poster display", 0.0, 0.0, lx=1.70, ly=0.14, z0=0.0, z1=2.0, category="decor", fit_mode="wall_plane", obs_id="p1")
    p2 = _mk_map_obs(2, "illuminated signboard", 0.40, 0.05, lx=1.80, ly=0.14, z0=0.1, z1=2.1, category="prop", fit_mode="wall_plane", obs_id="p2")
    p3 = _mk_map_obs(3, "illuminated display", 0.02, 0.02, lx=1.46, ly=0.54, z0=0.0, z1=1.9, category="prop", fit_mode="solid_obb", obs_id="p3")
    res = merge_map_obbs([p1, p2, p3])
    assert len(res) == 1 and res[0]["canonical_family"] == "signboard"

    # 异族 decor <-> prop 薄片极近平行（gap_xy=0.06m）-> 临时外扩 0.20m 后合并
    a1 = _mk_map_obs(1, "anime poster", 0.0, 0.0, lx=1.20, ly=0.14, z0=0.2, z1=1.6, category="decor", fit_mode="wall_plane", obs_id="a1")
    a2 = _mk_map_obs(2, "signboard", 0.05, 0.20, lx=1.20, ly=0.14, z0=0.2, z1=1.6, category="prop", fit_mode="wall_plane", obs_id="a2")
    assert len(merge_map_obbs([a1, a2])) == 1

    # 禁止跨 mirror <-> decor（薄墙两侧镜子与窗）与 hazard_zone <-> decor
    m1 = _mk_map_obs(1, "avatar mirror", 0.0, 0.0, lx=1.20, ly=0.14, z0=0.0, z1=1.5, category="mirror", fit_mode="wall_plane", obs_id="m1")
    w1 = _mk_map_obs(2, "large window", 0.0, 0.05, lx=1.20, ly=0.14, z0=0.0, z1=1.5, category="decor", fit_mode="wall_plane", obs_id="w1")
    assert len(merge_map_obbs([m1, w1])) == 2
    h1 = _mk_map_obs(1, "glowing blue pool", 0.0, 0.0, lx=2.0, ly=2.0, z0=-0.1, z1=0.1, category="hazard_zone", fit_mode="floor_patch", obs_id="h1")
    r1 = _mk_map_obs(2, "blue rug", 0.0, 0.0, lx=2.0, ly=2.0, z0=-0.1, z1=0.1, category="decor", fit_mode="floor_patch", obs_id="r1")
    assert len(merge_map_obbs([h1, r1])) == 2

    # 同 furniture 异族（sofa vs curved bench，ios_3d ≈ 0.69 >= 0.65）-> 合并
    sf = _mk_map_obs(1, "sofa", 0.0, 0.0, lx=1.60, ly=1.00, z0=0.0, z1=0.50, category="furniture", fit_mode="solid_obb", obs_id="sf")
    cb = _mk_map_obs(2, "curved bench", 0.45, 0.0, lx=1.00, ly=0.80, z0=0.0, z1=0.50, category="furniture", fit_mode="solid_obb", obs_id="cb")
    assert len(merge_map_obbs([sf, cb])) == 1

    # decor <-> prop 中心距 > 0.65m -> 拒绝合并
    d_far = _mk_map_obs(1, "statue base", 0.0, 0.0, lx=2.0, ly=2.0, z0=0.0, z1=1.0, category="decor", fit_mode="solid_obb", obs_id="df")
    p_far = _mk_map_obs(2, "crate stack", 0.80, 0.0, lx=2.0, ly=2.0, z0=0.0, z1=1.0, category="prop", fit_mode="solid_obb", obs_id="pf")
    assert len(merge_map_obbs([d_far, p_far])) == 2


def test_merge_map_obbs_refreshes_family_and_suppresses_clipped_sliver() -> None:
    # 合并后刷新 canonical_family，消除输入顺序敏感
    o1 = _mk_map_obs(1, "alpha widget", 0.0, 0.0, lx=1.0, ly=1.0, z0=0.0, z1=1.0, q=0.2, category="furniture", obs_id="o1")
    o2 = _mk_map_obs(2, "beta gadget", 0.05, 0.0, lx=1.0, ly=1.0, z0=0.0, z1=1.0, q=0.9, category="furniture", obs_id="o2")
    o3 = _mk_map_obs(3, "beta gadget", 1.25, 0.0, lx=1.0, ly=1.0, z0=0.0, z1=1.0, q=0.8, category="furniture", obs_id="o3")
    res_fwd = merge_map_obbs([o1, o2, o3])
    res_rev = merge_map_obbs([o3, o2, o1])
    assert len(res_fwd) == 1 and res_fwd[0]["canonical_family"] == "beta gadget"
    assert len(res_rev) == 1 and res_rev[0]["canonical_family"] == "beta gadget"

    # solid_obb 全裁切时抑制面积 < 25% 中位数的贴脸细条
    s1 = _mk_map_obs(1, "sofa", 0.0, 0.0, lx=1.80, ly=1.20, z0=0.0, z1=0.70, q=0.40, obs_id="s1")
    s2 = _mk_map_obs(2, "sofa", 0.05, 0.0, lx=1.60, ly=1.10, z0=0.0, z1=0.70, q=0.35, obs_id="s2")
    s3 = _mk_map_obs(3, "sofa", 0.0, 0.0, lx=0.30, ly=0.12, z0=0.0, z1=0.70, q=0.90, obs_id="s3")
    for it in (s1, s2, s3):
        it["clipped"] = True
    ms = merge_map_obbs([s1, s2, s3])
    assert len(ms) == 1 and ms[0]["best_obs_id"] == "s1"

    # wall_plane 抑制宽度 < 45% 最大宽度的裁切细条
    w1 = _mk_map_obs(1, "large window", 0.0, 0.0, lx=0.95, ly=0.14, z0=0.0, z1=0.90, q=0.20, category="decor", fit_mode="wall_plane", obs_id="w1")
    w2 = _mk_map_obs(2, "large window", 0.10, 0.0, lx=0.32, ly=0.14, z0=0.0, z1=0.90, q=0.50, category="decor", fit_mode="wall_plane", obs_id="w2")
    w2["clipped"] = True
    mw = merge_map_obbs([w1, w2])
    assert len(mw) == 1 and mw[0]["best_obs_id"] == "w1"
