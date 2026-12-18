# -*- coding: utf-8 -*-
"""``research/tools/offline_fusion.py`` 的回归测试。

为什么单独有这个文件：2026-10-08 那次改动里，``main()`` 里一段内联代码用了尚未赋值的
``H, W``（`UnboundLocalError`），而当时的验证脚本是直接调 ``aggregate`` / ``classify`` 的，
**绕过了命令行入口** ⇒ 55 个测试全绿，而工具根本跑不起来，还被提交了。
教训：**"函数级验证通过"不等于"入口能跑"**。这里两层都盖。

第一层（必跑，无外部依赖）：``veto_grid`` 的稀疏→稠密对齐。
第二层（录制不在就 skip）：真的跑一次 ``main()``。
"""
from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
_TOOL = ROOT / "research" / "tools" / "offline_fusion.py"


def _load_tool(name: str = "offline_fusion.py", mod_name: str = "offline_fusion_under_test"):
    """按路径加载工具模块（``research/`` 不是包，没有 ``__init__.py``）。"""
    spec = importlib.util.spec_from_file_location(mod_name, ROOT / "research" / "tools" / name)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


OF = _load_tool()


def _smallest_recording() -> Path | None:
    """关键帧最少的那个录制。冒烟测试要跑整条重放，挑最小的以控制耗时
    （最大那场 3000+ kf，单跑就要一分多钟，不该压在单测里）。"""
    cands = [p.parent for p in (ROOT / "navmesh_recordings").glob("*/events.jsonl")]
    if not cands:
        return None
    return min(cands, key=lambda d: len(list((d / "kf").glob("*.npz"))) or 10 ** 9)


REC = _smallest_recording()


class VetoGridTests(unittest.TestCase):
    """``veto_grid``：稀疏格键 → 稠密 ``(H, W)`` 掩码。"""

    @staticmethod
    def _agg(ix, iy, ray_clear=True, sparse=None):
        """构造一个最小 agg：``ray_veto`` 被替换掉，只测对齐。"""
        n = len(ix)
        return dict(ix=np.asarray(ix, np.int64), iy=np.asarray(iy, np.int64),
                    traj=np.zeros((0, 2)), n_kf=0, n_refresh=0, pose_fallback=0,
                    cam_h=1.73, ray_clear=ray_clear,
                    ray_hit_key=np.zeros(0, np.int64), ray_hit_n=np.zeros(0),
                    ray_mis_key=np.zeros(0, np.int64), ray_mis_n=np.zeros(0),
                    _sparse=sparse)

    def _run(self, agg, x0, y0, shape, sparse):
        orig = OF.ray_veto
        OF.ray_veto = lambda a, **kw: np.asarray(sparse, bool)
        try:
            return OF.veto_grid(agg, x0, y0, shape)
        finally:
            OF.ray_veto = orig

    def test_offsets_map_to_the_right_cells(self) -> None:
        # flat = (ix - x0) * W + (iy - y0)，与 dense() 的铺法逐字一致。
        agg = self._agg([3, 4, 5], [7, 7, 9])
        x0, y0, W = 3, 7, 5
        shape = (4, W)
        got = self._run(agg, x0, y0, shape, [True, False, True])
        self.assertIsNotNone(got)
        # 显式算 flat，不写 2*W 这种"看起来对"的式子（第一版就是那样写错的）
        f_a = (3 - x0) * W + (7 - y0)          # 0
        f_b = (4 - x0) * W + (7 - y0)          # 5
        f_c = (5 - x0) * W + (9 - y0)          # 12
        self.assertEqual((f_a, f_b, f_c), (0, 5, 12))
        self.assertTrue(got.flat[f_a], "(3,7) 的票是 True")
        self.assertFalse(got.flat[f_b], "(4,7) 的票是 False")
        self.assertTrue(got.flat[f_c], "(5,9) 的票是 True")
        self.assertEqual(int(got.sum()), 2)
        # 分辨力：把 W 用错（当成 H）会把这些格铺到别处，格数就不对
        self.assertEqual(got.shape, shape)

    def test_none_when_ray_clear_off(self) -> None:
        agg = self._agg([0], [0], ray_clear=False)
        self.assertIsNone(OF.veto_grid(agg, 0, 0, (2, 2)))

    def test_out_of_range_raises_instead_of_silently_wrapping(self) -> None:
        """越界必须**报错**：`flat` 越界在 numpy 里是 IndexError，但负下标会静默环绕。"""
        agg = self._agg([-5], [0])
        with self.assertRaises(ValueError):
            self._run(agg, 0, 0, (2, 2), [True])


@unittest.skipUnless(REC is not None, "navmesh_recordings/ 不在（录制不入库）")
class MainSmokeTests(unittest.TestCase):
    """真的跑一次 ``main()`` —— 拦的正是"函数都对、入口跑不起来"那一类。"""

    def test_main_runs_end_to_end(self) -> None:
        argv = ["offline_fusion.py", REC.name, "--out", str(ROOT / ".tmp" / "smoke_of")]
        old_argv = sys.argv
        sys.argv = argv
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                OF.main()                     # 不写 prior：只跑渲染与指标
            out = buf.getvalue()
        finally:
            sys.argv = old_argv
        self.assertIn("fused_rings", out, "跑完了都没输出指标 ⇒ main 没走到底")
        self.assertIn("transitions", out)


class AlignGateTests(unittest.TestCase):
    """``gate_align_quality``：``--write-prior`` 前的**对齐残差闸**。

    背景：世界树的 ``bridge_min`` 只保证约束**条数**、不保证残差小 ⇒
    **「进了树」≠「质量合格」**。2026-10-15 手工核对发现，留出严重不达标
    （0.566 / 1.220 / 5.143 m，甚至留出 n=0 根本无法验证）的会话照样能写进先验 ⇒
    错 gauge 混进图 = 废图 + 假障碍自困，且不可逆。这里把它变成自动闸。

    判据只用**留出残差**，不看旋转：``gauge.R_dev_deg`` 与质量不相关
    （001523 旋转 11.01° 但留出 0.270 最好；223033 旋转 3.63° 却 0.566 不合格）。
    """

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.world = Path(self.tmp.name)
        xs = self.world / "xsession"
        xs.mkdir(parents=True)
        self._put(xs, "good", 0.270, 41)         # 与 001523 同档
        self._put(xs, "edge", 0.354, 8)          # 现有先验里最差的那场，必须放行
        self._put(xs, "bad_resid", 1.220, 6)     # 033237
        self._put(xs, "mid_resid", 0.566, 10)    # 223033
        self._put(xs, "few_holdout", 0.100, 2)   # 残差小但样本不足，中位不可信
        self._put(xs, "no_holdout", None, 0)     # 完全无法验证
        self.addCleanup(self.tmp.cleanup)

    @staticmethod
    def _put(xs: Path, sid: str, med: float | None, n: int, *,
             target: str = "root", base_sid: str = "root",
             merged_base: str | None = "__same__", mtime_ns: int | None = None,
             write_merged: bool = True, write_align: bool = True) -> None:
        if write_merged:
            mp = xs / f"merged_{sid}_into_{target}.npz"
            mb = base_sid if merged_base == "__same__" else merged_base
            payload = {"ids": np.array([0], np.int64),
                       "T_map": np.eye(4, dtype=np.float64)[None],
                       "dist_m": np.array([0.0], np.float64)}
            if mb is not None:
                payload["base_sid"] = mb
            np.savez(mp, **payload)
            if mtime_ns is not None:
                os.utime(mp, ns=(mtime_ns, mtime_ns))
        if write_align:
            (xs / f"align_{sid}_into_{target}.json").write_text(
                json.dumps({"new_sid": sid, "old_sid": target, "base_sid": base_sid,
                            "holdout": {"n": 0, "med_m": None} if med is None
                            else {"n": n, "med_m": med}}),
                encoding="utf-8")

    def test_root_session_passes(self) -> None:
        """坐标系根就是基准，没有可对齐的对象 ⇒ 必须放行，否则永远写不出先验。"""
        self.assertEqual(OF.gate_align_quality(self.world, ["root"], "root"), [])

    def test_good_and_edge_pass(self) -> None:
        """现有先验三场 0.169 / 0.270 / 0.354 必须全过 —— 闸不该把已验证合格的挡在外面。"""
        self.assertEqual(OF.gate_align_quality(self.world, ["good", "edge"], "root"), [])

    def test_bad_residual_rejected(self) -> None:
        p = OF.gate_align_quality(self.world, ["bad_resid", "mid_resid"], "root")
        self.assertEqual(len(p), 2)
        self.assertIn("1.220", p[0])
        self.assertIn("0.566", p[1])

    def test_few_holdout_rejected(self) -> None:
        """残差再小，留出 2 个的中位也没有统计力 ⇒ 不能放行。"""
        p = OF.gate_align_quality(self.world, ["few_holdout"], "root")
        self.assertEqual(len(p), 1)
        self.assertIn("2", p[0])

    def test_no_holdout_rejected(self) -> None:
        self.assertEqual(len(OF.gate_align_quality(self.world, ["no_holdout"], "root")), 1)

    def test_missing_alignment_rejected(self) -> None:
        """从来没对齐过的会话：位姿可能根本不在主 gauge 下。"""
        p = OF.gate_align_quality(self.world, ["never_aligned"], "root")
        self.assertEqual(len(p), 1)
        self.assertIn("对齐记录", p[0])

    def test_mixed_batch_reports_only_bad(self) -> None:
        p = OF.gate_align_quality(
            self.world, ["root", "good", "bad_resid", "no_holdout"], "root")
        self.assertEqual(len(p), 2, "根与合格场不该出现在问题列表里")

    def test_threshold_has_discriminating_power(self) -> None:
        """反向验证：阈值放大到荒谬值后，**阈值类**问题必须全部放行。

        ⇒ 证明拦截真的来自阈值，而不是"任何带 align 记录的都会被拒"这种假通过。
        只放受阈值控制的两类（残差超限、样本不足）；``no_holdout`` 不在此列，见下一条。
        """
        self.assertEqual(
            OF.gate_align_quality(self.world, ["bad_resid", "few_holdout"],
                                  "root", max_m=100.0, min_n=0),
            [], "放宽阈值后仍被拒 ⇒ 这条闸没有分辨力")

    def test_unverifiable_cannot_be_bought_off(self) -> None:
        """「无法验证」是硬拒，放宽阈值也买不通 —— 与「残差超限」是两类不同的问题。

        没有留出样本就是没有证据，调大阈值并不会让它变得有证据。若这条挂了，说明
        有人把 ``unverified`` 也塞进了阈值分支 ⇒ 就等于开了个后门。
        """
        p = OF.gate_align_quality(self.world, ["no_holdout"], "root",
                                  max_m=100.0, min_n=0)
        self.assertEqual(len(p), 1, "放宽阈值后 n=0 竟被放行 ⇒ 闸被开后门了")

    def test_default_threshold_matches_known_good(self) -> None:
        """默认阈值必须落在「已知合格 0.354」与「已知不合格 0.566」之间。"""
        self.assertGreater(OF.MAX_HOLDOUT_M, 0.354)
        self.assertLess(OF.MAX_HOLDOUT_M, 0.566)

    def test_orphan_align_without_merged_rejected(self) -> None:
        """只有 align_*.json、没有对应生效 merged_*.npz 时必须判缺失。"""
        xs = self.world / "xsession"
        self._put(xs, "orphan", 0.12, 20, write_merged=False, write_align=True)
        st, _med, _n = OF.session_align_quality(self.world, "orphan", "root")
        self.assertEqual(st, "missing")
        self.assertEqual(len(OF.gate_align_quality(self.world, ["orphan"], "root")), 1)

    def test_uses_only_active_merged_align_not_older_larger_n(self) -> None:
        """多份 merged 共存时只读 mtime 最新那份的同名 align_*.json，不挑旧表里样本更多的。"""
        xs = self.world / "xsession"
        self._put(xs, "multi", 0.05, 50, target="old_t", base_sid="root", mtime_ns=1_000_000_000)
        self._put(xs, "multi", 0.80, 6, target="new_t", base_sid="root", mtime_ns=2_000_000_000)
        st, med, n = OF.session_align_quality(self.world, "multi", "root")
        self.assertEqual((st, n), ("ok", 6))
        self.assertAlmostEqual(med, 0.80)
        self.assertEqual(len(OF.gate_align_quality(self.world, ["multi"], "root")), 1)

    def test_rejects_mismatched_base_sid_in_align_or_merged(self) -> None:
        """当前生效 merged 或其 align_*.json 的 base_sid 不一致时必须拒收。"""
        xs = self.world / "xsession"
        self._put(xs, "bad_j", 0.10, 30, target="t1", base_sid="root", mtime_ns=1_000_000_000)
        self._put(xs, "bad_j", 0.10, 10, target="t2", base_sid="other_root",
                  merged_base="root", mtime_ns=2_000_000_000)
        self.assertEqual(OF.session_align_quality(self.world, "bad_j", "root")[0], "missing")

        self._put(xs, "bad_m", 0.10, 10, target="t2", base_sid="root",
                  merged_base="other_root", mtime_ns=2_000_000_000)
        self.assertEqual(OF.session_align_quality(self.world, "bad_m", "root")[0], "missing")

    def test_active_merged_missing_align_ignores_stale_align(self) -> None:
        """最新 merged 缺同名 align_*.json 时，不能回退错读其他目标的旧 align_*.json。"""
        xs = self.world / "xsession"
        self._put(xs, "stale_only", 0.08, 40, target="old_t", base_sid="root", mtime_ns=1_000_000_000)
        self._put(xs, "stale_only", 0.08, 40, target="new_t", base_sid="root",
                  mtime_ns=2_000_000_000, write_align=False)
        self.assertEqual(OF.session_align_quality(self.world, "stale_only", "root")[0], "missing")

    def test_chained_alignment_with_matching_base_sid_passes(self) -> None:
        """链式对齐（C→B、B→root）只要同名 align 与 merged 的 base_sid 均为 root 即放行。"""
        xs = self.world / "xsession"
        self._put(xs, "chain_c", 0.22, 12, target="chain_b", base_sid="root")
        self.assertEqual(OF.gate_align_quality(self.world, ["chain_c"], "root"), [])


class WorldScaleGateTests(unittest.TestCase):
    """``check_world_scale``（LX-7）：复用 ``SCALE_REL_TOL``（1%），先验有限正数，超差拒绝混融。"""

    def test_missing_is_still_fatal(self) -> None:
        """缺 ws 或空映射 ⇒ 先验记不下基准尺度，仍然是致命错。"""
        fatal, _ws, _warn = OF.check_world_scale({"a": 0.755, "b": None})
        self.assertIsNotNone(fatal)
        self.assertIn("缺 world_scale", fatal)
        self.assertIsNotNone(OF.check_world_scale({})[0])

    def test_non_finite_or_non_positive_rejected(self) -> None:
        for bad in (0.0, -0.755, float("nan"), float("inf"), float("-inf"), True, "bad"):
            fatal, ws, _warn = OF.check_world_scale({"a": 0.755, "b": bad})
            self.assertIsNotNone(fatal, f"应拒绝非法 world_scale={bad!r}")
            self.assertTrue(math.isnan(ws))

    def test_consistent_is_clean(self) -> None:
        fatal, ws, warn = OF.check_world_scale({"a": 0.755, "b": 0.755})
        self.assertIsNone(fatal)
        self.assertIsNone(warn)
        self.assertAlmostEqual(ws, 0.755)

    def test_within_scale_rel_tol_passes(self) -> None:
        """浮点尾巴及 ≤ SCALE_REL_TOL（1%）的微小差异放行。"""
        for scales in ({"a": 0.755, "b": 0.7550069214836606}, {"a": 99.0, "b": 100.0}):
            fatal, ws, warn = OF.check_world_scale(scales)
            self.assertIsNone(fatal, f"容差内应放行：{scales}")
            self.assertIsNone(warn)
            self.assertTrue(math.isfinite(ws) and ws > 0.0)

    def test_exceeding_scale_rel_tol_rejected(self) -> None:
        """超过 SCALE_REL_TOL（如换 avatar 0.755 vs 0.840）必须拒绝并返 NaN。"""
        for scales in ({"a": 0.755, "b": 0.840}, {"a": 0.989, "b": 1.0}):
            fatal, ws, warn = OF.check_world_scale(scales)
            self.assertIsNotNone(fatal, f"超差应拒绝：{scales}")
            self.assertIsNone(warn)
            self.assertTrue(math.isnan(ws))

    def test_root_scale_is_reported(self) -> None:
        """容差内多会话返回有限正数基准 ws。"""
        fatal, ws, _warn = OF.check_world_scale({"a": 0.758, "b": 0.755, "c": 0.760})
        self.assertIsNone(fatal)
        self.assertTrue(np.isfinite(ws) and ws > 0.0)


class TablePosesTests(unittest.TestCase):
    """``table_poses``（LX-11）：raw 根会话返回 ``tab.get('base_sid') or sid``。"""

    def test_raw_session_returns_sid_as_base(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            world = Path(td)
            sdir = world / "sessions" / "root_s"
            sdir.mkdir(parents=True)
            np.savez(sdir / "poses.npz", ids=np.array([0], np.int64),
                     T_map=np.eye(4, dtype=np.float64)[None],
                     dist_m=np.array([0.0], np.float64))
            got = OF.table_poses(world, "root_s")
            self.assertIsNotNone(got)
            _poses, ids, _src, base = got
            self.assertEqual(ids, [0])
            self.assertEqual(base, "root_s")

    def test_raw_explicit_base_and_merged_without_base(self) -> None:
        stub_raw = {"ids": [0], "T_map": np.eye(4)[None], "source": "raw", "base_sid": "explicit"}
        with mock.patch.object(OF, "session_pose_table", return_value=stub_raw):
            self.assertEqual(OF.table_poses(Path("."), "s1")[3], "explicit")
        stub_merged_no_base = {"ids": [0], "T_map": np.eye(4)[None], "source": "merged", "base_sid": None}
        with mock.patch.object(OF, "session_pose_table", return_value=stub_merged_no_base):
            self.assertIsNone(OF.table_poses(Path("."), "s2")[3])


def _se3(yaw: float, tx: float, ty: float, tz: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[0, 3], T[1, 3], T[2, 3] = tx, ty, tz
    return T


def _floor_pts() -> np.ndarray:
    xs = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.73, np.float32)])


class TrailReplayTests(unittest.TestCase):
    """``LX-11``：5 个离线工具的 ``trail.T_dr`` 绝对位姿换算、异常跳过计数与 ``dist_m`` 读取。"""

    def test_offline_fusion_trail_relative_transform_and_skip(self) -> None:
        pts = _floor_pts()
        kf0_dr = _se3(0.4, 3.0, -2.0)
        kf0_map = _se3(-0.7, 10.0, 5.0)
        rel = _se3(0.1, 0.5, -0.25)
        trail_dr = kf0_dr @ rel
        expected = kf0_map @ rel
        buggy = kf0_map @ trail_dr
        self.assertGreater(float(np.linalg.norm(expected[:2, 3] - buggy[:2, 3])), 1.0)

        nan_T = np.eye(4, dtype=np.float64)
        nan_T[0, 3] = float("nan")
        with tempfile.TemporaryDirectory() as td:
            rec = Path(td)
            (rec / "kf").mkdir()
            np.savez(rec / "kf" / "000000.npz", pts=pts, T_dr=kf0_dr, T_map=kf0_map)
            np.savez(rec / "kf" / "000001.npz", pts=pts, T_dr=np.zeros((4, 4)), T_map=np.eye(4))
            np.savez(rec / "kf" / "000002.npz", pts=pts, T_dr=nan_T, T_map=np.eye(4))
            np.savez(rec / "kf" / "000003.npz", pts=pts, T_map=np.eye(4))
            events = [
                {"kind": "kf", "k": 0, "t": 0.0, "dist_m": 0.0},
                {"kind": "trail", "k": 0, "t": 0.1, "dist_m": 0.55, "T_dr": trail_dr.tolist()},
                {"kind": "trail", "k": 1, "t": 0.2, "dist_m": 0.6, "T_dr": np.eye(4).tolist()},
                {"kind": "trail", "k": 2, "t": 0.3, "dist_m": 0.7, "T_dr": np.eye(4).tolist()},
                {"kind": "trail", "k": 3, "t": 0.4, "dist_m": 0.8, "T_dr": np.eye(4).tolist()},
                {"kind": "trail", "k": 99, "t": 0.5, "dist_m": 0.9, "T_dr": np.eye(4).tolist()},
                {"kind": "trail", "k": 0, "t": 0.6, "dist_m": 1.0, "T_dr": None},
                {"kind": "trail", "k": 0, "t": 0.7, "dist_m": 1.1, "T_dr": nan_T.tolist()},
            ]
            (rec / "events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            agg = OF.aggregate(rec, "final", None, "rec", ray_clear=False)
            self.assertEqual(agg["trail_skipped"], 6)
            self.assertEqual(len(agg["traj"]), 2)
            np.testing.assert_allclose(agg["traj"][1], expected[:2, 3], atol=1e-9)

    def test_four_replay_tools_trail_transform_and_dist_m(self) -> None:
        from backend.nav_mapping import MapperConfig

        mg = _load_tool("mapping_gate.py", "mapping_gate_under_test")
        gp = _load_tool("grid_pose_ab.py", "grid_pose_ab_under_test")
        qa = _load_tool("q_tier_ab.py", "q_tier_ab_under_test")
        qb = _load_tool("q_tier_bench.py", "q_tier_bench_under_test")

        pts = _floor_pts()
        kf0_dr = _se3(0.5, 4.0, -3.0)
        kf0_map = _se3(-0.3, 12.0, -6.0)
        rel = _se3(0.15, 0.4, 0.2)
        trail_dr = kf0_dr @ rel
        expected_frame = kf0_map @ rel
        cfg = MapperConfig(ray_clear=False)

        with tempfile.TemporaryDirectory() as td:
            rec = Path(td)
            (rec / "kf").mkdir()
            np.savez(rec / "kf" / "000000.npz", pts=pts, T_dr=kf0_dr, T_map=kf0_map)
            np.savez(rec / "kf" / "000001.npz", pts=pts, T_dr=np.zeros((4, 4)), T_map=np.eye(4))
            events = [
                {"kind": "kf", "k": 0, "t": 1.0, "dist_m": 0.0},
                {"kind": "trail", "k": 0, "t": 1.1, "dist_m": 0.45, "T_dr": trail_dr.tolist()},
                {"kind": "kf", "k": 1, "t": 2.0, "osc": 1.5},
                {"kind": "trail", "k": 1, "t": 2.1, "dist_m": 1.8, "T_dr": np.eye(4).tolist()},
                {"kind": "trail", "k": 99, "t": 2.2, "dist_m": 2.0, "T_dr": np.eye(4).tolist()},
            ]
            (rec / "events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            for mod in (mg, qa):
                _ng, _tr, st, mapper = mod.replay(rec, cfg)
                self.assertEqual(st["trail_skipped"], 2)
                self.assertEqual(mapper._osc[0], 0.0)
                self.assertEqual(mapper._osc[1], 1.5)
                self.assertEqual(len(mapper._trail.get(0, ())), 1)
                t_rel, _r_rel, osc = mapper._trail[0][0]
                np.testing.assert_allclose(t_rel, rel[:2, 3], atol=1e-9)
                self.assertAlmostEqual(osc, 0.45)

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                _ng, _tr, mapper = gp.replay(rec, cfg, {0: kf0_map, 1: np.eye(4)})
            self.assertEqual(mapper._osc[0], 0.0)
            self.assertEqual(mapper._osc[1], 1.5)
            np.testing.assert_allclose(mapper._trail[0][0][0], rel[:2, 3], atol=1e-9)
            self.assertAlmostEqual(mapper._trail[0][0][2], 0.45)
            self.assertIn("skipped 2 trail", err_buf.getvalue())

            seen_trail: list[tuple[int, np.ndarray, float | None]] = []
            seen_kf_osc: list[tuple[int, float | None]] = []
            orig_add_trail = qb.KeyframeGridMapper.add_trail
            orig_add_kf = qb.KeyframeGridMapper.add_keyframe

            def _rec_trail(self_m, k, T, osc=None):
                seen_trail.append((int(k), np.asarray(T, float).copy(), osc))
                return orig_add_trail(self_m, k, T, osc)

            def _rec_kf(self_m, k, p, T, osc=None, t_s=None):
                seen_kf_osc.append((int(k), osc))
                return orig_add_kf(self_m, k, p, T, osc, t_s=t_s)

            with mock.patch.object(qb.KeyframeGridMapper, "add_trail", _rec_trail), \
                 mock.patch.object(qb.KeyframeGridMapper, "add_keyframe", _rec_kf):
                res = qb.run(rec, cfg, rebuild_every_kf=10)
            self.assertEqual(res["trail_skipped"], 2)
            self.assertEqual(seen_kf_osc, [(0, 0.0), (1, 1.5)])
            self.assertEqual(len(seen_trail), 1)
            self.assertEqual(seen_trail[0][0], 0)
            np.testing.assert_allclose(seen_trail[0][1], expected_frame, atol=1e-9)
            self.assertAlmostEqual(seen_trail[0][2], 0.45)


class AstarProbesTests(unittest.TestCase):
    """``[NEW-2]``：``mapping_gate.astar_probes`` 均匀覆盖 ``[0, last]`` 且无重复起点。"""

    def test_even_distinct_starts_and_short_dedup(self) -> None:
        mg = _load_tool("mapping_gate.py", "mapping_gate_under_test")

        class _StubGrid:
            meta = SimpleNamespace(world_scale=0.75)

            @staticmethod
            def plan(s, g):
                return SimpleNamespace(
                    accepted=True, reason="ok",
                    waypoints_xy_m=[s, g], length_m=1.0,
                    corridor_half_width_m=0.5, start_snapped_m=0.0,
                )

        for n, want_starts, want_goals in (
            (3014, [0, 984, 1968, 2953], [60, 1044, 2028, 3013]),
            (397, [0, 112, 224, 336], [60, 172, 284, 396]),
            (13, [0, 3, 6, 9], [3, 6, 9, 12]),
            (5, [0, 1, 2], [2, 3, 4]),
            (3, [0], [2]),
            (2, [], []),
        ):
            trail = [np.array([float(i), 0.0]) for i in range(n)]
            probes = mg.astar_probes(_StubGrid(), trail)
            starts = [p["start"] for p in probes]
            goals = [p["goal"] for p in probes]
            self.assertEqual(starts, want_starts, f"n={n}")
            self.assertEqual(goals, want_goals, f"n={n}")
            self.assertEqual(len(starts), len(set(starts)), f"n={n} 出现重复起点")


if __name__ == "__main__":
    unittest.main()
