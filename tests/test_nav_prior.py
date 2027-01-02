from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_grid import FREE, OCC, UNK, GridMeta, NavGrid
from neko_anyadance_body.backend.nav_mapping import KeyframeGridMapper, NavSession
from neko_anyadance_body.backend import nav_prior
from neko_anyadance_body.backend.nav_prior import (L_FREE, L_OCC, L_UNK, PriorConfig,
                                                   PriorConsumer, PriorMap, load_prior,
                                                   prior_dir, prior_meta, project_prior,
                                                   project_prior_tiles, write_prior)


def yaw(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def make_grid(shape=(40, 40), res=0.1, origin=(-2.0, -2.0), world_scale=1.0) -> NavGrid:
    """全 UNK 的三态图，默认与 ``sample_prior`` 同域（这样两边坐标能直接对着手算）。

    注意：``apply_into`` 收的是**追踪米**（与会话栅格同系），所以 world_scale 取 1 时
    世界米 == 追踪米，测试里的手算坐标不用再乘系数。
    """
    return NavGrid(np.full(shape, UNK, np.uint8), GridMeta(res, origin, world_scale))


def cell_of(ng: NavGrid, x: float, y: float) -> tuple[int, int]:
    """追踪米 → 格下标（与 ``PriorOverlay.apply_into`` 同一套取整，测试专用）。"""
    col = int(np.floor((x - ng.meta.origin_xy_m[0]) / ng.meta.resolution_m))
    rfb = int(np.floor((y - ng.meta.origin_xy_m[1]) / ng.meta.resolution_m))
    return ng.grid.shape[0] - 1 - rfb, col


#: ``sample_prior`` 里非 UNK 格的格心（追踪米，与世界系同值）—— 顺序 = ``np.argwhere`` 行序。
SAMPLE_XY = np.array([[-0.95, -0.95], [-0.85, -0.95], [-0.95, -0.85], [-0.85, -0.85], [0.05, -0.45]])


def sample_prior(labels: np.ndarray | None = None) -> PriorMap:
    """一张合成先验：origin (−2, −2)、res 0.1、行 = y、列 = x。"""
    if labels is None:
        labels = np.zeros((40, 40), np.uint8)
        labels[10:12, 10:12] = L_FREE      # 2×2 free
        labels[15, 20] = L_OCC             # 一个障碍格
    return PriorMap(labels=labels, origin_xy=np.array([-2.0, -2.0]), res_m=0.1, world_scale=1.0,
                    base_sid="ROOT", meta={"built_wall": 1.0}, path=Path("mem://prior.npz"))


class TestMemorySummaryExposesPriors(unittest.TestCase):
    """``/worldmodel/navmesh/memory`` 要带 ``priors``：面板/管理页靠它区分
    "没设世界身份" 与 "设了但那个世界还没固化先验"（两件事、两个动作）。"""

    def test_priors_map_present_and_reads_json_only(self) -> None:
        import json
        import types
        from neko_anyadance_body.backend.nav_memory import MemoryConfig, NavMemoryStore, world_dir_name
        from neko_anyadance_body.backend.service import BackendService

        with tempfile.TemporaryDirectory() as tmp:
            store = NavMemoryStore(Path(tmp), MemoryConfig())
            wdir = store.root / world_dir_name("wrld_x")
            wdir.mkdir(parents=True)
            (wdir / "world.json").write_text(json.dumps({"world_key": "wrld_x"}), encoding="utf-8")
            write_prior(wdir, np.array([[L_FREE, L_OCC]], np.uint8), (0.0, 0.0), 0.1,
                        world_scale=0.755, base_sid="ROOT")
            (wdir / "prior" / "prior.npz").unlink()          # 只剩 json 也要报得出来

            svc = BackendService.__new__(BackendService)      # 只测这一段组合，不启整套运行时
            svc.navmesh_memory = store
            svc.world_model = types.SimpleNamespace(identity=lambda: {"world_key": None})
            out = svc.navmesh_memory_summary()
        self.assertIn("priors", out)
        got = out["priors"][wdir.name]
        self.assertEqual((got["free_cells"], got["occ_cells"]), (1, 1))
        self.assertEqual(got["base_sid"], "ROOT")


class TestWriteLoad(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wdir = Path(self._tmp.name) / "wrld_x"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_roundtrip_and_counts(self) -> None:
        lab = np.zeros((20, 30), np.uint8)
        lab[2:5, 3:6] = L_FREE
        lab[10, 10] = L_OCC
        path = write_prior(self.wdir, lab, (-1.0, -2.0), 0.1, world_scale=0.755, base_sid="BASE",
                           meta={"tool": "t"})
        self.assertTrue(path.is_file())
        p, why = load_prior(self.wdir)
        self.assertEqual(why, "")
        assert p is not None
        self.assertEqual(p.labels.shape, (20, 30))
        self.assertTrue(np.array_equal(p.labels, lab))
        self.assertAlmostEqual(p.res_m, 0.1)
        self.assertAlmostEqual(p.world_scale, 0.755)
        self.assertEqual(p.base_sid, "BASE")
        self.assertEqual(p.meta["tool"], "t")
        self.assertEqual(p.meta["counts"], {"free": 9, "occ": 1, "unknown": 590})
        # 临时文件不残留（原子写的中间态只在 replace 前存在）
        names = sorted(f.name for f in prior_dir(self.wdir).iterdir())
        self.assertEqual(names, ["prior.json", "prior.npz"])

    def test_missing_is_no_prior(self) -> None:
        self.assertEqual(load_prior(self.wdir), (None, "no_prior"))
        prior_dir(self.wdir).mkdir(parents=True)
        (prior_dir(self.wdir) / "prior.npz").write_bytes(b"")
        self.assertEqual(load_prior(self.wdir), (None, "no_prior"))   # json 缺 ⇒ 成对不成立

    def test_prior_meta_reads_json_only(self) -> None:
        """``prior_meta``：只读 prior.json 摘要（给管理页/面板说"这个世界的先验在不在"）。

        它必须**不碰 npz** —— 所以 npz 故意删掉后仍要能报出格子数与固化时间。
        """
        self.assertIsNone(prior_meta(self.wdir), "没固化过 ⇒ 没有")
        write_prior(self.wdir, np.array([[L_FREE, L_OCC]], np.uint8), (-1.0, -2.0), 0.1,
                    world_scale=0.755, base_sid="BASE",
                    meta={"sessions": [{"sid": "S1"}, {"sid": "S2"}]})
        (prior_dir(self.wdir) / "prior.npz").unlink()               # 只剩 json
        got = prior_meta(self.wdir)
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual((got["free_cells"], got["occ_cells"]), (1, 1))
        self.assertEqual(got["base_sid"], "BASE")
        self.assertEqual(got["sessions"], ["S1", "S2"])
        self.assertTrue(got["built_at"], "要给「哪天固化的」，否则没法判断新旧")
        (prior_dir(self.wdir) / "prior.json").write_text('{"schema": 99}', encoding="utf-8")
        self.assertIsNone(prior_meta(self.wdir), "schema 不认识 ⇒ 说没有，不猜")

    def test_pair_mismatch_refused(self) -> None:
        lab = np.zeros((4, 4), np.uint8)
        write_prior(self.wdir, lab, (0.0, 0.0), 0.1, world_scale=1.0, base_sid="B")
        jp = prior_dir(self.wdir) / "prior.json"
        doc = json.loads(jp.read_text(encoding="utf-8"))
        doc["built_wall"] = float(doc["built_wall"]) + 1.0     # 模拟读到"新 npz + 旧 json"
        jp.write_text(json.dumps(doc), encoding="utf-8")
        self.assertEqual(load_prior(self.wdir), (None, "pair_mismatch"))

    def test_bad_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            write_prior(self.wdir, np.full((3, 3), 7, np.uint8), (0, 0), 0.1, world_scale=1.0, base_sid="B")
        with self.assertRaises(ValueError):
            write_prior(self.wdir, np.zeros((3, 3), np.uint8), (0, 0), 0.0, world_scale=1.0, base_sid="B")
        with self.assertRaises(ValueError):
            write_prior(self.wdir, np.zeros((3,), np.uint8), (0, 0), 0.1, world_scale=1.0, base_sid="B")

    def test_write_prior_unique_tmp_fsync_retry_and_commit_order(self) -> None:
        lab0 = np.full((2, 2), L_FREE, np.uint8)
        lab1 = np.full((2, 2), L_OCC, np.uint8)
        write_prior(self.wdir, lab0, (0.0, 0.0), 0.1, world_scale=0.755, base_sid="OLD")

        real_replace = os.replace
        seen: list[tuple[Path, Path]] = []
        committed: list[str] = []
        failures_left = {"prior.npz": 2, "prior.json": 1}

        def flaky_replace(src, dst):
            sp, dp = Path(src), Path(dst)
            seen.append((sp, dp))
            if failures_left.get(dp.name, 0) > 0:
                failures_left[dp.name] -= 1
                raise PermissionError(5, "Access is denied")
            real_replace(src, dst)
            committed.append(dp.name)

        with (mock.patch("neko_anyadance_body.backend.nav_memory.os.fsync") as m_fsync,
              mock.patch("neko_anyadance_body.backend.nav_memory.os.replace", side_effect=flaky_replace),
              mock.patch("neko_anyadance_body.backend.nav_memory.time.sleep")):
            write_prior(self.wdir, lab1, (1.0, 2.0), 0.1, world_scale=0.755, base_sid="NEW")

        self.assertGreaterEqual(m_fsync.call_count, 2)
        self.assertEqual(committed, ["prior.npz", "prior.json"])
        for sp, dp in seen:
            self.assertNotEqual(sp.name, dp.name + ".tmp")
            self.assertIn(f".tmp.{os.getpid()}.", sp.name)
        self.assertEqual(list(prior_dir(self.wdir).glob("*.tmp*")), [])
        p, why = load_prior(self.wdir)
        self.assertEqual(why, "")
        assert p is not None
        self.assertEqual(p.base_sid, "NEW")
        self.assertTrue(np.array_equal(p.labels, lab1))

    def test_write_prior_cleans_up_tmp_and_preserves_old_on_failure(self) -> None:
        lab0 = np.full((2, 2), L_FREE, np.uint8)
        lab1 = np.full((2, 2), L_OCC, np.uint8)
        write_prior(self.wdir, lab0, (0.0, 0.0), 0.1, world_scale=0.755, base_sid="OLD")

        # 1) meta 不可序列化：在替换 prior.npz 之前即失败，旧先验完好无损
        with self.assertRaises(TypeError):
            write_prior(self.wdir, lab1, (0.0, 0.0), 0.1, world_scale=0.755, base_sid="NEW",
                        meta={"bad": object()})
        p, why = load_prior(self.wdir)
        self.assertEqual(why, "")
        assert p is not None
        self.assertEqual(p.base_sid, "OLD")
        self.assertEqual(list(prior_dir(self.wdir).glob("*.tmp*")), [])

        # 2) prior.npz 持续 PermissionError：清理唯一 tmp 且保留旧配对
        with (mock.patch("neko_anyadance_body.backend.nav_memory.os.replace",
                         side_effect=PermissionError(5, "locked")),
              mock.patch("neko_anyadance_body.backend.nav_memory.time.sleep")):
            with self.assertRaises(PermissionError):
                write_prior(self.wdir, lab1, (0.0, 0.0), 0.1, world_scale=0.755, base_sid="NEW")
        self.assertEqual(list(prior_dir(self.wdir).glob("*.tmp*")), [])
        p, why = load_prior(self.wdir)
        self.assertEqual(why, "")
        assert p is not None
        self.assertEqual(p.base_sid, "OLD")

        # 3) 写出中途 BaseException：清理唯一 tmp 且保留旧配对
        with mock.patch("neko_anyadance_body.backend.nav_memory.np.savez_compressed",
                        side_effect=KeyboardInterrupt("abort")):
            with self.assertRaises(KeyboardInterrupt):
                write_prior(self.wdir, lab1, (0.0, 0.0), 0.1, world_scale=0.755, base_sid="NEW")
        self.assertEqual(list(prior_dir(self.wdir).glob("*.tmp*")), [])
        p, why = load_prior(self.wdir)
        self.assertEqual(why, "")
        assert p is not None
        self.assertEqual(p.base_sid, "OLD")

        # 4) prior.json replace 失败（prior.npz 已落新代）：清理 tmp 且 built_wall 拦下错代
        real_replace = os.replace

        def fail_json(src, dst):
            if Path(dst).name == "prior.json":
                raise PermissionError(5, "json locked")
            return real_replace(src, dst)

        with (mock.patch("neko_anyadance_body.backend.nav_memory.os.replace", side_effect=fail_json),
              mock.patch("neko_anyadance_body.backend.nav_memory.time.sleep"),
              mock.patch.object(nav_prior.time, "time", return_value=float(p.meta["built_wall"]) + 10.0)):
            with self.assertRaises(PermissionError):
                write_prior(self.wdir, lab1, (0.0, 0.0), 0.1, world_scale=0.755, base_sid="NEW")
        self.assertEqual(list(prior_dir(self.wdir).glob("*.tmp*")), [])
        self.assertEqual(load_prior(self.wdir), (None, "pair_mismatch"))

    def test_load_prior_and_meta_handle_corrupt_npz_and_non_dict_json(self) -> None:
        write_prior(self.wdir, np.full((2, 2), L_OCC, np.uint8), (0.0, 0.0), 0.1,
                    world_scale=0.755, base_sid="ROOT")
        jp = prior_dir(self.wdir) / "prior.json"
        npz_p = prior_dir(self.wdir) / "prior.npz"
        valid_json = jp.read_text(encoding="utf-8")

        for bad_json in ("null", "[]", "123", '"str"', "{bad", '{"schema": null}'):
            jp.write_text(bad_json, encoding="utf-8")
            p, why = load_prior(self.wdir)
            self.assertIsNone(p, bad_json)
            self.assertTrue(why.startswith("unreadable:"), (bad_json, why))
            self.assertIsNone(prior_meta(self.wdir), bad_json)

        jp.write_text('{"schema": 1, "built_wall": null}', encoding="utf-8")
        p, why = load_prior(self.wdir)
        self.assertIsNone(p)
        self.assertEqual(why, "unreadable:TypeError")

        jp.write_text(valid_json, encoding="utf-8")
        for raw in (b"PK\x03\x04truncated", b""):
            npz_p.write_bytes(raw)
            p, why = load_prior(self.wdir)
            self.assertIsNone(p, raw)
            self.assertTrue(why.startswith("unreadable:"), (raw, why))

        for exc_type in (zipfile.BadZipFile, zlib.error, EOFError):
            with mock.patch.object(nav_prior.np, "load", side_effect=exc_type("corrupt")):
                p, why = load_prior(self.wdir)
            self.assertIsNone(p, exc_type)
            self.assertEqual(why, f"unreadable:{exc_type.__name__}")


class TestProjectOverlay(unittest.TestCase):
    def test_identity_overlay_and_live_wins(self) -> None:
        prior = sample_prior()
        ovl = project_prior(prior, np.eye(2), np.zeros(2))
        ng = make_grid()
        # live 已看的格：先验不许动（把先验唯一的 OCC 格先画成 live FREE）
        r, c = cell_of(ng, *SAMPLE_XY[4])
        ng.grid[r, c] = FREE
        st = ovl.apply_into(ng)
        self.assertEqual(st["cells"], 5)
        self.assertEqual(st["in_crop"], 5)
        self.assertEqual(st["out_crop"], 0)
        self.assertEqual(st["applied_free"], 4)
        self.assertEqual(st["applied_occ"], 0)    # 唯一的 OCC 格被 live FREE 挡住
        self.assertEqual(st["skipped_known"], 1)
        self.assertEqual(ng.grid[r, c], FREE)
        self.assertEqual(int((ng.grid == FREE).sum()), 5)
        self.assertEqual(int((ng.grid == OCC).sum()), 0)
        self.assertEqual(int((ng.grid == UNK).sum()), ng.grid.size - 5)
        # applied_mask = "真写进栅格的那几格"，是 `prior` 图层区分"先验补的/live 自己的"的判据
        self.assertEqual(ovl.applied_mask.shape, ovl.labels.shape)
        self.assertEqual(int(ovl.applied_mask.sum()), 4)
        self.assertFalse(bool(ovl.applied_mask[4]), "被 live 挡下的那格不许记成已采纳")

    def test_rotation_places_prior_in_session_frame(self) -> None:
        # 世界系里一个障碍格：格心 (−0.95, 0.05)。gauge = 绕 z 转 +90°（p_world = R2·p_sess）：
        # 会话帧里它应在 R2.T @ (−0.95, 0.05) = (0.05, 0.95)（R2.T = [[0,1],[−1,0]]）。
        lab = np.zeros((40, 40), np.uint8)
        lab[20, 10] = L_OCC
        prior = sample_prior(lab)
        r2 = yaw(90.0)[:2, :2]
        ovl = project_prior(prior, r2, np.zeros(2))
        self.assertTrue(np.allclose(ovl.xy_session[0], r2.T @ np.array([-0.95, 0.05]), atol=1e-9))
        ng = make_grid()
        ovl.apply_into(ng)
        r, c = cell_of(ng, 0.05, 0.95)
        self.assertEqual(ng.grid[r, c], OCC)
        self.assertEqual(int((ng.grid == OCC).sum()), 1)

    def test_walked_corridor_blocks_prior_obstacle(self) -> None:
        lab = np.zeros((40, 40), np.uint8)
        lab[15, 20] = L_OCC
        prior = sample_prior(lab)
        ovl = project_prior(prior, np.eye(2), np.zeros(2))
        ng = make_grid()
        # 身体走线穿过该格（追踪米折线；本测试 world_scale=1）
        x, y = SAMPLE_XY[4]
        walked = [np.array([[x - 0.5, y], [x + 0.5, y]])]
        st = ovl.apply_into(ng, walked)
        self.assertEqual(st["blocked_walked"], 1)
        self.assertEqual(st["applied_occ"], 0)
        self.assertEqual(int((ng.grid == OCC).sum()), 0)

    def test_out_of_crop_counted(self) -> None:
        lab = np.zeros((4, 4), np.uint8)
        lab[0, 0] = L_OCC
        prior = sample_prior(lab)
        ovl = project_prior(prior, np.eye(2), np.zeros(2))
        ng = make_grid(shape=(5, 5), origin=(10.0, 10.0))       # 图离先验很远
        st = ovl.apply_into(ng)
        self.assertEqual(st["out_crop"], 1)
        self.assertEqual(st["applied_occ"], 0)


THETA = 0.0          # 先验测试用的真值 gauge：会话 → 世界（保持纯平移，便于手算）
T_TRUE = np.array([1.5, -0.7])


def synth(n: int, *, noise: float = 0.0, seed: int = 3, theta: float = THETA,
          t_true: np.ndarray = T_TRUE, center: tuple[float, float] = (0.0, 0.0), k0: int = 0):
    """构造与真值 gauge 一致的约束集（noise=0 ⇒ ``estimate_gauge`` 应逐位恢复）。

    ``theta``：该批约束的真值 yaw（弧度）。**同一场会话里前后两半给不同的 theta 就是在模拟
    "会话帧随时间长转"** —— 2026-10-06 live 那场就是这么坏掉的（见 ``_cross_check``）。

    ``center``：这批约束的新帧 xy 中心（会话帧）—— 分片测试靠它把两批约束放到空间两端，
    模拟"这一片对准了、那一片没对准"的局部形变。
    ``k0``：new/old 关键帧编号起点 —— 多批合并时避免编号撞车。

    返回 (recs, poses_new, poses_old)：new 位姿在会话帧、old 位姿在"旧会话表所在系"
    （即先验所在世界系）。
    """
    rng = np.random.default_rng(seed)
    g3 = yaw(np.degrees(theta))
    r2 = g3[:2, :2]
    poses_new: dict[int, np.ndarray] = {}
    poses_old: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    recs = []
    for i in range(n):
        p_n = np.asarray(center, np.float64) + np.array([rng.uniform(-3, 3), rng.uniform(-3, 3)])
        r_n = yaw(rng.uniform(-180, 180))
        p_o = np.array([rng.uniform(-3, 3), rng.uniform(-3, 3)])
        r_o = yaw(rng.uniform(-180, 180))
        p_pred = r2 @ p_n + np.asarray(t_true) + np.array([noise * (1 if i % 2 else -1), 0.0])
        T = np.eye(4)
        T[:3, :3], T[:2, 3] = r_n, p_n
        poses_new[k0 + i] = T
        poses_old[("OLD", k0 + i)] = (r_o, p_o)
        recs.append({"new_sid": "NEW", "new_kf": k0 + i, "old_sid": "OLD", "old_kf": k0 + i,
                     "inliers": 40,
                     "t_ab": (r_o.T @ np.array([p_pred[0], p_pred[1], 0.0])
                              - r_o.T @ np.array([p_o[0], p_o[1], 0.0])).tolist(),
                     "R_ab": (r_o.T @ g3 @ r_n).tolist()})
    return recs, poses_new, poses_old


class TestPriorConsumer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wdir = Path(self._tmp.name) / "wrld_x"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_sample(self, *, world_scale: float = 0.755, base_sid: str = "ROOT") -> None:
        write_prior(self.wdir, sample_prior().labels, (-2.0, -2.0), 0.1,
                    world_scale=world_scale, base_sid=base_sid)

    def consumer(self, poses_new, poses_old, *, bases: dict | None = None,
                 world_scale: float = 0.755, inject_free: bool = False) -> PriorConsumer:
        return PriorConsumer(
            PriorConfig(inject_free=inject_free), self.wdir, world_scale=world_scale,
            pose_of=lambda k: poses_new.get(int(k)),
            pose_of_old=lambda sid, kf: poses_old.get((str(sid), int(kf))),
            table_base=lambda sid: (bases or {}).get(str(sid), "ROOT"))

    def test_no_prior_file(self) -> None:
        recs, pn, po = synth(12)
        c = self.consumer(pn, po)
        c.add_constraints(recs)
        self.assertIsNone(c.overlay())
        self.assertEqual(c.status()["state"], "no_prior")
        self.assertIsNotNone(c.status()["gauge"])                 # gauge 照算，只是没图可注入

    def test_world_scale_mismatch_refused(self) -> None:
        self.write_sample(world_scale=0.9)
        recs, pn, po = synth(12)
        c = self.consumer(pn, po, world_scale=0.755)
        c.add_constraints(recs)
        self.assertIsNone(c.overlay())
        self.assertEqual(c.status()["state"], "world_scale_mismatch")

    def test_world_scale_float_tail_within_rel_tol_accepted(self) -> None:
        recs, pn, po = synth(12)
        for ws_prior, ws_live in ((0.755, 0.75500692), (0.75500692, 0.755)):
            with self.subTest(ws_prior=ws_prior, ws_live=ws_live):
                self.write_sample(world_scale=ws_prior)
                c = self.consumer(pn, po, world_scale=ws_live)
                c.add_constraints(recs)
                self.assertIsNotNone(c.overlay())
                self.assertEqual(c.status()["state"], "ok")

    def test_world_scale_over_rel_tol_and_invalid_rejected(self) -> None:
        recs, pn, po = synth(12)
        self.write_sample(world_scale=0.755)
        for ws_live in (0.85, 0.0, -0.755, float("nan"), float("inf")):
            with self.subTest(ws_prior=0.755, ws_live=ws_live):
                c = self.consumer(pn, po, world_scale=ws_live)
                c.add_constraints(recs)
                self.assertIsNone(c.overlay())
                self.assertEqual(c.status()["state"], "world_scale_mismatch")
        self.write_sample(world_scale=float("inf"))
        for ws_live in (0.755, float("inf")):
            with self.subTest(ws_prior=float("inf"), ws_live=ws_live):
                c = self.consumer(pn, po, world_scale=ws_live)
                c.add_constraints(recs)
                self.assertIsNone(c.overlay())
                self.assertEqual(c.status()["state"], "world_scale_mismatch")

    def test_too_few_constraints(self) -> None:
        self.write_sample()
        recs, pn, po = synth(5)
        c = self.consumer(pn, po)
        c.add_constraints(recs)
        self.assertIsNone(c.overlay())
        self.assertEqual(c.status()["state"], "gauge_too_few")

    def test_ok_projects_with_recovered_gauge(self) -> None:
        self.write_sample()
        recs, pn, po = synth(12)
        c = self.consumer(pn, po, inject_free=True)
        c.add_constraints(recs)
        ovl = c.overlay()
        self.assertIsNotNone(ovl)
        st = c.status()
        self.assertEqual(st["state"], "ok")
        self.assertEqual(st["gauge"]["n_inlier"], 12)
        self.assertLess(st["gauge"]["pos_med_m"], 1e-6)
        self.assertEqual(st["prior"]["base_sid"], "ROOT")
        # 投影用恢复出的 gauge：格心 = 世界格心 − t_G（θ=0）
        assert ovl is not None
        self.assertTrue(np.allclose(ovl.xy_session, SAMPLE_XY - T_TRUE, atol=1e-9))
        ng = make_grid(shape=(60, 60), origin=(-4.0, -4.0))
        info = ovl.apply_into(ng)
        self.assertEqual(info["applied_free"], 4)
        self.assertEqual(info["applied_occ"], 1)
        self.assertEqual((c.status()["applied"] or {})["applied_occ"], 1)

    def test_pos_residual_gate(self) -> None:
        self.write_sample()
        # strict_tol=True 下 estimate_gauge 的 pos_tol_m=0.5 严格收紧：
        # ±0.25 m（<=0.5）全部保留为内点，pos_med=0.25 > max_pos_med_m=0.1 ⇒ 诚实触发 gauge_pos_residual。
        recs, pn, po = synth(12, noise=0.25)
        c = PriorConsumer(
            PriorConfig(max_pos_med_m=0.1), self.wdir, world_scale=0.755,
            pose_of=lambda k: pn.get(int(k)),
            pose_of_old=lambda sid, kf: po.get((str(sid), int(kf))),
            table_base=lambda _sid: "ROOT")
        c.add_constraints(recs)
        self.assertIsNone(c.overlay())
        st = c.status()
        self.assertEqual(st["state"], "gauge_pos_residual")
        self.assertEqual(st["tiles"]["ok"], 0)
        self.assertGreaterEqual(st["tiles"]["rejects"].get("pos_residual", 0), 1)

    def test_symmetric_bimodal_cluster_rejected_by_inlier_frac(self) -> None:
        """6/12 对称 ±2 m 双簇在 strict_tol=True 下锁定 6/12（pos_med=0, frac=0.5），
        须由 min_inlier_frac / tile_min_inlier_frac=0.6 诚实拒掉，而非放宽 estimate_gauge 容差。"""
        self.write_sample()
        recs, pn, po = synth(12, noise=2.0)
        c_def = self.consumer(pn, po)
        # 默认 tile_min_inlier_frac=0.6：分片直接拒掉 6/12（0.5 < 0.6）
        xy = c_def._new_xy(recs)
        assert xy is not None
        tiles, why = c_def._tile_gauges(recs, xy)
        self.assertEqual(tiles, {})
        self.assertGreaterEqual(why.get("inlier_frac", 0), 1)
        # 全局 min_inlier_frac=0.6 时整条链拒绝（全局 gauge_inlier_frac，分片同样报 inlier_frac）
        c_strict = PriorConsumer(
            PriorConfig(min_inlier_frac=0.6), self.wdir, world_scale=0.755,
            pose_of=lambda k: pn.get(int(k)),
            pose_of_old=lambda sid, kf: po.get((str(sid), int(kf))),
            table_base=lambda _sid: "ROOT")
        c_strict.add_constraints(recs)
        self.assertIsNone(c_strict.overlay())
        st = c_strict.status()
        self.assertEqual(st["state"], "gauge_inlier_frac")
        self.assertEqual(st["tiles"]["ok"], 0)
        self.assertGreaterEqual(st["tiles"]["rejects"].get("inlier_frac", 0), 1)

    def test_time_drifting_frame_is_refused(self) -> None:
        """**live 那个 bug 的回归**：会话帧随时间在转时，前后半各估的 gauge 对不上 ⇒ 不许注入。

        2026-10-06 实况：16 条约束时池化残差全过闸（pos 0.39 m / rot 1.8°，两组**交错**子集
        也一致 0.375 m / 2.3°），但那个 gauge 的 yaw 是 2.4°、全场 161 条给的是 8.6° ——
        先验按错 6° 的变换画了满屏废图，约束攒多后闸门改判拒绝、地图自己"恢复"。
        """
        self.write_sample()
        a, pn_a, po_a = synth(10, theta=0.0, seed=11)
        b, pn_b, po_b = synth(10, theta=math.radians(6.0), seed=12)   # 后半段整体转了 6°
        pn = {**pn_a, **{k + 100: v for k, v in pn_b.items()}}
        po = {**po_a, **{(s, k + 100): v for (s, k), v in po_b.items()}}
        recs = a + [{**c, "new_kf": c["new_kf"] + 100, "old_kf": c["old_kf"] + 100} for c in b]
        c = self.consumer(pn, po)
        c.add_constraints(recs)
        self.assertIsNone(c.overlay(), "会话帧在漂移时不许注入先验")
        st = c.status()
        self.assertIn(st["state"], {"gauge_unstable", "gauge_inlier_frac", "gauge_pos_residual"}, st)
        self.assertIsNotNone(st["split"], "交叉验证的数字要进 status（现场可核对）")
        assert st["split"] is not None
        self.assertGreater(st["split"]["yaw_deg"], 2.5, f"前后半 yaw 差应被看见：{st['split']}")

    def test_cross_check_passes_when_frame_is_consistent(self) -> None:
        self.write_sample()
        recs, pn, po = synth(20)
        c = self.consumer(pn, po)
        c.add_constraints(recs)
        self.assertIsNotNone(c.overlay())
        st = c.status()
        self.assertEqual(st["state"], "ok")
        self.assertLess(st["split"]["m"], 0.05, st["split"])
        self.assertLess(st["split"]["yaw_deg"], 0.5, st["split"])

    # ---- 核心 vs 散兵（2026-10-06 live 052927 的形状）----
    def test_gate_speaks_only_about_the_core(self) -> None:
        """闸门口径回归：占比 / 跨度只谈**内点核心**，外点不参与否决。

        live 052927：池 31 条、核心 8 条（残差 0.345 m / 2.56°、核心横跨 50 m 里 49.9 m、
        前后半 0.39 m / 1.96°）—— 旧口径被"8/31 = 0.26 < 0.5"卡死，地图永远恢复不了。
        散兵（会话帧局部形变）已经被 IRLS 剔掉，不该再否决一次。
        """
        self.write_sample()
        c = self.consumer({}, {})
        g = {"n": 31, "n_inlier": 8, "pos_med": 0.345, "rot_med": 2.56}
        wide = [{"new_dist_m": float(i) * 1.6} for i in range(31)]      # 命中区间 0–48 m
        core = [wide[i] for i in (0, 1, 2, 3, 28, 29, 30)]             # 核心横跨整段
        c._core_span = c._core_span_frac(wide, core)
        self.assertAlmostEqual(c._core_span, 1.0, places=3)
        self.assertEqual(c._gate(g, wide, core), "", "核心占比 0.26 也要放行")
        # 核心只挤在命中区间的一小段 ⇒ gauge 只在那儿成立
        local = [wide[0], wide[1], wide[2]]
        c._core_span = c._core_span_frac(wide, local)
        self.assertLess(c._core_span, 0.5)
        self.assertEqual(c._gate(g, wide, local), "gauge_core_local")
        # 池子很大而核心极小 ⇒ 占比闸仍在（防"上千条里挑出 8 条"）
        g_big = {"n": 200, "n_inlier": 8, "pos_med": 0.2, "rot_med": 1.0}
        c._core_span = 0.9
        self.assertEqual(c._gate(g_big, [{"new_dist_m": float(i)} for i in range(200)],
                                 [{"new_dist_m": float(i)} for i in range(8)]), "gauge_inlier_frac")

    def test_record_without_new_dist_skips_the_span_gate(self) -> None:
        """老 jsonl / 假约束没有 ``new_dist_m`` ⇒ 这条闸不适用（不猜，不误杀）。"""
        self.write_sample()
        recs, pn, po = synth(12)
        c = self.consumer(pn, po)
        c.add_constraints(recs)
        self.assertIsNotNone(c.overlay())
        self.assertEqual(c.status()["state"], "ok")
        self.assertIsNone(c.status()["core"]["span_frac"])

    def test_frame_root_mismatch_refused(self) -> None:
        self.write_sample(base_sid="ROOT")
        recs, pn, po = synth(12)
        c = self.consumer(pn, po, bases={"OLD": "OTHER"})     # 旧会话表在另一棵树 ⇒ 绝不混 gauge
        c.add_constraints(recs)
        self.assertIsNone(c.overlay())
        self.assertEqual(c.status()["state"], "frame_mismatch")
        self.assertEqual(c.status()["n_constraints"], 12)

    def test_map_moved_reestimates_gauge(self) -> None:
        self.write_sample()
        recs, pn, po = synth(12)
        c = self.consumer(pn, po)
        c.add_constraints(recs)
        ovl0 = c.overlay()
        assert ovl0 is not None
        before = ovl0.xy_session.copy()
        delta = np.array([0.5, 0.2])
        for T in pn.values():                                # 模拟回环：会话帧全表平移
            T[:2, 3] = T[:2, 3] + delta
        c.note_map_moved()
        ovl1 = c.overlay()
        assert ovl1 is not None
        self.assertTrue(np.allclose(ovl1.xy_session, before + delta, atol=1e-9))
        self.assertEqual(c.status()["state"], "ok")


class TestSessionHook(unittest.TestCase):
    def test_session_consumes_overlay_before_build(self) -> None:
        """NavSession：先验在 build 之前叠进栅格，且先验覆盖区被并进裁剪范围（扩边）。"""
        mapper = KeyframeGridMapper()
        rng = np.random.default_rng(5)
        pts = np.column_stack([rng.uniform(-0.3, 0.3, 400), rng.uniform(-0.3, 0.3, 400),
                               -1.73 + rng.uniform(-0.02, 0.02, 400)]).astype(np.float32)
        mapper.add_keyframe(0, pts, np.eye(4))
        lab = np.zeros((40, 40), np.uint8)
        lab[15, 20] = L_OCC                 # 世界 (0.05, −0.45)：live 视距内
        lab[35, 35] = L_FREE                # 世界 (1.55, 1.55)：live 视距之外，靠扩边进图
        prior = sample_prior(lab)
        ovl = project_prior(prior, np.eye(2), np.zeros(2))
        s = NavSession(mapper, prior=lambda: ovl)
        res = s.compute({"state": "localized", "xy": (0.0, 0.0)}, s.snapshot())
        ng = res["ng"]
        self.assertIsNotNone(res["info"].get("prior"))
        self.assertEqual(res["info"]["prior"]["applied_occ"], 1)
        r, c = cell_of(ng, 1.55, 1.55)
        self.assertTrue(ng.inside((r, c)), "先验四角没并进裁剪范围")
        self.assertEqual(ng.grid[r, c], FREE)
        r, c = cell_of(ng, *SAMPLE_XY[4])
        self.assertEqual(ng.grid[r, c], OCC)
        # build 照常跑（先验障碍格不许进可走区）
        self.assertIn("walkable_center_m2", res["info"]["grid"])
        self.assertFalse(ng.center[r, c])

    def test_session_without_prior_unchanged(self) -> None:
        mapper = KeyframeGridMapper()
        rng = np.random.default_rng(6)
        pts = np.column_stack([rng.uniform(-0.3, 0.3, 400), rng.uniform(-0.3, 0.3, 400),
                               -1.73 + rng.uniform(-0.02, 0.02, 400)]).astype(np.float32)
        mapper.add_keyframe(0, pts, np.eye(4))
        s = NavSession(mapper)
        res = s.compute({"state": "localized", "xy": (0.0, 0.0)}, s.snapshot())
        self.assertNotIn("prior", res["info"])
        self.assertFalse((res["ng"].grid == OCC).any())


# 分片降级档（2026-10-06）：全局一个刚体对不上整张图时，改按片各自估 gauge。
# A 片中心取 (−4,−4)：先验非 UNK 格投影后正好落在它里面（会话帧 ≈ (−2.5…−1.4, −0.3…0.8)）；
# B 片放在 20 m 外，真值 gauge 差 1.5 m ⇒ 全局拟合出来的刚体两边都不贴。
CLUSTER_A = (-4.0, -4.0)
CLUSTER_B = (12.0, 12.0)
T_B = T_TRUE + np.array([1.5, 0.0])


def two_clusters(n: int = 8, n_b: int | None = None, noise: float = 0.0, *, a_weight: int = 1):
    """两片各自自洽、彼此不一致的约束集（模拟会话帧的局部形变，附顺序 new_dist_m）。

    等权时两片的初始残差都是 0.75 m，浮点舍入会影响分位数筛选。
    测试局部核心时取 3:1，让 A 的初始残差为 0.375 m，稳定落在 0.5 m 容差内。
    """
    nb = n if n_b is None else n_b
    ra, pna, poa = synth(n, center=CLUSTER_A, t_true=T_TRUE, k0=0, noise=noise)
    rb, pnb, pob = synth(nb, center=CLUSTER_B, t_true=T_B, k0=n, noise=noise)
    for i, rec in enumerate(ra):
        rec["inliers"] *= a_weight
        rec["new_dist_m"] = float(i)
    for i, rec in enumerate(rb):
        rec["new_dist_m"] = float(n + i)
    return ra + rb, {**pna, **pnb}, {**poa, **pob}


class TestPriorTiles(unittest.TestCase):
    """分片降级档：过闸的片才注入，没过闸的片保持 unknown（宁可少画，不画错）。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wdir = Path(self._tmp.name) / "wrld_x"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_sample(self) -> None:
        write_prior(self.wdir, sample_prior().labels, (-2.0, -2.0), 0.1,
                    world_scale=0.755, base_sid="ROOT")

    def consumer(self, poses_new, poses_old, *, cfg: PriorConfig | None = None,
                 bases: dict | None = None) -> PriorConsumer:
        return PriorConsumer(
            cfg or PriorConfig(), self.wdir, world_scale=0.755,
            pose_of=lambda k: poses_new.get(int(k)),
            pose_of_old=lambda sid, kf: poses_old.get((str(sid), int(kf))),
            table_base=lambda sid: (bases or {}).get(str(sid), "ROOT"))

    def test_local_warp_is_rescued_tile_by_tile(self) -> None:
        """**这条是分片档存在的理由**：整图刚体对不上 ⇒ 全局拒，但对得上的那片照注。"""
        self.write_sample()
        recs, pn, po = two_clusters(a_weight=3)
        c = self.consumer(pn, po, cfg=PriorConfig(inject_free=True))
        c.add_constraints(recs)
        ovl = c.overlay()
        self.assertIsNotNone(ovl)
        st = c.status()
        self.assertEqual(st["state"], "ok_tiles")
        self.assertGreaterEqual(st["tiles"]["ok"], 1)
        # 全局 gauge 该报什么还报什么（现场要能看见"整图对不上"这个事实）
        self.assertIsNotNone(st["gauge"])
        self.assertEqual(st["gauge"]["n_inlier"], 8)
        assert ovl is not None
        # 落在 A 片的格用 **A 的真值** gauge 投影（不是全局那个折中的刚体）
        self.assertTrue(np.allclose(ovl.xy_session, np.array(
            [[-2.45, -0.25], [-2.35, -0.25], [-2.45, -0.15], [-2.35, -0.15]]), atol=1e-6))
        ng = make_grid(shape=(60, 60), origin=(-4.0, -4.0))
        info = ovl.apply_into(ng)
        self.assertEqual(info["applied_free"], 4)
        # 障碍格落在**没过闸**的那片 ⇒ 一个都不画（不是拿邻片的 gauge 顶替）
        self.assertEqual(info["applied_occ"], 0)

    def test_default_injects_occ_only(self) -> None:
        """inject_free 默认 False：free 一格不注（先验 free 已实证是漂移糊图），障碍照注。

        这是**保守侧**：free 错了污染 frontier（把没探过的地方标成可走），障碍错了
        只是少条近道 —— 两者错误代价不对称。
        """
        self.write_sample()
        recs, pn, po = synth(12)
        c = self.consumer(pn, po)               # 默认配置（inject_free=False）
        c.add_constraints(recs)
        ovl = c.overlay()
        self.assertIsNotNone(ovl)
        assert ovl is not None
        self.assertEqual(c.status()["state"], "ok")
        # overlay 里 FREE 已被剥掉：一格 FREE 都不剩，free_dropped 记了账
        self.assertFalse((ovl.labels == 1).any())
        self.assertGreaterEqual(ovl.stat.get("free_dropped", 0), 4)
        ng = make_grid(shape=(60, 60), origin=(-4.0, -4.0))
        info = ovl.apply_into(ng)
        self.assertEqual(info["applied_free"], 0)
        self.assertEqual(info["applied_occ"], 1)

    def test_tiles_off_keeps_the_global_refusal(self) -> None:
        """反向对照组：关掉分片就是原来的行为 —— 一格都不注入。"""
        self.write_sample()
        recs, pn, po = two_clusters(a_weight=3)
        c = self.consumer(pn, po, cfg=PriorConfig(tiles_enabled=False))
        c.add_constraints(recs)
        self.assertIsNone(c.overlay())
        # strict_tol=True 锁定单片 8/16，跨度 7/15=0.467 < 0.5 ⇒ 全局诚实报 gauge_core_local
        self.assertEqual(c.status()["state"], "gauge_core_local")
        self.assertEqual(c.status()["tiles"], {})

    def test_every_tile_failing_reports_the_global_reason(self) -> None:
        """每片自己就散（noise 2 m）⇒ 分片也救不了，且报的是**全局**那条原因。"""
        self.write_sample()
        recs, pn, po = two_clusters(noise=2.0)
        c = self.consumer(pn, po)
        c.add_constraints(recs)
        self.assertIsNone(c.overlay())
        st = c.status()
        # strict_tol=True 下全局退化（gauge_degenerate），单片 ±2 m 4/8 对称簇被 tile_min_inlier_frac=0.6
        # （或 degenerate）全部拒掉，且最终对外仍报告全局原因 gauge_degenerate。
        self.assertEqual(st["state"], "gauge_degenerate")
        self.assertEqual(st["tiles"]["ok"], 0)
        self.assertGreaterEqual(st["tiles"]["n"], 2)
        rej = st["tiles"]["rejects"]
        self.assertTrue(set(rej).issubset({"inlier_frac", "degenerate"}), rej)
        self.assertEqual(sum(rej.values()), st["tiles"]["n"])
        self.assertGreaterEqual(rej.get("inlier_frac", 0), 1)

    def test_gauge_too_few_never_falls_back_to_tiles(self) -> None:
        """LX-8：6–7 条约束（< min_constraints=8）不得绕过全局门进入 _tiles_fallback。"""
        self.write_sample()
        for n in (6, 7):
            recs, pn, po = synth(n, center=CLUSTER_A, t_true=T_TRUE)
            c = self.consumer(pn, po)
            c.add_constraints(recs)
            self.assertIsNone(c.overlay(), f"n={n} 不得通过分片绕过全局门")
            st = c.status()
            self.assertEqual(st["state"], "gauge_too_few")
            self.assertEqual(st["tiles"], {})

    def test_tiles_rescue_when_global_gauge_is_degenerate(self) -> None:
        """LX-8：三簇互不一致导致全局 strict_tol=True 返回 None 时，分片仍可用自身 gauge 兜底。"""
        self.write_sample()
        r1, p1, o1 = synth(6, center=CLUSTER_A, t_true=T_TRUE, k0=0, seed=1)
        r2, p2, o2 = synth(6, center=CLUSTER_B, t_true=T_TRUE + np.array([2.0, 0.0]), k0=10, seed=2)
        r3, p3, o3 = synth(6, center=(-20.0, 12.0), t_true=T_TRUE + np.array([0.0, 2.5]), k0=20, seed=3)
        c = self.consumer({**p1, **p2, **p3}, {**o1, **o2, **o3}, cfg=PriorConfig(inject_free=True))
        c.add_constraints(r1 + r2 + r3)
        ovl = c.overlay()
        self.assertIsNotNone(ovl)
        st = c.status()
        self.assertEqual(st["state"], "ok_tiles")
        self.assertIsNone(st["gauge"])
        self.assertGreaterEqual(st["tiles"]["ok"], 1)
        assert ovl is not None
        self.assertTrue(np.allclose(ovl.xy_session, np.array(
            [[-2.45, -0.25], [-2.35, -0.25], [-2.45, -0.15], [-2.35, -0.15]]), atol=1e-6))

    def test_tile_inlier_frac_rejects_sparse_core_in_noisy_pool(self) -> None:
        """LX-8：单片 4/100 噪声池虽满足 tile_min_inlier=4，须被 tile_min_inlier_frac=0.6 拒掉。"""
        self.write_sample()
        recs, pn, po = synth(100, center=CLUSTER_A, t_true=T_TRUE)
        c = self.consumer(pn, po)
        xy = c._new_xy(recs)
        assert xy is not None
        fake_g = {
            "R_G": np.eye(3), "t_G": np.array([T_TRUE[0], T_TRUE[1], 0.0]),
            "n": 100, "n_inlier": 4, "pos_med": 0.01, "rot_med": 0.1,
            "inlier": np.array([i < 4 for i in range(100)], bool),
        }
        with mock.patch.object(c, "_estimate", return_value=fake_g):
            tiles, why = c._tile_gauges(recs, xy)
        self.assertEqual(tiles, {})
        self.assertGreaterEqual(why.get("inlier_frac", 0), 1)

    def test_estimate_gauge_always_uses_default_strict_tol(self) -> None:
        """LX-8：已拆除两处 strict_tol=False 临时桥接，全局与分片均不再传 strict_tol=False。"""
        self.write_sample()
        orig = nav_prior.estimate_gauge
        calls: list[dict] = []

        def spy(*args, **kwargs):
            calls.append(dict(kwargs))
            return orig(*args, **kwargs)

        with mock.patch.object(nav_prior, "estimate_gauge", side_effect=spy):
            recs, pn, po = two_clusters()
            c = self.consumer(pn, po)
            c.add_constraints(recs)
            c.overlay()
            self.assertEqual(c.status()["state"], "ok_tiles")
            recs2, pn2, po2 = synth(12)
            c2 = self.consumer(pn2, po2)
            c2.add_constraints(recs2)
            c2.overlay()
            self.assertEqual(c2.status()["state"], "ok")
        self.assertTrue(calls)
        for kw in calls:
            self.assertTrue(kw.get("strict_tol", True), f"不应再传 strict_tol=False：{kw}")

    def test_so2_and_tiled_projection_bounds_and_corners(self) -> None:
        """LX-8：严格 SO(2) 消除 pitch/roll 缩放；分片按自身 gauge 投影过滤半开区间；corners 仅包 used 格。"""
        # 1) 非正交倾斜矩阵 Rz(40°) @ Ry(30°) @ Rx(15°)：投影应与纯 Rz(40°) 严格一致
        def ry(deg: float) -> np.ndarray:
            a = math.radians(deg)
            return np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])

        def rx(deg: float) -> np.ndarray:
            a = math.radians(deg)
            return np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])

        r_pure = yaw(40.0)
        r_tilt = r_pure @ ry(30.0) @ rx(15.0)
        self.assertLess(np.linalg.norm(r_tilt[:2, 0]), 0.9)  # 确认原始 [:2,:2] 确有缩放
        prior = sample_prior()
        t2 = np.array([1.2, -0.5])
        ovl_pure = project_prior(prior, r_pure[:2, :2], t2)
        ovl_tilt = project_prior(prior, r_tilt[:2, :2], t2)
        np.testing.assert_allclose(ovl_tilt.xy_session, ovl_pure.xy_session, atol=1e-12)

        # _cross_check 同样使用严格 SO(2)：仅 pitch 不同的两半估计 split_m 应为 0
        recs, pn, po = synth(8)
        c = self.consumer(pn, po)
        ga = {"R_G": r_pure, "t_G": np.array([1.2, -0.5, 0.0])}
        gb = {"R_G": r_tilt, "t_G": np.array([1.2, -0.5, 0.0])}
        with mock.patch.object(c, "_estimate", side_effect=[ga, gb]):
            st_split, why = c._cross_check(recs)
        self.assertEqual(why, "")
        assert st_split is not None
        self.assertEqual(st_split["split_m"], 0.0)

        # 2) project_prior_tiles：半开区间 [0, 8)×[0, 8) + 远离的未使用格不得撑大 corners + 旋转预筛无漏格
        lab = np.zeros((600, 600), np.uint8)
        res = 0.1
        # origin=(0, 0)：格心 = (col+0.5, row+0.5)*0.1
        lab[10, 10] = L_OCC    # (1.05, 1.05) -> 在 tile (0,0) 内
        lab[0, 0] = L_OCC      # (0.05, 0.05) -> 在 tile (0,0) 内
        lab[10, 80] = L_OCC    # (8.05, 1.05) -> 落在 tile (1,0)，不得进入 tile (0,0)
        lab[550, 550] = L_OCC  # (55.05, 55.05) -> 远处未验证片，不得撑大 corners
        big_prior = PriorMap(labels=lab, origin_xy=np.array([0.0, 0.0]), res_m=res,
                             world_scale=1.0, base_sid="ROOT", meta={}, path=Path("mem://p"))
        ovl_t = project_prior_tiles(
            big_prior, {(0, 0): {"R2": r_tilt, "t2": np.array([0.0, 0.0])}}, tile_size_m=8.0)
        self.assertTrue(len(ovl_t.xy_session) >= 1)
        self.assertTrue(np.all((ovl_t.xy_session[:, 0] >= 0.0) & (ovl_t.xy_session[:, 0] < 8.0)))
        self.assertTrue(np.all((ovl_t.xy_session[:, 1] >= 0.0) & (ovl_t.xy_session[:, 1] < 8.0)))

        # 纯平移验证精确半开边界（x == 8.0 被拒，x == 0.0 被收）与紧凑 corners
        ovl_id = project_prior_tiles(
            big_prior, {(0, 0): {"R2": np.eye(2), "t2": np.array([0.05, 0.05])}}, tile_size_m=8.0)
        # (0.05, 0.05)-(0.05,0.05)=(0,0) 收入；(1.05,1.05)->(1.0,1.0) 收入；(8.05,1.05)->(8.0,1.0) 拒收
        self.assertEqual(len(ovl_id.xy_session), 2)
        np.testing.assert_allclose(ovl_id.xy_session, [[0.0, 0.0], [1.0, 1.0]], atol=1e-12)
        np.testing.assert_allclose(
            ovl_id.corners, [[-0.05, -0.05], [1.05, -0.05], [1.05, 1.05], [-0.05, 1.05]], atol=1e-12)

        # 3) 45° 旋转 + 平移下验证世界系 AABB 预筛与全量暴力投影逐格一致（四角不漏格）
        r45 = yaw(45.0)[:2, :2]
        t_rot = np.array([5.0, -3.0])
        lab_rot = np.zeros((200, 200), np.uint8)
        rng = np.random.default_rng(7)
        lab_rot[rng.integers(0, 200, 500), rng.integers(0, 200, 500)] = L_OCC
        rot_prior = PriorMap(labels=lab_rot, origin_xy=np.array([-5.0, -5.0]), res_m=0.1,
                             world_scale=1.0, base_sid="ROOT", meta={}, path=Path("mem://r"))
        ovl_rot = project_prior_tiles(rot_prior, {(0, 0): {"R2": r45, "t2": t_rot}}, tile_size_m=8.0)
        nz = np.argwhere(lab_rot != L_UNK)
        P_all = np.column_stack([-5.0 + (nz[:, 1] + 0.5) * 0.1, -5.0 + (nz[:, 0] + 0.5) * 0.1])
        brute = (P_all - t_rot) @ r45
        keep_b = (brute[:, 0] >= 0.0) & (brute[:, 0] < 8.0) & (brute[:, 1] >= 0.0) & (brute[:, 1] < 8.0)
        np.testing.assert_allclose(ovl_rot.xy_session, brute[keep_b], atol=1e-12)

    def test_tile_with_too_few_constraints_is_skipped(self) -> None:
        """约束不够的片自己不注入（rejects.few），不影响别的片。

        ⚠️ 两片数据里再塞一小撮"另一片"（two_clusters n_b=2）是测不到这条的：那一小撮会被
        全局 IRLS 当外点剔掉、全局闸照样过关（这本来就是对的 —— 少数外点不该否决核心，
        见 ``min_inlier_frac`` 从 0.5 降到 0.2 那次），于是根本走不到分片档。
        ⇒ 这里把分片边长调小（2 m）制造出**边缘片**：它们的邻域里约束不够，自己不注入。
        """
        self.write_sample()
        recs, pn, po = two_clusters()
        c = self.consumer(pn, po, cfg=PriorConfig(tile_size_m=2.0, tile_neighbor_m=3.0))
        c.add_constraints(recs)
        ovl = c.overlay()
        self.assertIsNotNone(ovl)
        st = c.status()
        self.assertEqual(st["state"], "ok_tiles")
        self.assertGreaterEqual(st["tiles"]["ok"], 1)
        self.assertGreaterEqual(st["tiles"]["rejects"].get("few", 0), 1)

    def test_root_mismatch_never_falls_back_to_tiles(self) -> None:
        """坐标系不同根 = 混 gauge，不是"局部不准" ⇒ 分片档不许出手。"""
        self.write_sample()
        recs, pn, po = two_clusters()
        c = self.consumer(pn, po, bases={"OLD": "OTHER"})
        c.add_constraints(recs)
        self.assertIsNone(c.overlay())
        self.assertEqual(c.status()["state"], "frame_mismatch")
        self.assertEqual(c.status()["tiles"], {})

    def test_global_ok_does_not_use_tiles(self) -> None:
        """全局闸过关时不动 —— 整图一致，分片只会引入片间数值抖动。"""
        self.write_sample()
        recs, pn, po = synth(12)
        c = self.consumer(pn, po)
        c.add_constraints(recs)
        self.assertIsNotNone(c.overlay())
        st = c.status()
        self.assertEqual(st["state"], "ok")
        self.assertEqual(st["tiles"], {})


class TestAutoSessionGridAndTreePrior(unittest.TestCase):
    """会话末纯 live grid.npz 落盘与世界树自动滚动先验融合。"""

    def test_extract_session_grid_roundtrip_orientation_and_crop(self) -> None:
        from neko_anyadance_body.backend.nav_prior import extract_session_grid

        ng = make_grid(shape=(20, 30), origin=(-2.0, -1.0), res=0.1)
        # 在 Y-down 的 NavGrid 放两处非对称观测：(r=3, c=5)=FREE, (r=16, c=24)=OCC
        ng.grid[3, 5] = FREE
        ng.grid[16, 24] = OCC
        snap = extract_session_grid(ng)
        self.assertIsNotNone(snap)
        assert snap is not None
        # 裁掉外圈 UNK 后的尺寸应精确覆盖 [3..16]×[5..24]
        self.assertEqual(snap["labels"].shape, (14, 20))
        # 用 PriorMap 投影回原 NavGrid 必须逐格落回 (3, 5)=FREE 与 (16, 24)=OCC
        pm = PriorMap(labels=snap["labels"], origin_xy=snap["origin_xy"], res_m=snap["res_m"],
                      world_scale=snap["world_scale"], base_sid="S0", meta={}, path=Path("mem://rt"))
        ovl = project_prior(pm, np.eye(2), np.zeros(2))
        ng2 = make_grid(shape=(20, 30), origin=(-2.0, -1.0), res=0.1)
        info = ovl.apply_into(ng2)
        self.assertEqual((info["applied_free"], info["applied_occ"]), (1, 1))
        self.assertEqual(int(ng2.grid[3, 5]), FREE)
        self.assertEqual(int(ng2.grid[16, 24]), OCC)
        self.assertEqual(int((ng2.grid != UNK).sum()), 2)

    def test_memory_store_persists_grid_npz_and_skips_short_session(self) -> None:
        from neko_anyadance_body.backend.nav_memory import MemoryConfig, NavMemoryStore
        from neko_anyadance_body.backend.nav_prior import extract_session_grid

        with tempfile.TemporaryDirectory() as td:
            store = NavMemoryStore(Path(td), MemoryConfig(min_session_keyframes=2))
            ng = make_grid(shape=(10, 10), origin=(0.0, 0.0), res=0.1)
            ng.grid[2:5, 2:5] = FREE
            ng.grid[6, 6] = OCC
            snap = extract_session_grid(ng)

            w, err = store.begin({"world_key": "wrld_g"}, {"world_scale": 0.755})
            self.assertIsNone(err)
            assert w is not None
            sdir = w.dir
            tab = {
                "ids": np.array([0, 1, 2], np.int32),
                "T_map": np.stack([np.eye(4, dtype=np.float32)] * 3),
                "T_dr": np.stack([np.eye(4, dtype=np.float32)] * 3),
                "dist_m": np.array([0.0, 1.0, 2.0], np.float32),
                "t_s": np.array([0.0, 1.0, 2.0], np.float32),
            }
            st = store.end(tab, "complete", grid=snap)
            self.assertIsNotNone(st)
            gp = sdir / "grid.npz"
            self.assertTrue(gp.is_file())
            meta_j = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_j["grid_cells"], {"free": 9, "occ": 1})
            with np.load(gp) as z:
                np.testing.assert_array_equal(z["labels"], snap["labels"])
                np.testing.assert_allclose(z["origin_xy"], snap["origin_xy"])

            # 过短会话被丢弃，不残留 grid.npz
            w2, _ = store.begin({"world_key": "wrld_g"}, {"world_scale": 0.755})
            assert w2 is not None
            sdir2 = w2.dir
            tab1 = {k: v[:1] for k, v in tab.items()}
            st2 = store.end(tab1, "complete", grid=snap)
            self.assertEqual(st2["status"], "discarded")
            self.assertFalse(sdir2.exists())

    def test_rebuild_prior_from_tree_fuses_rotated_aligned_sessions_and_votes(self) -> None:
        from neko_anyadance_body.backend.nav_memory import _write_json, _write_npz_atomic
        from neko_anyadance_body.backend.nav_prior import rebuild_prior_from_tree
        from neko_anyadance_body.backend.nav_xsession import XSessionConfig, align_world_tree

        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wrld_auto"
            n = 30
            res = 0.1
            ws = 0.755
            # 3 个会话：A（根）、B（相对 A 旋转 37°+平移）、C（相对 B 旋转 -18°+平移，2 跳入 A）
            R_ba, t_ba = yaw(37.0), np.array([1.2, -0.8, 0.0])
            R_cb, t_cb = yaw(-18.0), np.array([-0.6, 0.9, 0.0])
            p_a = np.column_stack([0.5 * np.arange(n), np.zeros(n), np.zeros(n)])
            p_b = (p_a - t_ba) @ R_ba
            p_c = (p_b - t_cb) @ R_cb
            R_a = np.eye(3)
            R_b = R_ba.T
            R_c = R_cb.T @ R_ba.T

            def _t4(R, p):
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = p
                return T

            def _write_sess(sid: str, p: np.ndarray, R: np.ndarray) -> None:
                sdir = wdir / "sessions" / sid
                (sdir / "kf").mkdir(parents=True, exist_ok=True)
                for r in range(n):
                    _write_npz_atomic(
                        sdir / "kf" / f"{r:06d}.npz",
                        xyz=np.zeros((4, 3), np.float16),
                        des3d=np.ones((4, 32), np.uint8),
                    )
                _write_npz_atomic(
                    sdir / "poses.npz",
                    ids=np.arange(n, dtype=np.int32),
                    T_map=np.stack([_t4(R, p[r]) for r in range(n)]).astype(np.float32),
                    T_dr=np.stack([_t4(R, p[r]) for r in range(n)]).astype(np.float32),
                    dist_m=(0.5 * np.arange(n)).astype(np.float32),
                    t_s=np.arange(n, dtype=np.float32),
                    has_feat=np.ones(n, dtype=bool),
                )
                _write_json(sdir / "session.json", {
                    "schema": 1, "status": "complete", "session_id": sid,
                    "keyframes": n, "features": n, "world_scale": ws,
                })

            for sid, p, R in (("A", p_a, R_a), ("B", p_b, R_b), ("C", p_c, R_c)):
                _write_sess(sid, p, R)

            cons = (
                [{"new_sid": "B", "new_kf": r, "old_sid": "A", "old_kf": r, "inliers": 100,
                  "R_ab": np.eye(3).tolist(), "t_ab": [0.0, 0.0, 0.0]} for r in range(n)]
                + [{"new_sid": "C", "new_kf": r, "old_sid": "B", "old_kf": r, "inliers": 100,
                    "R_ab": np.eye(3).tolist(), "t_ab": [0.0, 0.0, 0.0]} for r in range(n)]
            )
            (wdir / "xsession").mkdir(parents=True, exist_ok=True)
            (wdir / "xsession" / "constraints.jsonl").write_text(
                "\n".join(json.dumps(c) for c in cons) + "\n", encoding="utf-8",
            )
            cfg = XSessionConfig(min_session_kf=2, align_tail_m=8.0, align_holdout_frac=0.5)
            tree = align_world_tree(wdir, cfg, root="A", write=True, world_scale=ws)
            self.assertTrue(tree["ok"] and tree["aligned"] == 2, tree)

            # 1) 尚无任何 session grid.npz：安全返回 no_session_grids，不写 prior
            r0 = rebuild_prior_from_tree(wdir, tree, world_scale=ws)
            self.assertTrue(r0["ok"] and not r0["updated"])
            self.assertEqual(r0["reason"], "no_session_grids")
            self.assertFalse((wdir / "prior" / "prior.npz").exists())

            # 2) 为 A/B/C 生成各自坐标系下的 grid.npz：
            #    世界系 A 中：走廊 x∈[1, 10], y∈[-1, 1] 全 FREE；
            #    真实墙体 x∈[1, 10], y∈[1.2, 1.6] 三场均 OCC；
            #    单次噪点 x∈[4.0, 4.5], y∈[-0.3, 0.3] 仅 C 报 OCC，A/B 均报 FREE ⇒ 应被投票清洗为 FREE；
            #    1v1 冲突 x∈[11.0, 11.4], y∈[-0.2, 0.2] 仅 A=FREE, B=OCC, C=UNK ⇒ 诚实标 UNK。
            def _make_grid_for(sid: str, R_w2s: np.ndarray, t_s_from_w: Callable[[np.ndarray], np.ndarray],
                               *, ghost: bool = False, conflict: int = L_UNK) -> None:
                # 覆盖足够大的采样网格
                ox_s, oy_s = -18.0, -18.0
                H_s, W_s = 360, 360
                xs_c = ox_s + (np.arange(W_s) + 0.5) * res
                ys_r = oy_s + (np.arange(H_s) + 0.5) * res
                gx, gy = np.meshgrid(xs_c, ys_r)
                pts_s = np.column_stack([gx.ravel(), gy.ravel()])
                # 会话系 → 世界系 A
                pts_w = t_s_from_w(pts_s)
                wx, wy = pts_w[:, 0], pts_w[:, 1]
                lab = np.zeros(pts_w.shape[0], dtype=np.uint8)
                free_box = (wx >= 1.0) & (wx <= 10.0) & (wy >= -1.0) & (wy <= 1.0)
                wall_box = (wx >= 1.0) & (wx <= 10.0) & (wy >= 1.2) & (wy <= 1.6)
                ghost_box = (wx >= 4.0) & (wx <= 4.5) & (wy >= -0.3) & (wy <= 0.3)
                conf_box = (wx >= 11.0) & (wx <= 11.4) & (wy >= -0.2) & (wy <= 0.2)
                lab[free_box] = L_FREE
                lab[wall_box] = L_OCC
                if ghost:
                    lab[ghost_box] = L_OCC
                if conflict != L_UNK:
                    lab[conf_box] = conflict
                lab2 = lab.reshape(H_s, W_s)
                nz_r, nz_c = np.nonzero(lab2 != L_UNK)
                r0_, r1_ = int(nz_r.min()), int(nz_r.max()) + 1
                c0_, c1_ = int(nz_c.min()), int(nz_c.max()) + 1
                _write_npz_atomic(
                    wdir / "sessions" / sid / "grid.npz",
                    labels=np.ascontiguousarray(lab2[r0_:r1_, c0_:c1_]),
                    origin_xy=np.array([ox_s + c0_ * res, oy_s + r0_ * res], np.float64),
                    res_m=np.float64(res), world_scale=np.float64(ws), schema=np.int32(1),
                )

            R_ca = R_ba @ R_cb
            t_ca = R_ba @ t_cb + t_ba
            _make_grid_for("A", np.eye(2), lambda ps: ps, ghost=False, conflict=L_FREE)
            _make_grid_for("B", R_ba[:2, :2].T, lambda ps: ps @ R_ba[:2, :2].T + t_ba[:2],
                           ghost=False, conflict=L_OCC)
            _make_grid_for("C", R_ca[:2, :2].T, lambda ps: ps @ R_ca[:2, :2].T + t_ca[:2],
                           ghost=True, conflict=L_UNK)

            r1 = rebuild_prior_from_tree(wdir, tree, world_scale=ws)
            self.assertTrue(r1["ok"] and r1["updated"], r1)
            self.assertEqual(r1["base_sid"], "A")
            self.assertEqual(r1["sessions"], 3)

            pm, err = load_prior(wdir)
            self.assertIsNotNone(pm, err)
            assert pm is not None
            self.assertEqual(pm.base_sid, "A")

            def _at(wx: float, wy: float) -> int:
                col = int(math.floor((wx - pm.origin_xy[0]) / pm.res_m))
                row = int(math.floor((wy - pm.origin_xy[1]) / pm.res_m))
                return int(pm.labels[row, col])

            # 走廊核心为 FREE、真实墙为 OCC、单次噪点被清洗为 FREE、1v1 冲突为 UNK
            self.assertEqual(_at(2.5, 0.0), L_FREE)
            self.assertEqual(_at(5.0, 1.4), L_OCC)
            self.assertEqual(_at(4.25, 0.0), L_FREE)
            self.assertEqual(_at(11.2, 0.0), L_UNK)

            # 3) 二次调用幂等跳过（source_sig 未变）
            r2 = rebuild_prior_from_tree(wdir, tree, world_scale=ws)
            self.assertTrue(r2["ok"] and not r2["updated"])
            self.assertEqual(r2["reason"], "up_to_date")


if __name__ == "__main__":
    unittest.main()
