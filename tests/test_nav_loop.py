from __future__ import annotations

import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend import nav_loop
from neko_anyadance_body.backend.nav_loop import (M_OPT, KeyframeFeatures, LoopCloser, LoopConfig,
                                                  extract_features, relative_pose)

S = 0.755
K = np.array([[202.5, 0.0, 360.0], [0.0, 202.5, 202.5], [0.0, 0.0, 1.0]])
HALF_B = 0.063


def yaw_R(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose(x: float, y: float, yaw_deg: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = yaw_R(yaw_deg)
    T[:2, 3] = (x, y)
    return T


def project(P_head: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """头部 base 系点 → 左眼像素；返回 (uv, 在图内的掩码)。"""
    X = (P_head - np.array([0.0, HALF_B, 0.0])) @ M_OPT      # 行向量：X_opt = M_OPTᵀ (P − e)
    uvw = X @ K.T
    uv = uvw[:, :2] / uvw[:, 2:3]
    ok = (X[:, 2] > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < 720) & (uv[:, 1] >= 0) & (uv[:, 1] < 405)
    return uv, ok


def scene_pair(R_ab: np.ndarray, t_ab: np.ndarray, n: int = 600, seed: int = 0):
    """a 看到的 3D 点 + 同一批点在 b 里的像素，描述子一致。"""
    rng = np.random.default_rng(seed)
    P = np.column_stack([rng.uniform(1.5, 6.0, n), rng.uniform(-3.0, 3.0, n), rng.uniform(-1.7, 1.0, n)])
    uv_a, ok_a = project(P)
    Pb = (P - t_ab) @ R_ab                                    # b 头部系：R_abᵀ (P − t_ab)
    uv_b, ok_b = project(Pb)
    keep = ok_a & ok_b
    P, uv_a, uv_b = P[keep], uv_a[keep], uv_b[keep]
    des = rng.integers(0, 256, (len(P), 32), dtype=np.uint8)
    a = KeyframeFeatures(uv_a.astype(np.float32), des, P.astype(np.float32), des, K, (720, 405), HALF_B)
    b = KeyframeFeatures(uv_b.astype(np.float32), des, P.astype(np.float32), des, K, (720, 405), HALF_B)
    return a, b


class RelativePoseTest(unittest.TestCase):
    def test_recovers_known_offset_including_eye_lever_arm(self) -> None:
        R_ab, t_ab = yaw_R(20.0), np.array([0.8, -0.4, 0.05])
        a, b = scene_pair(R_ab, t_ab)
        rel, why = relative_pose(a, b, LoopConfig())
        self.assertEqual(why, "ok")
        np.testing.assert_allclose(rel["t_ab"], t_ab, atol=0.01)
        np.testing.assert_allclose(rel["R_ab"], R_ab, atol=1e-3)
        self.assertGreaterEqual(rel["inliers"], 50)

    def test_unrelated_descriptors_rejected(self) -> None:
        a, b = scene_pair(np.eye(3), np.zeros(3))
        b.des = np.random.default_rng(9).integers(0, 256, b.des.shape, dtype=np.uint8)
        rel, why = relative_pose(a, b, LoopConfig())
        self.assertIsNone(rel)
        self.assertEqual(why, "few_matches")


def feat() -> KeyframeFeatures:
    return KeyframeFeatures(np.zeros((100, 2), np.float32), np.zeros((100, 32), np.uint8),
                            np.zeros((100, 3), np.float32), np.zeros((100, 32), np.uint8), K, (720, 405), HALF_B)


OK_REL = {"inliers": 80, "coverage": 0.3, "reproj_px": 0.8}


def walk(lc: LoopCloser, pts_true, drift_frac: float, rel_fn):
    """沿真值折线走，航位推算每米向 +y 漂 drift_frac。``rel_fn(a, b)`` 代替 relative_pose，
    a、b 是关键帧序号（按特征对象反查）。"""
    feats: list[KeyframeFeatures] = []

    def rel(map_kf, query, cfg):
        return rel_fn(next(i for i, f in enumerate(feats) if f is map_kf),
                      next(i for i, f in enumerate(feats) if f is query))

    dist, dr = 0.0, np.array(pts_true[0], float) / S
    found = []
    with mock.patch.object(nav_loop, "relative_pose", side_effect=rel):
        for k, p in enumerate(pts_true):
            if k:
                step = (np.array(p) - np.array(pts_true[k - 1])) / S
                seg = float(np.hypot(*step)) * S
                dist += seg
                dr = dr + step + np.array([0.0, drift_frac * seg]) / S
            feats.append(feat())
            found += lc.add_keyframe(k, pose(*dr), dist, feats[-1])
    return found


def square_loop(n_side: int = 8, side_m: float = 4.0):
    pts = []
    for (x0, y0), (x1, y1) in zip([(0, 0), (side_m, 0), (side_m, side_m), (0, side_m)],
                                  [(side_m, 0), (side_m, side_m), (0, side_m), (0, 0)]):
        for i in range(n_side):
            f = i / n_side
            pts.append((x0 + (x1 - x0) * f, y0 + (y1 - y0) * f))
    pts.append((0.0, 0.0))
    return pts


class CoverageTest(unittest.TestCase):
    """回环覆盖统计：末段未锚定路程必须外显。

    回归点（2026-10-29）：`20261029_060258`（890 m / 1496 帧）末段 **423 m（48%）无任何回环**，
    而 `20261029_024332`（405 m）只有 **1 m** —— 差异巨大却没有任何在线信号，
    下游（点云导出、导航）无从判断哪段是纯航位推算。
    """

    def test_empty_closer_reports_no_coverage(self) -> None:
        from backend.nav_loop import LoopCloser
        cv = LoopCloser().coverage()
        self.assertEqual(cv["anchored_kf"], 0)
        self.assertIsNone(cv["uncovered_m"])
        self.assertIsNone(cv["uncovered_frac"])

    def test_no_loop_means_everything_uncovered(self) -> None:
        from backend.nav_loop import LoopCloser, _Node
        import numpy as np
        loops = LoopCloser()
        # 直接塞节点（不跑匹配），模拟「走了一段但一条回环都没有」
        for i, d in enumerate((0.0, 10.0, 20.0)):
            loops._nodes[i] = _Node(np.eye(3), np.array([float(i), 0.0]), d, None)
            loops._order.append(i)
            loops._x[i] = loops._extend(np.array([float(i), 0.0]))
        cv = loops.coverage()
        self.assertEqual(cv["anchored_kf"], 0)
        self.assertGreater(cv["uncovered_m"], 0.0)
        self.assertAlmostEqual(cv["uncovered_frac"], 1.0, places=6)

    def test_anchored_tail_leaves_zero_uncovered(self) -> None:
        from backend.nav_loop import LoopCloser, _Node
        import numpy as np
        loops = LoopCloser()
        for i, d in enumerate((0.0, 10.0, 20.0)):
            loops._nodes[i] = _Node(np.eye(3), np.array([float(i), 0.0]), d, None)
            loops._order.append(i)
            loops._x[i] = loops._extend(np.array([float(i), 0.0]))
        loops._loop_anchored.update({0, 2})   # 末帧被锚定
        cv = loops.coverage()
        self.assertEqual(cv["anchored_kf"], 2)
        self.assertEqual(cv["uncovered_m"], 0.0)

class LoopCloserTest(unittest.TestCase):
    def test_revisit_pulls_drifted_pose_back(self) -> None:
        pts = square_loop()
        last = len(pts) - 1
        lc = LoopCloser(LoopConfig())

        def rel(a, b):
            # 只有最后一帧与第 0 帧对上：同一地点，相对位姿为零。
            if (a, b) == (0, last):
                return {"R_ab": np.eye(3), "t_ab": np.zeros(3), **OK_REL}, "ok"
            return None, "few_matches"

        found = walk(lc, pts, 0.05, rel)
        self.assertEqual([(f["a"], f["b"]) for f in found], [(0, last)])
        drift = 0.05 * 16.0                                   # 16 m 路程
        self.assertAlmostEqual(found[0]["correction_m"], drift, delta=0.02)
        # 回环 σ 0.10 m 对里程计链的累计 σ 约 0.25 m：残差留约 13%。
        self.assertLess(float(np.hypot(*(lc.pose(last)[:2, 3] * S))), 0.15)
        np.testing.assert_allclose(lc.offset() * S, [0.0, -drift], atol=0.15)
        mid = lc.pose(16)[:2, 3] * S                          # 对角 (4, 4)：修掉约一半
        self.assertLess(abs(mid[1] - 4.0), 0.3 * drift)

    def test_rotation_mismatch_rejected(self) -> None:
        lc = LoopCloser(LoopConfig())

        def rel(a, b):
            return {"R_ab": yaw_R(15.0), "t_ab": np.zeros(3), **OK_REL}, "ok"
        found = walk(lc, square_loop(), 0.05, rel)
        self.assertEqual(found, [])
        self.assertGreater(lc.rejects.get("rotation_mismatch", 0), 0)
        self.assertEqual(float(np.hypot(*lc.offset())), 0.0)
        checks = lc.status()["yaw_checks"]
        self.assertTrue(checks)
        for chk in checks:
            self.assertFalse(chk["accepted"])
            self.assertAlmostEqual(abs(chk["yaw_err_deg"]), 15.0, delta=0.2)

    def test_far_jump_outside_drift_radius_rejected(self) -> None:
        lc = LoopCloser(LoopConfig())
        pts = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (3.0, 0.5), (2.0, 0.5), (1.0, 0.5), (0.0, 0.5)]

        def rel(a, b):
            # 相似纹理：真值相对位置再横移 2 m（仍在 3 m 可视距离内），超过漂移半径（约 1.45 m）。
            d = (np.array(pts[b]) - np.array(pts[a]) + np.array([0.0, -2.0])) / S
            return {"R_ab": np.eye(3), "t_ab": np.array([d[0], d[1], 0.0]), **OK_REL}, "ok"
        found = walk(lc, pts, 0.0, rel)
        self.assertEqual(found, [])
        self.assertGreater(lc.rejects.get("outside_drift_radius", 0), 0)

    def test_no_loops_keeps_dead_reckoning(self) -> None:
        lc = LoopCloser(LoopConfig())
        walk(lc, square_loop(), 0.05, lambda a, b: (None, "few_matches"))
        self.assertEqual(lc.loops, [])
        self.assertAlmostEqual(lc.optimize(), 0.0, places=9)
        T = pose(1.0, 2.0)
        np.testing.assert_allclose(lc.correct(T), T)

    def test_status_reports_loop_freshness(self) -> None:
        # 健康度：全程 0 回环时 = 从起点累计，单调增长 —— 这就是"尾部长期 0 回环"的报警器
        # （此前只能事后翻录制才发现，见 Docs/archive/停顿后地图错位-根因诊断（2026-10-01）.md §七.3）。
        lc = LoopCloser(LoopConfig())
        pts = square_loop()
        walk(lc, pts, 0.05, lambda a, b: (None, "few_matches"))
        st = lc.status()
        self.assertIsNone(st["last_loop_keyframe"])
        self.assertEqual(st["kf_since_last_loop"], len(pts))
        self.assertAlmostEqual(st["path_since_last_loop_m"], 16.0, delta=0.2)

        # 回环发生那一刻：两个计数归零。
        lc2 = LoopCloser(LoopConfig())
        last = len(pts) - 1

        def rel(a, b):
            if (a, b) == (0, last):
                return {"R_ab": np.eye(3), "t_ab": np.zeros(3), **OK_REL}, "ok"
            return None, "few_matches"

        walk(lc2, pts, 0.05, rel)
        st2 = lc2.status()
        self.assertEqual(st2["last_loop_keyframe"], last)
        self.assertEqual(st2["kf_since_last_loop"], 0)
        self.assertAlmostEqual(st2["path_since_last_loop_m"], 0.0, places=1)

    def test_ids_must_increase(self) -> None:
        lc = LoopCloser(LoopConfig())
        lc.add_keyframe(3, pose(0, 0), 0.0, None)
        with self.assertRaises(ValueError):
            lc.add_keyframe(3, pose(0, 0), 0.0, None)


class BowCandidateTest(unittest.TestCase):
    """外观（词袋）候选的接线：默认关、缺词汇树不致命、候选必须过 min_path_m。

    对应 `Docs/archive/停顿后地图错位-根因诊断（2026-10-01）.md` §10 的两条硬要求：
      ① `_verify` 不查 `min_path_m`，所以外观候选必须**自己过**；
      ② 必须**先过门再截断**，否则长时间停顿时名额被重复帧占满。
    """

    @staticmethod
    def _vocab(tmpdir: str) -> str:
        from neko_anyadance_body.backend import nav_bow

        rng = np.random.default_rng(0)
        pool = rng.integers(0, 256, (4000, 32), dtype=np.uint8)
        # 词数不能太少：16 词的粗直方图会让**随机**描述子也拿到满分 1.0 排到最前
        # （实测 top8 里混进 4 个只有 20 个描述子的填充帧），测试就失去判别力。
        v = nav_bow.BowVocabulary(branching=8, depth=3, seed=0).train(pool, iters=3)
        p = os.path.join(tmpdir, "bow_vocab_test.npz")
        v.save(p)
        return p

    @staticmethod
    def _filler(seed: int) -> KeyframeFeatures:
        """不合格的填充特征：des3d < min_inliers ⇒ 永远当不了候选。"""
        rng = np.random.default_rng(seed)
        n = 20
        P = np.column_stack([rng.uniform(2.0, 5.0, n), rng.uniform(-2.0, 2.0, n),
                             rng.uniform(-1.0, 0.5, n)])
        uv = rng.uniform(0, 700, (n, 2)).astype(np.float32)
        des = rng.integers(0, 256, (n, 32), dtype=np.uint8)
        return KeyframeFeatures(uv, des, P.astype(np.float32), des, K, (720, 405), HALF_B)

    def test_on_by_default(self) -> None:
        # 2026-10-10 起默认开（4 个外观候选）；0 仍是关闭。
        self.assertEqual(LoopConfig().bow_candidates, 4)
        st = LoopCloser(LoopConfig(bow_candidates=0)).status()
        self.assertFalse(st["bow_ready"])
        self.assertEqual(st["bow_reason"], "disabled")

    def test_missing_vocab_is_not_fatal(self) -> None:
        cfg = LoopConfig(bow_candidates=4, bow_vocab="no/such/vocab.npz")
        lc = LoopCloser(cfg)
        st = lc.status()
        self.assertFalse(st["bow_ready"])
        self.assertEqual(st["bow_reason"], "vocab_missing")
        # 回环照常跑：外观只是候选来源之一，没有它不能崩。
        for i in range(3):
            lc.add_keyframe(i, pose(float(i) * 0.5, 0.0), float(i) * 0.4, None)
        self.assertEqual(len(lc), 3)

    def test_appearance_candidate_found_and_gated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = self._vocab(td)
            # 0 号与 8 号是同一处（描述子一致、相对位姿已知），中间夹 7 帧填充。
            fa, fb = scene_pair(yaw_R(5.0), np.array([0.25, 0.10, 0.0]), n=600, seed=1)
            cfg = LoopConfig(bow_candidates=4, bow_shortlist=32, bow_vocab=path)
            lc = LoopCloser(cfg)
            self.assertTrue(lc.status()["bow_ready"])
            feats = [fa] + [self._filler(100 + i) for i in range(7)] + [fb]
            yaws = [0.0] * 8 + [5.0]
            for i in range(9):
                lc.add_keyframe(i, pose(float(i) * 0.25, 0.0, yaws[i]), float(i) * 1.0, feats[i])

            # ① 外观分支确实把 0 号找了出来（填充帧因 des3d 太少被挡）
            cand = lc._bow_candidates(8, lc._nodes[8])
            self.assertIn(0, cand)
            self.assertNotIn(8, cand)                      # 永不自荐
            # ② 索引是 query 之后才收当前帧的，且跳过 des3d < min_inliers 的 7 帧填充 ⇒ 仅 0/8 入库，且无自回环
            self.assertEqual(lc.status()["bow_docs"], 2)
            self.assertEqual([(L.a, L.b) for L in lc.loops if L.a == L.b], [])
            # ③ 每条收下的回环都满足 min_path_m —— `_verify` 不查这个门，全靠候选分支自己过
            for L in lc.loops:
                self.assertGreaterEqual(lc._nodes[L.b].dist_m - lc._nodes[L.a].dist_m,
                                        cfg.min_path_m)

    def test_gate_before_truncate(self) -> None:
        """先过门再截断：短名单全被 min_path 挡掉时，也不能退化成"一个候选都没有"。"""
        with tempfile.TemporaryDirectory() as td:
            path = self._vocab(td)
            fa, fb = scene_pair(yaw_R(5.0), np.array([0.25, 0.10, 0.0]), n=600, seed=2)
            # 真实重访不会像素级相同：把 0 号 600 个描述子里的 250 个换掉 ⇒ 外观分低于
            # "和 61 号一模一样"的停顿帧，排名落在它们后面，这样"先截断"才会真把它挤掉。
            rng = np.random.default_rng(7)
            des0 = fa.des.copy()
            pick = rng.choice(len(des0), 250, replace=False)
            des0[pick] = rng.integers(0, 256, (len(pick), 32), dtype=np.uint8)
            fa = KeyframeFeatures(fa.uv, des0, fa.xyz, des0, fa.K, fa.size, fa.eye_y)
            cfg = LoopConfig(bow_candidates=4, bow_shortlist=32, bow_vocab=path)
            lc = LoopCloser(cfg)
            # 走到 10 m：0 号是出发点，1..30 号在走（路程增长）
            lc.add_keyframe(0, pose(0.0, 0.0), 0.0, fa)
            for i in range(1, 31):
                lc.add_keyframe(i, pose(float(i) * 0.1, 0.0), float(i) * 0.33, self._filler(200 + i))
            # 然后**原地停 20 帧**：路程全停在 10.0，且画面和 51 号一模一样（外观最像）
            for i in range(31, 51):
                lc.add_keyframe(i, pose(3.0, 0.0), 10.0, fb)
            # 51 号：仍停在 10.0，但这里是 0 号那处的重访
            lc.add_keyframe(51, pose(0.25, 0.10, 5.0), 10.0, fb)

            # 先证明"病灶"存在：外观排名前 4 全是停顿帧，先截断的话一个真候选都不剩
            raw = lc._bow.query(lc._nodes[51].feat.des, top_n=32)
            top4 = [a for a, _s in raw[:4]]
            self.assertTrue(top4)
            self.assertTrue(all(lc._nodes[a].dist_m >= 9.9 for a in top4))
            # 再证明修法有效：先过 min_path 再截断，真候选 0 号活下来了
            cand = lc._bow_candidates(51, lc._nodes[51])
            self.assertIn(0, cand)
            self.assertTrue(all(lc._nodes[a].dist_m <= 10.0 - cfg.min_path_m for a in cand))

    def test_shortlist_depth_is_a_hard_bound(self) -> None:
        """"先过门再截断"只在短名单深度内有效 —— 停顿长过 shortlist 时照样找不到。

        这不是 bug，是有界性：真候选必须**先出现在 top-N 里**才有机会过门。
        实测（同等构造、shortlist=32）：停 20 帧时 0 号排第 23；停 30 帧时排第 33 ⇒ 掉出短名单。
        把这条写成断言，是为了防止有人以为"先过门"能救任意长的停顿。
        """
        with tempfile.TemporaryDirectory() as td:
            path = self._vocab(td)
            fa, fb = scene_pair(yaw_R(5.0), np.array([0.25, 0.10, 0.0]), n=600, seed=2)
            rng = np.random.default_rng(7)
            des0 = fa.des.copy()
            pick = rng.choice(len(des0), 250, replace=False)
            des0[pick] = rng.integers(0, 256, (len(pick), 32), dtype=np.uint8)
            fa = KeyframeFeatures(fa.uv, des0, fa.xyz, des0, fa.K, fa.size, fa.eye_y)
            cfg = LoopConfig(bow_candidates=4, bow_shortlist=32, bow_vocab=path)
            lc = LoopCloser(cfg)
            lc.add_keyframe(0, pose(0.0, 0.0), 0.0, fa)
            for i in range(1, 31):
                lc.add_keyframe(i, pose(float(i) * 0.1, 0.0), float(i) * 0.33,
                                self._filler(200 + i))
            for i in range(31, 63):                       # 停 32 帧（有效帧）+ 自身 1 帧 > 短名单 32
                lc.add_keyframe(i, pose(3.0, 0.0), 10.0, fb)
            lc.add_keyframe(63, pose(0.25, 0.10, 5.0), 10.0, fb)

            raw = lc._bow.query(lc._nodes[63].feat.des, top_n=64)
            rank0 = [r for r, (a, _s) in enumerate(raw) if a == 0]
            self.assertTrue(rank0)
            self.assertGreaterEqual(rank0[0], cfg.bow_shortlist)   # 已在短名单外
            self.assertEqual(lc._bow_candidates(63, lc._nodes[63]), [])
            # 把短名单抬到能覆盖它 ⇒ 立刻找得回来（证明瓶颈确实是深度，不是门）
            cfg.bow_shortlist = 64
            self.assertIn(0, lc._bow_candidates(63, lc._nodes[63]))


class PositionCandidateTest(unittest.TestCase):
    @staticmethod
    def reference(lc, b):
        """按原逐帧算法对照，尤其保留半径、角度临界值和距离相同时的编号顺序。"""
        cfg = lc.cfg
        nb = lc._nodes[b]
        fb = nb.R[:2, 0] / max(1e-9, float(np.hypot(*nb.R[:2, 0])))
        found = []
        for a in lc._order[:-1]:
            na = lc._nodes[a]
            path = nb.dist_m - na.dist_m
            if path < cfg.min_path_m or na.feat is None or len(na.feat.des3d) < cfg.min_inliers:
                continue
            gap = float(np.linalg.norm((lc._x[b] - lc._x[a])[:2]))
            if gap * cfg.world_scale > lc._drift_radius(path) + cfg.max_offset_m * cfg.world_scale:
                continue
            fa = na.R[:2, 0] / max(1e-9, float(np.hypot(*na.R[:2, 0])))
            if math.degrees(math.acos(float(np.clip(fa @ fb, -1., 1.)))) <= cfg.max_view_deg:
                found.append((gap, a))
        return [a for _, a in sorted(found)[:cfg.max_candidates]]

    def test_batch_matches_scalar_after_pose_updates(self):
        rng = np.random.default_rng(2301)
        f = feat()
        short = feat()
        short.des3d = short.des3d[:12]
        for dim in (2, 3):
            lc = LoopCloser(LoopConfig(enable_z=dim == 3, bow_candidates=0))
            for i in range(512):
                k = 2 * i
                lc._order.append(k)
                xy = rng.uniform(-12., 12., size=dim)
                lc._x[k] = xy
                lc._nodes[k] = nav_loop._Node(yaw_R(rng.uniform(-180., 180.)), xy[:2], .25*i,
                                              None if i % 13 == 0 else short if i % 17 == 0 else f)
            for limit in (0, 1, 4, 40, 600):
                lc.cfg.max_candidates = limit
                lc._x[k] = rng.uniform(-4., 4., size=dim)
                self.assertEqual(lc._candidates(k), self.reference(lc, k))

    def test_boundary_ties_and_bow_merge(self):
        lc = LoopCloser(LoopConfig(world_scale=1., search_base_m=1., search_frac=0.,
                                   max_offset_m=0., max_candidates=3, bow_candidates=0))
        f = feat()
        for k, (gap, yaw) in enumerate([(0., 180.)] * 64 + [
            (1., 60.), (1., -60.), (1., 0.), (1., 0.), (np.nextafter(1., 2.), 0.),
            (.8, 60.00000000001), (0., 0.),
        ]):
            lc._order.append(k)
            lc._x[k] = np.array([gap, 0.])
            lc._nodes[k] = nav_loop._Node(yaw_R(yaw), lc._x[k], 0., f)
        lc._nodes[k].dist_m = lc.cfg.min_path_m
        expected = self.reference(lc, k)
        self.assertEqual(expected, [64, 65, 66])
        lc._bow_ready = True
        with mock.patch.object(lc, "_bow_candidates", return_value=[65, 0, 67]):
            self.assertEqual(lc._candidates(k), expected + [0, 67])
            lc.cfg.max_candidates = 0
            self.assertEqual(lc._candidates(k), [65, 0, 67])


class SearchRadiusTest(unittest.TestCase):
    """回环搜索半径的硬上限必须跟得上长录制的漂移。

    回归点（20261029_060258，889 m / 1338 帧）：`search_max_m` 封顶 6.0 m 时，
    后半段 343 个「物理回访」对只产生 2 条回环 —— 因为位姿漂移 5–19 m，
    远超 6 m 上限，真对永远进不了候选。图像内容（不依赖位姿）证实
    kf=1300 与 kf=1 是同一地点（good matches 341），但 T_dr 认为相距 13.6 m。
    放宽到 20 m 后回环 49→85，后半段 2→38 条，且 4 个「图像证实同地点」对的
    平均距离 10.07→7.62 m（kf1300↔kf1：13.78→2.35 m）。

    ⚠️ 这个测试锁的是**下界**：封顶不能退回 6。上限本身应按最长录制标定，
    更长的录制（>1 km）需要继续上抬或改成按路程比例不封顶。
    """

    def test_search_max_m_covers_long_recording_drift(self) -> None:
        from backend.nav_loop import LoopConfig
        cfg = LoopConfig()
        self.assertGreaterEqual(
            cfg.search_max_m, 20.0,
            "889 m 录制实测漂移 5–19 m；封顶退回 6 m 会让后半段回环几乎全灭")

    def test_drift_radius_is_capped_by_search_max_m(self) -> None:
        from backend.nav_loop import LoopCloser, LoopConfig
        loops = LoopCloser(LoopConfig())
        # 半径随路程增长，但被 search_max_m 截断
        r_short = loops._drift_radius(10.0)
        r_long = loops._drift_radius(5000.0)
        self.assertLess(r_short, r_long)
        self.assertAlmostEqual(r_long, LoopConfig().search_max_m, places=6)
class LoopGraphTopologyTest(unittest.TestCase):
    """位姿图的**结构性质**：零位移串联边决定「原地长停顿」那一段的形状。

    这不是数值巧合，而是 `LoopCloser.optimize` 的加权线性最小二乘在
    「路径里出现一串 `Δdr = 0` 的边、且该段内没有任何回环」时的精确解。
    实测见 `Docs/漂移形态诊断（2026-10-05）.md` §9.7（045615 的末 1250 帧）。
    """

    @staticmethod
    def _chain(sigma: float = 0.03) -> tuple[LoopCloser, list[int]]:
        """6 帧正常前进 + 10 帧原地不动（`dist_m` 不涨，与 `kf_max_age_s` 补帧同形）。"""
        cfg = LoopConfig(world_scale=S, min_inliers=1, odo_sigma0_m=sigma, odo_sigma_frac=sigma)
        cl = LoopCloser(cfg)
        ids: list[int] = []
        for k in range(1, 8):
            T = np.eye(4)
            T[:2, 3] = (k * 0.4 / S, 0.0)
            cl.add_keyframe(k, T, k * 0.4, None)
            ids.append(k)
        for k in range(8, 18):
            T = np.eye(4)
            T[:2, 3] = (7 * 0.4 / S, 0.0)
            cl.add_keyframe(k, T, 7 * 0.4, None)
            ids.append(k)
        return cl, ids

    def test_zero_motion_chain_is_a_rigid_extension(self) -> None:
        """零位移边串联 ⇒ 该段整体继承锚点位移，段内相对形状与 DR 逐点相同。"""
        cl, ids = self._chain()
        poses = cl.poses()
        dr = {k: cl._nodes[k].dr_xy for k in ids}
        off = {k: np.asarray(poses[k], float)[:2, 3] - dr[k] for k in ids}
        tail = ids[6:]
        for k in tail[1:]:
            np.testing.assert_allclose(off[k], off[tail[0]], atol=1e-9,
                                       err_msg="段内位移不再刚性")
        np.testing.assert_allclose(off[tail[0]], off[ids[5]], atol=1e-9,
                                   err_msg="段内位移不等于锚点位移")
        pp = np.array([dr[k] for k in tail])
        self.assertLess(float(np.ptp(pp, axis=0).max()), 1e-12,
                        "段内 p_dr 必须有零方差，否则仿射分解不会退化")

    def test_rigid_chain_is_invariant_to_odo_sigma(self) -> None:
        """里程 σ 从 0.03 拉到 3.0，`off` 仍刚性 ⇒ 改 σ 治不了这个现象。

        机制：端点位移 = `(Σ k_odo·Δdr + Σ k_loop·z_loop) / (Σ k_odo + Σ k_loop)`；
        链上无回环时第二项恒为 0，而 `Σ k_odo = N/(1/σ²)` 里 σ² 在分子分母上约掉。
        """
        for sig in (0.03, 0.5, 3.0):
            cl, ids = self._chain(sig)
            poses = cl.poses()
            dr = {k: cl._nodes[k].dr_xy for k in ids}
            off = {k: np.asarray(poses[k], float)[:2, 3] - dr[k] for k in ids}
            tail = ids[6:]
            for k in tail[1:]:
                np.testing.assert_allclose(off[k], off[tail[0]], atol=1e-9,
                                           err_msg=f"sigma={sig} 时段内位移不再刚性")

    def test_position_dedup_rule_is_consecutive_only(self) -> None:
        """位置去重口径：**连续**重合才算重复，离开再回来不算。

        离线工具（`drift_shape._unique_positions`、`stereo_geom_chain.load_recorded`）
        与在线计数用同一条规则。
        """
        p = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        same = np.all(np.isclose(np.diff(p, axis=0), 0.0, atol=1e-6), axis=1)
        keep = np.ones(len(p), bool)
        keep[1:] = ~same
        # 开头三个同点只丢后两个 ⇒ 剩 4（不是 5：连续段长度 3 丢 2）
        self.assertEqual(int(keep.sum()), 4)
        self.assertTrue(keep[4], "离开后回到同一位置不算重复")
        self.assertTrue(keep[5], "每次离开都算一个新位置")


class Lx3GuardTest(unittest.TestCase):
    """LX-3：深度/内参过滤、relative_pose 门控、_verify NaN 防护与 optimize 失败回滚。"""

    def test_extract_features_filters_nonfinite_and_depth_bounds(self) -> None:
        from types import SimpleNamespace

        pts = [(10.0 + 10.0 * i, 10.0) for i in range(7)]
        kps = [SimpleNamespace(pt=p) for p in pts]
        des = np.arange(7, dtype=np.uint8)[:, None] * np.ones((1, 32), dtype=np.uint8)
        orb = SimpleNamespace(detectAndCompute=lambda _img, _mask: (kps, des))
        img = np.zeros((32, 128), dtype=np.uint8)
        disp = np.zeros((32, 128), dtype=np.float32)
        vals = [np.inf, -np.inf, np.nan, 1.0, 1e9, 1.2, 10.0]
        for (u, v), val in zip(pts, vals):
            disp[int(v), int(u)] = val
        kf = extract_features(img, disp, fx=200.0, cx=64.0, cy=16.0, baseline_m=0.1, orb=orb,
                              max_depth_m=8.0, min_depth_m=0.05)
        self.assertEqual(len(kf.uv), 7)
        self.assertEqual(kf.xyz.shape, (1, 3))
        self.assertEqual(kf.des3d.shape, (1, 32))
        self.assertTrue(np.isfinite(kf.xyz).all())
        self.assertEqual(int(kf.des3d[0, 0]), 6)
        self.assertAlmostEqual(float(kf.xyz[0, 0]), 2.0, places=5)

        kf_strict = extract_features(img, disp, fx=200.0, cx=64.0, cy=16.0, baseline_m=0.1, orb=orb,
                                     max_depth_m=8.0, min_depth_m=2.5)
        self.assertEqual(kf_strict.xyz.shape, (0, 3))
        self.assertEqual(kf_strict.des3d.shape, (0, 32))

    def test_extract_features_rejects_invalid_intrinsics(self) -> None:
        from types import SimpleNamespace

        orb = SimpleNamespace(detectAndCompute=lambda _img, _mask: ([], None))
        img = np.zeros((16, 16), dtype=np.uint8)
        disp = np.zeros((16, 16), dtype=np.float32)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                extract_features(img, disp, fx=bad, cx=8.0, cy=8.0, baseline_m=0.1, orb=orb)
            with self.assertRaises(ValueError):
                extract_features(img, disp, fx=200.0, cx=8.0, cy=8.0, baseline_m=bad, orb=orb)

    def test_relative_pose_rejects_high_reproj_cv2_error_and_nonfinite(self) -> None:
        import cv2

        a, b = scene_pair(yaw_R(10.0), np.array([0.4, -0.2, 0.0]))
        cfg = LoopConfig(reproj_px=3.0)
        with mock.patch.object(cv2, "solvePnPRefineLM", side_effect=cv2.error("refine fail")):
            self.assertEqual(relative_pose(a, b, cfg), (None, "pnp_error"))

        orig_lm = cv2.solvePnPRefineLM

        def shifted_lm(obj, img, K_mat, dist, rvec, tvec):
            rv, tv = orig_lm(obj, img, K_mat, dist, rvec, tvec)
            return rv, tv + np.array([[0.5], [0.0], [0.0]])

        with mock.patch.object(cv2, "solvePnPRefineLM", side_effect=shifted_lm):
            self.assertEqual(relative_pose(a, b, cfg), (None, "high_reproj"))

        with mock.patch.object(cv2, "solvePnPRefineLM",
                               return_value=(np.zeros((3, 1)), np.array([[np.nan], [0.0], [0.0]]))):
            self.assertEqual(relative_pose(a, b, cfg), (None, "pnp_nonfinite"))

        with mock.patch.object(cv2, "solvePnPRefineLM",
                               return_value=(np.array([[np.inf], [0.0], [0.0]]), np.zeros((3, 1)))):
            self.assertEqual(relative_pose(a, b, cfg), (None, "pnp_nonfinite"))

        b_nan_eye = KeyframeFeatures(b.uv, b.des, b.xyz, b.des3d, b.K, b.size, float("nan"))
        self.assertEqual(relative_pose(a, b_nan_eye, cfg), (None, "pnp_nonfinite"))

    def test_relative_pose_nan_and_zero_depth_inliers(self) -> None:
        import warnings
        import cv2

        a, b = scene_pair(np.eye(3), np.zeros(3), n=600, seed=3)
        R_id = M_OPT.T.copy()
        rvec_id, _ = cv2.Rodrigues(R_id)
        tvec_id = (-R_id @ np.array([0.0, HALF_B, 0.0])).reshape(3, 1)

        def run_case(n_total: int, n_zero: int, n_nan: int, min_inliers: int):
            xyz = a.xyz[:n_total].copy()
            uv = b.uv[:n_total].copy()
            des = a.des[:n_total].copy()
            # 光学 z = M_OPT[:, 2] · (P - e) = P[0]；设为 0 令 cam[:, 2] == 0.0
            for i in range(n_zero):
                xyz[i, 0] = 0.0
            for i in range(n_zero, n_zero + n_nan):
                xyz[i] = np.nan
            ka = KeyframeFeatures(uv, des, xyz, des, K, (720, 405), HALF_B)
            kb = KeyframeFeatures(uv, des, xyz, des, K, (720, 405), HALF_B)
            pairs = np.column_stack([np.arange(n_total), np.arange(n_total)])
            inl = np.arange(n_total, dtype=np.int32).reshape(-1, 1)
            with (mock.patch.object(nav_loop, "_match_mutual", return_value=pairs),
                  mock.patch.object(cv2, "solvePnPRansac", return_value=(True, rvec_id, tvec_id, inl)),
                  mock.patch.object(cv2, "solvePnPRefineLM", return_value=(rvec_id, tvec_id)),
                  warnings.catch_warnings(record=True) as caught):
                warnings.simplefilter("always", RuntimeWarning)
                res = relative_pose(ka, kb, LoopConfig(min_inliers=min_inliers))
            return res, caught

        # 2/100 坏点（<=10% 且 98 >= 50）：仅在 ~bad_z 上算误差，不除零、不污染 reproj_px
        (rel, why), caught = run_case(100, 1, 1, 50)
        self.assertEqual(why, "ok")
        assert rel is not None
        self.assertEqual(rel["inliers"], 98)
        self.assertTrue(math.isfinite(rel["reproj_px"]))
        self.assertEqual([w for w in caught if "divide by zero" in str(w.message)], [])

        # 12/100 坏点（>10%）：拒绝
        self.assertEqual(run_case(100, 6, 6, 50)[0], (None, "behind_camera"))

        # 1/50 坏点（<=10% 但有效点 49 < min_inliers=50）：拒绝
        self.assertEqual(run_case(50, 1, 0, 50)[0], (None, "behind_camera"))

    def test_verify_rejects_nan_metrics(self) -> None:
        lc = LoopCloser(LoopConfig(bow_candidates=0))
        lc.add_keyframe(0, pose(0.0, 0.0), 0.0, feat())
        lc.add_keyframe(1, pose(0.0, 0.0), 5.0, feat())
        r_offdiag = np.eye(3)
        r_offdiag[0, 1] = np.nan
        for R_bad in (np.full((3, 3), np.nan), r_offdiag):
            with mock.patch.object(nav_loop, "relative_pose",
                                   return_value=({"R_ab": R_bad, "t_ab": np.zeros(3), **OK_REL}, "ok")):
                self.assertEqual(lc._verify(0, 1), (None, "rotation_mismatch"))
        self.assertEqual(len(lc.yaw_checks), 0)
        for t_bad in (np.array([np.nan, 0.0, 0.0]), np.array([0.0, 0.0, np.nan])):
            with mock.patch.object(nav_loop, "relative_pose",
                                   return_value=({"R_ab": np.eye(3), "t_ab": t_bad, **OK_REL}, "ok")):
                self.assertEqual(lc._verify(0, 1), (None, "too_far"))
        lc._x[1] = np.array([np.nan, 0.0])
        with mock.patch.object(nav_loop, "relative_pose",
                               return_value=({"R_ab": np.eye(3), "t_ab": np.zeros(3), **OK_REL}, "ok")):
            self.assertEqual(lc._verify(0, 1), (None, "outside_drift_radius"))

    def test_optimize_failure_preserves_x_and_add_keyframe_rolls_back(self) -> None:
        pts = square_loop()
        last = len(pts) - 1
        lc = LoopCloser(LoopConfig(bow_candidates=0))
        found = walk(lc, pts, 0.05,
                     lambda a, b: ({"R_ab": np.eye(3), "t_ab": np.zeros(3), **OK_REL}, "ok")
                     if (a, b) == (0, last) else (None, "few_matches"))
        self.assertEqual(len(found), 1)
        x_snap = {k: v.copy() for k, v in lc._x.items()}
        w_snap = [L.weight for L in lc.loops]

        # optimize() 直接遇到求解异常或非有限解：返回 False 且不污染 _x 与回环权重
        for bad in (np.linalg.LinAlgError("singular"), ValueError("bad"), RuntimeError("Factor is exactly singular")):
            with mock.patch.object(nav_loop, "_solve_laplacian", side_effect=bad):
                self.assertIs(lc.optimize(), False)
            for k, v in x_snap.items():
                np.testing.assert_array_equal(lc._x[k], v)
            self.assertEqual([L.weight for L in lc.loops], w_snap)
        for bad_val in (np.nan, np.inf):
            with mock.patch.object(nav_loop, "_solve_laplacian",
                                   return_value=np.full((len(lc), 2), bad_val)):
                self.assertIs(lc.optimize(), False)
            for k, v in x_snap.items():
                np.testing.assert_array_equal(lc._x[k], v)

        # add_keyframe() 遇到 optimize 失败：保留新节点与里程链，完整回滚回环与状态
        prev_dist = lc._last_loop_dist_m
        prev_dr = lc._nodes[last].dr_xy.copy()
        next_dr = prev_dr + np.array([0.05, 0.02])
        expected_next_x = x_snap[last] + np.array([0.05, 0.02])
        f_first = lc._nodes[0].feat
        f_next = feat()

        def rel_next(map_kf, query, _cfg):
            if map_kf is f_first and query is f_next:
                return {"R_ab": np.eye(3), "t_ab": np.zeros(3), **OK_REL}, "ok"
            return None, "few_matches"

        with (mock.patch.object(nav_loop, "relative_pose", side_effect=rel_next),
              mock.patch.object(nav_loop, "_solve_laplacian",
                                side_effect=RuntimeError("Factor is exactly singular"))):
            acc = lc.add_keyframe(last + 1, pose(*next_dr), float(prev_dist) + 0.05, f_next)
        self.assertEqual(acc, [])
        self.assertIn(last + 1, lc)
        self.assertEqual(lc._order[-1], last + 1)
        np.testing.assert_allclose(lc._x[last + 1], expected_next_x, atol=1e-12)
        for k, v in x_snap.items():
            np.testing.assert_array_equal(lc._x[k], v)
        self.assertEqual(len(lc.loops), 1)
        self.assertEqual(lc._loop_anchored, {0, last})
        self.assertEqual(lc._last_loop_kf, last)
        self.assertEqual(lc._last_loop_idx, last)
        self.assertEqual(lc._last_loop_dist_m, prev_dist)
        self.assertGreaterEqual(lc.rejects.get("optimize_failed", 0), 1)

    def test_add_keyframe_accepts_zero_drift_loop_returning_zero_float(self) -> None:
        pts = square_loop()
        last = len(pts) - 1
        lc = LoopCloser(LoopConfig(bow_candidates=0))
        found = walk(lc, pts, 0.0,
                     lambda a, b: ({"R_ab": np.eye(3), "t_ab": np.zeros(3), **OK_REL}, "ok")
                     if (a, b) == (0, last) else (None, "few_matches"))
        self.assertEqual([(f["a"], f["b"]) for f in found], [(0, last)])
        self.assertEqual(len(lc.loops), 1)


class Lx4LoopHardeningTest(unittest.TestCase):
    """LX-4：Cauchy IRLS 权重冷启动去滞回、失败保留原权重，以及 break_segment() 断段与多分量求解。"""

    def test_optimize_resets_cauchy_weights_no_hysteresis(self) -> None:
        from neko_anyadance_body.backend.nav_loop import _Loop

        def build(order: tuple[int, ...], init_weights: tuple[float, ...]) -> LoopCloser:
            lc = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
            # 10 步向 +x 走（总 5 m），两条互相矛盾的 (0, 10) 回环边
            for k in range(11):
                lc.add_keyframe(k, pose(k * 0.5, 0.0), k * 0.5 * S, None)
            cand = [
                _Loop(0, 10, np.array([5.0, 0.0]), 0.10, {"inliers": 80}, weight=1.0),
                _Loop(0, 10, np.array([5.0, 3.0]), 0.10, {"inliers": 80}, weight=1.0),
                _Loop(0, 10, np.array([5.0, 0.0]), 0.10, {"inliers": 80}, weight=1.0),
            ]
            lc.loops = [_Loop(cand[i].a, cand[i].b, cand[i].z.copy(), cand[i].sigma,
                              dict(cand[i].info), weight=w)
                        for i, w in zip(order, init_weights)]
            return lc

        # 即使第一条真回环带着陈旧极小权重 1e-6，optimize() 也必须从 lw=1.0 重算并恢复权重
        lc_stale = build((0, 1, 2), (1e-6, 1.0, 1.0))
        lc_fresh = build((0, 1, 2), (1.0, 1.0, 1.0))
        lc_perm = build((1, 0, 2), (1.0, 1e-6, 0.01))
        d_stale = lc_stale.optimize()
        d_fresh = lc_fresh.optimize()
        lc_perm.optimize()
        self.assertIsNot(d_stale, False)
        self.assertIsNot(d_fresh, False)
        for k in range(11):
            np.testing.assert_allclose(lc_stale._x[k], lc_fresh._x[k], atol=1e-10)
            np.testing.assert_allclose(lc_perm._x[k], lc_fresh._x[k], atol=1e-10)
        # 两条一致边权重恢复为 >0.5，矛盾边被显著降权且写回 L.weight 供诊断
        self.assertGreater(lc_stale.loops[0].weight, 0.8)
        self.assertLess(lc_stale.loops[1].weight, 0.2)
        self.assertGreater(lc_stale.loops[2].weight, 0.8)
        self.assertAlmostEqual(lc_stale.loops[0].weight, lc_fresh.loops[0].weight, places=10)
        self.assertAlmostEqual(lc_stale.loops[1].weight, lc_fresh.loops[1].weight, places=10)
        self.assertAlmostEqual(lc_perm.loops[0].weight, lc_fresh.loops[1].weight, places=10)
        self.assertEqual(lc_stale.status()["loops_downweighted"], 1)

    def test_optimize_failure_preserves_existing_loop_weights(self) -> None:
        from neko_anyadance_body.backend.nav_loop import _Loop

        lc = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        for k in range(4):
            lc.add_keyframe(k, pose(float(k), 0.0), float(k) * S, None)
        lc.loops.append(_Loop(0, 3, np.array([3.0, 0.0]), 0.1, {"inliers": 60}, weight=0.42))
        x_snap = {k: v.copy() for k, v in lc._x.items()}

        for patch_kw in ({"side_effect": RuntimeError("Factor is exactly singular")},
                         {"return_value": np.full((4, 2), np.nan)},
                         {"return_value": np.full((4, 2), np.inf)}):
            with mock.patch.object(nav_loop, "_solve_laplacian", **patch_kw):
                self.assertIs(lc.optimize(), False)
            self.assertEqual(lc.loops[0].weight, 0.42)
            for k, v in x_snap.items():
                np.testing.assert_array_equal(lc._x[k], v)

        # add_keyframe() 失败回滚时也保留原有回环的 L.weight
        f0 = feat()
        f4 = feat()
        lc._nodes[0].feat = f0
        lc._nodes[3].dist_m = 5.0
        with (mock.patch.object(nav_loop, "relative_pose",
                                return_value=({"R_ab": np.eye(3), "t_ab": np.array([3.0, 0.0, 0.0]),
                                               **OK_REL}, "ok")),
              mock.patch.object(nav_loop, "_solve_laplacian", return_value=np.full((5, 2), np.nan))):
            acc = lc.add_keyframe(4, pose(3.0, 0.0), 6.0, f4)
        self.assertEqual(acc, [])
        self.assertEqual(len(lc.loops), 1)
        self.assertEqual(lc.loops[0].weight, 0.42)

    def test_break_segment_disconnects_odometry_and_anchors_components(self) -> None:
        from neko_anyadance_body.backend.nav_loop import _Loop, _solve_laplacian

        lc = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        self.assertEqual(lc.status()["segments"], 0)
        lc.break_segment()  # 空图空操作
        lc.add_keyframe(0, pose(0.0, 0.0), 0.0, None)
        lc.add_keyframe(1, pose(1.0, 0.0), 1.0 * S, None)
        # 模拟段 0 已有平移修正，下一段起点不应继承段 0 偏移
        lc._x[1] = np.array([1.5, -0.5])
        lc.break_segment()
        lc.break_segment()  # 重复调用幂等
        with self.assertRaises(ValueError):
            lc.add_keyframe(1, pose(2.0, 0.0), 2.0 * S, None)  # 非递增 id 不得消耗断段标记
        lc.add_keyframe(2, pose(100.0, 50.0), 2.0 * S, None)
        lc.add_keyframe(3, pose(101.0, 50.0), 3.0 * S, None)
        self.assertEqual(lc.status()["segments"], 2)
        np.testing.assert_allclose(lc._x[2], [100.0, 50.0], atol=1e-12)
        np.testing.assert_allclose(lc._x[3], [101.0, 50.0], atol=1e-12)

        # 多分量独立求解：不奇异、无 NaN、两段各自保持锚定，不互相拉扯
        res = lc.optimize()
        self.assertIsNot(res, False)
        np.testing.assert_allclose(lc._x[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(lc._x[1], [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(lc._x[2], [100.0, 50.0], atol=1e-12)
        np.testing.assert_allclose(lc._x[3], [101.0, 50.0], atol=1e-12)

        # 段 1 内部回环只拉段 1，不动段 0
        lc.loops.append(_Loop(2, 3, np.array([1.0, 0.5]), 0.05, {"inliers": 80}))
        self.assertIsNot(lc.optimize(), False)
        np.testing.assert_allclose(lc._x[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(lc._x[1], [1.0, 0.0], atol=1e-12)
        self.assertGreater(lc._x[3][1], 50.2)

        # 跨段回环 (0, 2) 连通两段后：仅锚定 0，段 1 刚性吸到段 0，段 0 零张力
        lc.loops = [_Loop(0, 2, np.array([2.0, -1.0]), 0.05, {"inliers": 80})]
        self.assertIsNot(lc.optimize(), False)
        np.testing.assert_allclose(lc._x[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(lc._x[1], [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(lc._x[2], [2.0, -1.0], atol=1e-9)
        np.testing.assert_allclose(lc._x[3], [3.0, -1.0], atol=1e-9)

        # 全部孤立节点（0 条里程边、0 条回环边）也不奇异
        lc_iso = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        lc_iso.add_keyframe(0, pose(0.0, 0.0), 0.0, None)
        lc_iso.break_segment()
        lc_iso.add_keyframe(1, pose(5.0, -2.0), 0.0, None)
        lc_iso.break_segment()
        lc_iso.add_keyframe(2, pose(-3.0, 4.0), 0.0, None)
        self.assertEqual(lc_iso.status()["segments"], 3)
        self.assertEqual(lc_iso.optimize(), 0.0)
        np.testing.assert_allclose(lc_iso._x[2], [-3.0, 4.0], atol=1e-12)

        # 直接校验 _solve_laplacian 多锚点接口
        x_dir = _solve_laplacian(
            3, np.array([], int), np.array([], int), np.zeros((0, 2)), np.array([], float),
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), anchors=np.array([0, 1, 2]),
        )
        np.testing.assert_allclose(x_dir, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], atol=1e-12)

    def test_coverage_with_disconnected_segments(self) -> None:
        # 连续递增 dist_m：段 0 锚定在 1，断段后段 1 未锚定，不计入跨段跳变距离 (12-10)
        lc = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        lc.add_keyframe(0, pose(0.0, 0.0), 0.0, None)
        lc.add_keyframe(1, pose(1.0, 0.0), 10.0, None)
        lc._loop_anchored.update({0, 1})
        lc.break_segment()
        lc.add_keyframe(2, pose(50.0, 0.0), 12.0, None)
        lc.add_keyframe(3, pose(51.0, 0.0), 15.0, None)
        cv = lc.coverage()
        self.assertEqual(cv["uncovered_since_kf"], 2)
        # LX-12：dist_m 已是世界米（12.0 -> 15.0 = 3.0 m），不再重复乘 world_scale
        self.assertEqual(cv["uncovered_m"], 3.0)
        self.assertAlmostEqual(cv["uncovered_frac"], 3.0 / 13.0, places=4)

        # 断段后 dist_m 归零也不得把 uncovered_m 误钳为 0
        lc_rst = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        lc_rst.add_keyframe(0, pose(0.0, 0.0), 0.0, None)
        lc_rst.add_keyframe(1, pose(1.0, 0.0), 10.0, None)
        lc_rst._loop_anchored.update({0, 1})
        lc_rst.break_segment()
        lc_rst.add_keyframe(2, pose(0.0, 0.0), 0.0, None)
        lc_rst.add_keyframe(3, pose(1.0, 0.0), 5.0, None)
        cv_rst = lc_rst.coverage()
        self.assertEqual(cv_rst["uncovered_since_kf"], 2)
        # LX-12：dist_m 已是世界米（0.0 -> 5.0 = 5.0 m），不再重复乘 world_scale
        self.assertEqual(cv_rst["uncovered_m"], 5.0)
        self.assertAlmostEqual(cv_rst["uncovered_frac"], 5.0 / 15.0, places=4)

        # 段 1 末帧被锚定后 uncovered_m 归零
        lc_rst._loop_anchored.add(3)
        cv_anc = lc_rst.coverage()
        self.assertEqual(cv_anc["uncovered_since_kf"], 3)
        self.assertEqual(cv_anc["uncovered_m"], 0.0)

        # 两段全无回环：uncovered_frac == 1.0
        lc_none = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        lc_none.add_keyframe(0, pose(0.0, 0.0), 0.0, None)
        lc_none.add_keyframe(1, pose(1.0, 0.0), 10.0, None)
        lc_none.break_segment()
        lc_none.add_keyframe(2, pose(0.0, 0.0), 0.0, None)
        lc_none.add_keyframe(3, pose(1.0, 0.0), 5.0, None)
        cv_none = lc_none.coverage()
        self.assertEqual(cv_none["uncovered_since_kf"], 0)
        self.assertAlmostEqual(cv_none["uncovered_frac"], 1.0, places=6)


class Lx13BowShortFrameTest(unittest.TestCase):
    """LX-13：des3d < min_inliers 的短帧不得入 BoW，且不影响查询与 has_features 不变量。"""

    @staticmethod
    def _make_feat(n_des: int, n_des3d: int, seed: int) -> KeyframeFeatures:
        rng = np.random.default_rng(seed)
        uv = rng.uniform(0, 700, (n_des, 2)).astype(np.float32)
        des = rng.integers(0, 256, (n_des, 32), dtype=np.uint8)
        xyz = np.column_stack([rng.uniform(2.0, 5.0, n_des3d), rng.uniform(-2.0, 2.0, n_des3d),
                               rng.uniform(-1.0, 0.5, n_des3d)]).astype(np.float32)
        des3d = des[:n_des3d].copy() if n_des3d <= n_des else rng.integers(0, 256, (n_des3d, 32), dtype=np.uint8)
        return KeyframeFeatures(uv, des, xyz, des3d, K, (720, 405), HALF_B)

    def test_short_des3d_boundary_and_has_features_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vpath = BowCandidateTest._vocab(td)
            cfg = LoopConfig(bow_candidates=4, bow_shortlist=32, bow_vocab=vpath, min_inliers=50)
            lc = LoopCloser(cfg)
            self.assertTrue(lc.status()["bow_ready"])
            # 0: des 很长(400)但 des3d=49 == min_inliers-1 -> 不入 BoW，但 has_features 仍为 True（OR-15/FD-3）
            lc.add_keyframe(0, pose(0.0, 0.0), 0.0, self._make_feat(400, 49, seed=10))
            self.assertEqual(lc.status()["bow_docs"], 0)
            self.assertTrue(lc.has_features(0))
            # 1: des=0 但 des3d=60 -> 无 2D 描述子，不入 BoW
            lc.add_keyframe(1, pose(0.5, 0.0), 1.0, self._make_feat(0, 60, seed=11))
            self.assertEqual(lc.status()["bow_docs"], 0)
            self.assertFalse(lc.has_features(1))
            # 2: des=200, des3d=50 == min_inliers -> 达标入 BoW
            lc.add_keyframe(2, pose(1.0, 0.0), 2.0, self._make_feat(200, 50, seed=12))
            self.assertEqual(lc.status()["bow_docs"], 1)
            self.assertTrue(lc.has_features(2))
            # 3: des=4, des3d=2 -> OR-15 边界：has_features 为 True，但不入 BoW
            lc.add_keyframe(3, pose(1.5, 0.0), 3.0, self._make_feat(4, 2, seed=13))
            self.assertEqual(lc.status()["bow_docs"], 1)
            self.assertTrue(lc.has_features(3))

    def test_short_frames_do_not_evict_shortlist_and_can_still_query(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vpath = BowCandidateTest._vocab(td)
            fa, fb = scene_pair(yaw_R(3.0), np.array([0.2, 0.0, 0.0]), n=600, seed=21)
            cfg = LoopConfig(bow_candidates=4, bow_shortlist=32, bow_vocab=vpath, min_inliers=50)
            lc = LoopCloser(cfg)
            lc.add_keyframe(0, pose(0.0, 0.0), 0.0, fa)
            # 插入 40 帧短帧（> shortlist=32），且描述子取自 fb（norm="min" 下若入库会满分霸榜）
            short_des = fb.des[:10].copy()
            short_uv = fb.uv[:10].copy()
            short_xyz = fb.xyz[:10].copy()
            for i in range(1, 41):
                sf = KeyframeFeatures(short_uv, short_des, short_xyz, short_des, K, (720, 405), HALF_B)
                lc.add_keyframe(i, pose(float(i) * 0.2, 0.0), float(i) * 0.5, sf)
            self.assertEqual(lc.status()["bow_docs"], 1)
            # 查询帧 41：无 3D 点（des3d=0）但有全量 des，仍能通过 BoW 检索到 0 号且自身不入 BoW
            q_only = KeyframeFeatures(fb.uv, fb.des, np.zeros((0, 3), np.float32),
                                      np.zeros((0, 32), np.uint8), K, (720, 405), HALF_B)
            lc.add_keyframe(41, pose(0.2, 0.0, 3.0), 25.0, q_only)
            self.assertEqual(lc.status()["bow_docs"], 1)
            self.assertIn(0, lc._bow_candidates(41, lc._nodes[41]))


class Lx12CoverageAndStatusTest(unittest.TestCase):
    """LX-12：uncovered_m 不重复乘 world_scale、降权边剔出 _loop_anchored、dict 查找一致性与 path_since 非负守卫。"""

    def test_uncovered_m_not_double_scaled_by_world_scale(self) -> None:
        for ws in (0.5, S, 1.0, 1.25):
            lc = LoopCloser(LoopConfig(world_scale=ws, bow_candidates=0))
            for k, d in enumerate((0.0, 10.0, 20.0)):
                lc.add_keyframe(k, pose(float(k), 0.0), d, None)
            cv0 = lc.coverage()
            self.assertEqual(cv0["uncovered_m"], 20.0, f"ws={ws}")
            self.assertAlmostEqual(cv0["uncovered_frac"], 1.0, places=6)
            lc._loop_anchored.update({0, 1})
            cv1 = lc.coverage()
            self.assertEqual(cv1["uncovered_since_kf"], 1)
            self.assertEqual(cv1["uncovered_m"], 10.0, f"ws={ws}")
            self.assertAlmostEqual(cv1["uncovered_frac"], 0.5, places=6)

    def test_downweighted_loop_excluded_and_restored_on_rollback_or_recovery(self) -> None:
        from neko_anyadance_body.backend.nav_loop import _ANCHOR_MIN_WEIGHT, _Loop

        cfg = LoopConfig(world_scale=S, bow_candidates=0, odo_sigma0_m=0.02, odo_sigma_frac=0.02,
                         loop_sigma_m=0.05, loop_sigma_frac=0.0, max_offset_m=8.0, max_candidates=20)
        lc = LoopCloser(cfg)
        feats: list[KeyframeFeatures] = []
        for k in range(11):
            f = feat()
            feats.append(f)
            with mock.patch.object(nav_loop, "relative_pose", return_value=(None, "few_matches")):
                lc.add_keyframe(k, pose(k * 0.5, 0.0), float(k) * 1.0, f)
        # 两条一致强回环锚定 (0, 8)；首轮优化后 _loop_anchored == {0, 8}，末段未覆盖 2.0 m
        lc.loops = [
            _Loop(0, 8, np.array([4.0, 0.0]), 0.05, {"inliers": 80}, weight=0.01),
            _Loop(0, 8, np.array([4.0, 0.0]), 0.05, {"inliers": 80}, weight=0.01),
        ]
        self.assertIsNot(lc.optimize(), False)
        self.assertTrue(all(L.weight >= _ANCHOR_MIN_WEIGHT for L in lc.loops))
        self.assertEqual(lc._loop_anchored, {0, 8})
        self.assertEqual(lc.coverage()["uncovered_since_kf"], 8)
        self.assertEqual(lc.coverage()["uncovered_m"], 2.0)

        # add_keyframe 加入一条与里程/主链强烈矛盾的 (2, 11) 回环（残差在漂移半径内但被 Cauchy 降权）
        f11 = feat()
        f2 = feats[2]
        # kf 2 在 (1.0, 0.0)，kf 11 在 (5.5, 0.0)，偏移 +1.8 追踪米（≈1.36 世界米 <= drift_radius≈1.78 m）
        def rel_outlier(map_kf, query, _cfg):
            if map_kf is f2 and query is f11:
                return {"R_ab": np.eye(3), "t_ab": np.array([4.5, 1.8, 0.0]), **OK_REL}, "ok"
            return None, "few_matches"

        with mock.patch.object(nav_loop, "relative_pose", side_effect=rel_outlier):
            acc = lc.add_keyframe(11, pose(5.5, 0.0), 15.0, f11)
        self.assertEqual(len(acc), 1)
        self.assertLess(lc.loops[-1].weight, _ANCHOR_MIN_WEIGHT)
        self.assertEqual(lc.status()["loops_downweighted"], 1)
        self.assertEqual(lc._loop_anchored, {0, 8})
        cv = lc.coverage()
        self.assertEqual(cv["anchored_kf"], 2)
        self.assertEqual(cv["uncovered_since_kf"], 8)
        self.assertEqual(cv["uncovered_m"], 7.0)

        # 直接 optimize() 失败不得改写 _loop_anchored 或回环权重
        w_before = [L.weight for L in lc.loops]
        with mock.patch.object(nav_loop, "_solve_laplacian", side_effect=RuntimeError("singular")):
            self.assertIs(lc.optimize(), False)
        self.assertEqual(lc._loop_anchored, {0, 8})
        self.assertEqual([L.weight for L in lc.loops], w_before)

        # add_keyframe() 触发 optimize() 失败时完整回滚 _loop_anchored（不泄漏新帧也不复活降权帧）
        f12 = feat()

        def rel_fail(map_kf, query, _cfg):
            if map_kf is f2 and query is f12:
                return {"R_ab": np.eye(3), "t_ab": np.array([5.0, 0.0, 0.0]), **OK_REL}, "ok"
            return None, "few_matches"

        with (mock.patch.object(nav_loop, "relative_pose", side_effect=rel_fail),
              mock.patch.object(nav_loop, "_solve_laplacian", side_effect=RuntimeError("singular"))):
            acc_fail = lc.add_keyframe(12, pose(6.0, 0.0), 16.0, f12)
        self.assertEqual(acc_fail, [])
        self.assertEqual(lc._loop_anchored, {0, 8})
        self.assertEqual(len(lc.loops), 3)
        self.assertEqual([L.weight for L in lc.loops], w_before)

        # 当与 (2, 11) 一致的多条强边加入后，冷启动恢复权重并重新纳入 _loop_anchored
        lc.loops.extend([
            _Loop(2, 11, np.array([4.5, 1.8]), 0.05, {"inliers": 80}, weight=0.01),
            _Loop(2, 11, np.array([4.5, 1.8]), 0.05, {"inliers": 80}, weight=0.01),
            _Loop(2, 11, np.array([4.5, 1.8]), 0.05, {"inliers": 80}, weight=0.01),
            _Loop(2, 11, np.array([4.5, 1.8]), 0.05, {"inliers": 80}, weight=0.01),
        ])
        self.assertIsNot(lc.optimize(), False)
        self.assertGreaterEqual(lc.loops[2].weight, _ANCHOR_MIN_WEIGHT)
        self.assertIn(2, lc._loop_anchored)
        self.assertIn(11, lc._loop_anchored)

    def test_coverage_dict_lookup_parity_large_graph(self) -> None:
        from neko_anyadance_body.backend.nav_loop import _Node

        lc = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        n = 2000
        for i in range(n):
            kid = i * 3 + 7
            lc._nodes[kid] = _Node(np.eye(3), np.array([float(i) * 0.5, 0.0]), float(i) * 0.5, None)
            lc._order.append(kid)
            lc._x[kid] = np.array([float(i) * 0.5, 0.0])
        anchored_ids = {i * 3 + 7 for i in range(0, 1501, 5)}
        lc._loop_anchored.update(anchored_ids)
        lc._loop_anchored.add(999999)  # 不存在的 id 必须被忽略
        cv = lc.coverage()
        valid_ref = [k for k in lc._loop_anchored if k in lc._nodes]
        last_ref = max(lc._order.index(k) for k in valid_ref)
        tail_k_ref = lc._order[last_ref]
        tail_m_ref = lc._nodes[lc._order[-1]].dist_m - lc._nodes[tail_k_ref].dist_m
        total_m_ref = lc._nodes[lc._order[-1]].dist_m - lc._nodes[lc._order[0]].dist_m
        self.assertEqual(cv["anchored_kf"], len(anchored_ids))
        self.assertEqual(cv["uncovered_since_kf"], tail_k_ref)
        self.assertEqual(cv["uncovered_m"], round(tail_m_ref, 1))
        self.assertAlmostEqual(cv["uncovered_frac"], round(tail_m_ref / total_m_ref, 4), places=6)

    def test_status_path_since_last_loop_non_negative_across_break_segment(self) -> None:
        # 1) 空图
        lc = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        self.assertEqual(lc.status()["path_since_last_loop_m"], 0.0)

        # 2) 无回环且断段后 dist_m 归零（不得为 5.0 - 20.0 = -15.0）
        lc.add_keyframe(0, pose(0.0, 0.0), 20.0, None)
        lc.add_keyframe(1, pose(1.0, 0.0), 30.0, None)
        lc.break_segment()
        lc.add_keyframe(2, pose(0.0, 0.0), 0.0, None)
        lc.add_keyframe(3, pose(1.0, 0.0), 5.0, None)
        st_none = lc.status()
        self.assertEqual(st_none["path_since_last_loop_m"], 15.0)
        self.assertEqual(st_none["path_since_last_loop_m"], st_none["uncovered_m"])

        # 3) 真实 add_keyframe 接受回环后 break_segment() + dist_m 归零
        lc2 = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        f0, f1 = feat(), feat()
        lc2.add_keyframe(0, pose(0.0, 0.0), 0.0, f0)
        with mock.patch.object(nav_loop, "relative_pose",
                               return_value=({"R_ab": np.eye(3), "t_ab": np.zeros(3), **OK_REL}, "ok")):
            acc = lc2.add_keyframe(1, pose(0.0, 0.0), 10.0, f1)
        self.assertEqual(len(acc), 1)
        self.assertEqual(lc2.status()["path_since_last_loop_m"], 0.0)
        lc2.break_segment()
        lc2.add_keyframe(2, pose(0.0, 0.0), 0.0, None)
        self.assertEqual(lc2.status()["path_since_last_loop_m"], 0.0)
        lc2.add_keyframe(3, pose(1.0, 0.0), 4.5, None)
        st2 = lc2.status()
        self.assertEqual(st2["path_since_last_loop_m"], 4.5)
        self.assertEqual(st2["path_since_last_loop_m"], st2["uncovered_m"])
        # 最新段内再次发生回环后，只计该回环之后增量
        lc2._last_loop_kf = 3
        lc2._last_loop_idx = 3
        lc2._last_loop_dist_m = 4.5
        lc2.add_keyframe(4, pose(2.0, 0.0), 7.0, None)
        self.assertEqual(lc2.status()["path_since_last_loop_m"], 2.5)

        # 4) 断段后 dist_m 跳升：跳过跨段跳变，与 coverage() 一致
        lc_jmp = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        lc_jmp.add_keyframe(0, pose(0.0, 0.0), 0.0, None)
        lc_jmp.add_keyframe(1, pose(1.0, 0.0), 10.0, None)
        lc_jmp._last_loop_kf, lc_jmp._last_loop_idx, lc_jmp._last_loop_dist_m = 1, 1, 10.0
        lc_jmp._loop_anchored.update({0, 1})
        lc_jmp.break_segment()
        lc_jmp.add_keyframe(2, pose(2.0, 0.0), 50.0, None)
        lc_jmp.add_keyframe(3, pose(3.0, 0.0), 53.0, None)
        st_jmp = lc_jmp.status()
        self.assertEqual(st_jmp["path_since_last_loop_m"], 3.0)
        self.assertEqual(st_jmp["uncovered_m"], 3.0)

        # 5) 单段内 dist_m 回退或 NaN：钳位为 0.0（有限非负）
        lc_drop = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        lc_drop.add_keyframe(0, pose(0.0, 0.0), 0.0, None)
        lc_drop.add_keyframe(1, pose(1.0, 0.0), 10.0, None)
        lc_drop._last_loop_kf, lc_drop._last_loop_idx, lc_drop._last_loop_dist_m = 1, 1, 10.0
        lc_drop.add_keyframe(2, pose(2.0, 0.0), 2.0, None)
        self.assertEqual(lc_drop.status()["path_since_last_loop_m"], 0.0)
        lc_drop.add_keyframe(3, pose(3.0, 0.0), float("nan"), None)
        self.assertEqual(lc_drop.status()["path_since_last_loop_m"], 0.0)


    def test_break_segment_preserve_offset_avoids_stationary_ghost_jump(self) -> None:
        """原地 yaw_jump 断段（preserve_offset=True）沿用已累积回环偏移，防止凭空跳回旧 DR 坐标；
        但与重生/传送断段（preserve_offset=False）叠加时以 False 优先。"""
        from neko_anyadance_body.backend.nav_loop import _Loop

        lc = LoopCloser(LoopConfig(world_scale=S, bow_candidates=0))
        lc.add_keyframe(0, pose(0.0, 0.0), 0.0, None)
        lc.add_keyframe(1, pose(1.0, 0.0), 1.0 * S, None)
        # 模拟段 0 经回环后累积了 [+1.5, -0.8] 偏移（真位置 [2.5, -0.8]，原始 DR [1.0, 0.0]）
        lc._x[1] = np.array([2.5, -0.8])

        # 1) 纯原地 yaw_jump：断段但 preserve_offset=True ⇒ 新段锚定在 [2.5, -0.8] 而非原始 [1.0, 0.0]
        lc.break_segment(preserve_offset=True)
        lc.add_keyframe(2, pose(1.0, 0.0), 1.0 * S, None)
        lc.add_keyframe(3, pose(1.5, 0.2), 1.5 * S, None)
        self.assertEqual(lc.status()["segments"], 2)
        np.testing.assert_allclose(lc._x[2], [2.5, -0.8], atol=1e-12)
        np.testing.assert_allclose(lc._x[3], [3.0, -0.6], atol=1e-12)

        # 多分量 optimize() 保持段 1 在继承锚点，不跳回原始 DR [1.0, 0.0]
        self.assertIsNot(lc.optimize(), False)
        np.testing.assert_allclose(lc._x[2], [2.5, -0.8], atol=1e-12)
        np.testing.assert_allclose(lc._x[3], [3.0, -0.6], atol=1e-12)

        # 新回环桥接段 0 与段 1 后，段 1 仍可自由吸附到回环观测，不扯动段 0
        lc.loops.append(_Loop(0, 2, np.array([2.2, -0.5]), 0.05, {"inliers": 80}))
        self.assertIsNot(lc.optimize(), False)
        np.testing.assert_allclose(lc._x[0], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(lc._x[2], [2.2, -0.5], atol=1e-9)
        np.testing.assert_allclose(lc._x[3], [2.7, -0.3], atol=1e-9)

        # 2) 先 preserve_offset=True 再 False（如快转后紧跟重生）⇒ 必须以 False 重置到新 DR 坐标
        lc.break_segment(preserve_offset=True)
        lc.break_segment(preserve_offset=False)
        lc.add_keyframe(4, pose(50.0, 20.0), 2.0 * S, None)
        np.testing.assert_allclose(lc._x[4], [50.0, 20.0], atol=1e-12)

        # 3) 先 False 再 True ⇒ 同样不得被 True 覆盖
        lc.break_segment(preserve_offset=False)
        lc.break_segment(preserve_offset=True)
        lc.add_keyframe(5, pose(80.0, -10.0), 2.5 * S, None)
        np.testing.assert_allclose(lc._x[5], [80.0, -10.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
