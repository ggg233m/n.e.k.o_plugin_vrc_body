from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_bow import BowVocabulary
from neko_anyadance_body.backend.nav_loop import M_OPT, KeyframeFeatures, LoopConfig
from neko_anyadance_body.backend import nav_xsession as XS
from neko_anyadance_body.backend.nav_xsession import (BowIndex, XSessionConfig, XSessionTracker,
                                                      align_into, align_into_auto,
                                                      align_world_tree, build_index,
                                                      estimate_gauge, load_index,
                                                      session_pose_table, _same_scale)

K = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])
SIZE = (320, 240)


def make_vocab(path: Path, seed: int = 0) -> BowVocabulary:
    rng = np.random.default_rng(seed)
    des = rng.integers(0, 255, (4000, 32), dtype=np.uint8)
    v = BowVocabulary(branching=4, depth=2, seed=seed).train(des, iters=3)
    v.save(str(path))
    return v


def project(xyz: np.ndarray) -> np.ndarray:
    uv = xyz[:, :2] / xyz[:, 2:3]
    return (uv * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])).astype(np.float32)


def make_place(rng: np.random.Generator, center: np.ndarray, spread: float, n: int):
    """一个"地点"= 一组物理点 + 各自的描述子（绑定：同描述子 ⇒ 同物理点）。"""
    W = center + rng.uniform(-spread, spread, (n, 3))
    des = rng.integers(0, 255, (n, 32), dtype=np.uint8)
    return W, des


def view_of(W: np.ndarray, des: np.ndarray, cam_t: np.ndarray):
    """同一地点从 cam_t 处看：P = base 系 3D 点，uv = 光学位投影（X_opt = P_base @ M_OPT）。"""
    P = W - cam_t
    X = P @ M_OPT
    return P.astype(np.float32), project(X), des


def feat_from(xyz: np.ndarray, uv: np.ndarray, des: np.ndarray) -> KeyframeFeatures:
    return KeyframeFeatures(uv, des, xyz, des, K, SIZE, 0.03)


def write_session(wdir: Path, sid: str, kfs: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
                  T_maps: list[np.ndarray], dists: list[float], status: str = "complete") -> Path:
    """按 nav_memory 的会话落盘格式写一个会话目录（kf npz 字段同 encode_features）。"""
    sdir = wdir / "sessions" / sid
    (sdir / "kf").mkdir(parents=True, exist_ok=True)
    ids, has = [], []
    for kf_id, xyz, _uv, des in kfs:
        np.savez_compressed(sdir / "kf" / f"{kf_id:06d}.npz",
                            xyz=xyz.astype(np.float16), des3d=np.asarray(des, np.uint8),
                            K=K, size=np.asarray(SIZE, np.int32), eye_y=np.float32(0.03),
                            n_kp=np.int32(len(des)))
        ids.append(kf_id)
        has.append(True)
    n = len(kfs)
    np.savez_compressed(sdir / "poses.npz", ids=np.asarray(ids, np.int32),
                        T_map=np.asarray(T_maps, np.float32),
                        T_dr=np.zeros((n, 4, 4), np.float32),
                        dist_m=np.asarray(dists, np.float32),
                        t_s=np.zeros(n, np.float32), has_feat=np.asarray(has, bool))
    (sdir / "session.json").write_text(json.dumps(
        {"session_id": sid, "status": status, "features": n}), encoding="utf-8")
    return sdir


def eye(n: int) -> list[np.ndarray]:
    return [np.eye(4) for _ in range(n)]


class XSessionTestBase(unittest.TestCase):
    """两个历史会话（A/B，各含 place1 视角）+ 一个 tiny 词汇树。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.wdir = self.root / "wrld_test-abc"
        self.vpath = self.root / "vocab.npz"
        make_vocab(self.vpath)
        rng = np.random.default_rng(7)
        # place1 = 一组绑定 (物理点, 描述子)；三个会话从不同相机位置看同一批点。
        W1, self.des1 = make_place(rng, np.array([3.0, 0.0, 0.5]), 1.2, 90)
        W2, des2 = make_place(rng, np.array([13.0, 0.0, 0.5]), 1.2, 90)
        W3, des3 = make_place(rng, np.array([33.0, 0.0, 0.5]), 1.2, 90)
        a0 = view_of(W1, self.des1, np.zeros(3))
        a1 = view_of(W2, des2, np.array([10.0, 0.0, 0.0]))
        b0 = view_of(W1, self.des1, np.array([0.3, 0.0, 0.0]))
        b1 = view_of(W3, des3, np.array([30.0, 0.0, 0.0]))
        self.W1 = W1
        self.a0 = a0
        write_session(self.wdir, "A", [(0, *a0), (1, *a1)], eye(2), [0.0, 10.0])
        write_session(self.wdir, "B", [(0, *b0), (1, *b1)], eye(2), [0.0, 10.0])
        self.cfg = XSessionConfig(
            vocab=str(self.vpath), query_top=4, verify_max=2, min_session_kf=2,
            reconfirm_path_m=1.5,
            loop=LoopConfig(min_inliers=50, max_offset_m=6.0, yaw_tol_deg=6.0, min_coverage=0.12))

    def tearDown(self) -> None:
        # 后台装载线程可能还在写索引缓存，join 掉再清临时目录（Windows 下目录非空会炸 cleanup）。
        tr = getattr(self, "tr", None)
        if tr is not None:
            tr.join(timeout=30.0)
        self._tmp.cleanup()


class TestIndexBuildLoad(XSessionTestBase):
    def test_build_and_query_finds_revisit(self) -> None:
        idx, info = build_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertIsNone(info.get("reason"))
        self.assertEqual(idx.n_docs, 4)
        self.assertEqual(sorted(idx.sessions()), ["A", "B"])
        # place1 的一个新视角（同一批物理点、相机挪 0.1 m）→ 应排到 A kf0 / B kf0 前列
        q = view_of(self.W1, self.des1, np.array([0.1, 0.0, 0.0]))
        with_boot = feat_from(*q)
        words = idx.vocab.transform(with_boot.des3d)
        hits = idx.query(words, top_n=4)
        top2 = {idx.sids[i] for i, _s in hits[:2]}
        self.assertTrue(top2 <= {"A", "B"}, f"top2={hits}")

    def test_load_cache_matches_build(self) -> None:
        idx0, _ = build_index(self.cfg, self.wdir, exclude_sid=None)
        idx1, info = load_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertEqual(info.get("source"), "cache")
        self.assertEqual(idx0.n_docs, idx1.n_docs)
        q = view_of(self.W1, self.des1, np.array([0.1, 0.0, 0.0]))
        words = idx1.vocab.transform(q[2])
        self.assertEqual(idx0.query(words, 4), idx1.query(words, 4))

    def test_new_session_triggers_rebuild(self) -> None:
        build_index(self.cfg, self.wdir, exclude_sid=None)
        Wc, desc = make_place(np.random.default_rng(21), np.array([50.0, 0.0, 0.5]), 1.2, 90)
        c0 = view_of(Wc, desc, np.array([48.0, 0.0, 0.0]))
        c1 = view_of(Wc, desc, np.array([47.0, 0.0, 0.0]))
        write_session(self.wdir, "C", [(0, *c0), (1, *c1)], eye(2), [0.0, 5.0])   # ≥ min_session_kf
        idx, info = load_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertEqual(info.get("source"), "rebuild")
        self.assertIn("C", idx.sessions())

    def test_min_kf_filter(self) -> None:
        Wc, desc = make_place(np.random.default_rng(21), np.array([50.0, 0.0, 0.5]), 1.2, 90)
        c0 = view_of(Wc, desc, np.zeros(3))
        write_session(self.wdir, "tiny", [(0, *c0)], eye(1), [0.0])   # features=1 < min 2
        idx, _ = build_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertNotIn("tiny", idx.sessions())


    def test_index_skips_other_world_scale(self) -> None:
        """头像缩放改了 world_scale 的会话不进同一索引（双目单位差一个倍数）；没记的旧会话照收。"""
        meta = json.loads((self.wdir / "sessions" / "B" / "session.json").read_text(encoding="utf-8"))
        (self.wdir / "sessions" / "B" / "session.json").write_text(
            json.dumps({**meta, "world_scale": 0.84}), encoding="utf-8")
        idx, _ = build_index(self.cfg, self.wdir, exclude_sid=None, world_scale=0.755)
        self.assertEqual(sorted(idx.sessions()), ["A"])
        idx, _ = build_index(self.cfg, self.wdir, exclude_sid=None, world_scale=0.84)
        self.assertEqual(sorted(idx.sessions()), ["A", "B"])
        idx, _ = build_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertEqual(sorted(idx.sessions()), ["A", "B"])


class TestBowAddWords(unittest.TestCase):
    def test_add_words_matches_add(self) -> None:
        rng = np.random.default_rng(3)
        des = rng.integers(0, 255, (500, 32), dtype=np.uint8)
        v = BowVocabulary(branching=4, depth=2, seed=0).train(des, iters=3)
        q = rng.integers(0, 255, (300, 32), dtype=np.uint8)
        b1 = BowIndex(v)
        for i in range(5):
            b1.add(i, des[i * 100:(i + 1) * 100])
        b2 = BowIndex(v)
        for i in range(5):
            b2.add_words(i, v.transform(des[i * 100:(i + 1) * 100]))
        self.assertEqual(b1.query(q, 5), b2.query(q, 5))

    def test_l1_norm_stops_short_doc_domination(self) -> None:
        """跨会话打分回归（2026-10-02 wrld_home 025013 零确认的根因之一）：

        "min" 口径下，词数悬殊时（查询 400 词 vs 文档 20 词）短文档即使内容完全无关
        也趋近满分霸榜；"l1" 对称口径必须把它压下去、让真匹配排前。
        """
        rng = np.random.default_rng(5)
        des = rng.integers(0, 255, (4000, 32), dtype=np.uint8)
        v = BowVocabulary(branching=4, depth=2, seed=0).train(des, iters=3)
        idx = BowIndex(v, cap_docs=64)
        # doc0：真匹配（与查询同分布的 400 词）；doc1..9：无关短文档（各 20 词）
        q_des = rng.integers(0, 255, (400, 32), dtype=np.uint8)
        idx.add(0, q_des)
        for i in range(1, 10):
            idx.add(i, rng.integers(0, 255, (20, 32), dtype=np.uint8))
        words = v.transform(q_des)
        s_min = dict(idx.query_words(words, top_n=10, norm="min"))
        s_l1 = dict(idx.query_words(words, top_n=10, norm="l1"))
        # "min"：短文档接近满分（复现霸榜）；"l1"：doc0 必须第一，且短文档分数不得高于真匹配
        self.assertGreater(min(s_min[i] for i in range(1, 10)), 0.9)
        self.assertEqual(max(s_l1, key=s_l1.get), 0)
        best_short = max(s_l1[i] for i in range(1, 10))
        self.assertGreater(s_l1[0], best_short)
        # 默认口径不变（会话内回环路径依赖）
        self.assertEqual(idx.query(q_des, 10), idx.query_words(words, top_n=10, norm="min"))


class TestTracker(XSessionTestBase):
    def test_confirm_reconfirm_yawgate_writeback(self) -> None:
        tr = self.tr = XSessionTracker(self.cfg, self.wdir, "C")
        self.assertTrue(tr.wait_ready(30.0) and tr.ready)
        # kf0：place1 新视角（同一批物理点，相机挪 0.15 m）→ 跨会话确认
        v0 = view_of(self.W1, self.des1, np.array([0.15, 0.0, 0.0]))
        rec = tr.on_keyframe(0, feat_from(*v0), 0.0, np.eye(3), False)
        self.assertTrue(rec)
        self.assertTrue(all(r["old_sid"] in ("A", "B") for r in rec))
        self.assertTrue(all(r["inliers"] >= 50 and r["rot_err_deg"] <= 6.0 for r in rec))
        # kf1：原地不动（路程差 < reconfirm_path_m）→ 同 doc 不再确认
        rec1 = tr.on_keyframe(1, feat_from(*v0), 0.3, np.eye(3), False)
        self.assertEqual(rec1, [])
        # kf2：yaw 门 —— R_map 偏 10° > 6° → 拒绝
        th = np.deg2rad(10.0)
        R_yaw = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
        rec2 = tr.on_keyframe(2, feat_from(*v0), 10.0, R_yaw, False)
        self.assertEqual(rec2, [])
        st = tr.status()
        self.assertGreaterEqual(st["rejects"].get("rotation_mismatch", 0), 1)
        # 约束落盘
        lines = (self.wdir / "xsession" / "constraints.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertGreaterEqual(len(lines), len(rec))
        first = json.loads(lines[0])
        for k in ("new_sid", "new_kf", "old_sid", "old_kf", "inliers", "t_ab", "R_ab"):
            self.assertIn(k, first)
        # 写回：位姿整表 + words → 索引含 C（生产环境会话目录由 SessionWriter 落盘，这里补齐）
        write_session(self.wdir, "C",
                      [(0, *view_of(self.W1, self.des1, np.array([0.15, 0.0, 0.0]))),
                       (1, *view_of(self.W1, self.des1, np.array([0.20, 0.0, 0.0]))),
                       (2, *view_of(self.W1, self.des1, np.array([0.25, 0.0, 0.0])))],
                      eye(3), [0.0, 0.3, 10.0])
        T = np.eye(4)
        table = {"ids": np.array([0, 1, 2]), "T_map": np.asarray([T, T, T]), "dist_m": np.array([0.0, 0.3, 10.0])}
        wb = tr.write_back(table)
        self.assertTrue(wb["written"], wb)
        idx, info = load_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertIn("C", idx.sessions())
        self.assertEqual(info.get("source"), "cache")
        # 追加后首查必须按新文档全集重算权重，后续查询与从磁盘重建逐项一致。
        self.assertEqual(tr._index._bow._C.shape[0], idx.n_docs)
        self.assertTrue(tr._index._bow._C.flags.f_contiguous)
        for words in tr._words.values():
            self.assertEqual(tr._index.query(words, idx.n_docs), idx.query(words, idx.n_docs))
        # 双重写回防护
        self.assertEqual(tr.write_back(table).get("reason"), "already_written")

    def test_too_few_keyframes_skips_writeback(self) -> None:
        tr = self.tr = XSessionTracker(self.cfg, self.wdir, "D")
        v0 = view_of(self.W1, self.des1, np.zeros(3))
        tr.on_keyframe(0, feat_from(*v0), 0.0, np.eye(3), False)   # 只有 1 帧 < min_session_kf=2
        wb = tr.write_back({"ids": np.array([0]), "T_map": np.asarray([np.eye(4)]), "dist_m": np.array([0.0])})
        self.assertFalse(wb["written"])
        self.assertEqual(wb["reason"], "too_few_keyframes")

    def test_missing_vocab_inert(self) -> None:
        cfg = XSessionConfig(vocab=str(self.root / "nope.npz"), enabled=True)
        tr = XSessionTracker(cfg, self.wdir, "E")
        self.assertFalse(tr.status()["active"])
        self.assertEqual(tr.status()["reason"], "vocab_missing")
        self.assertEqual(tr.on_keyframe(0, None, 0.0, np.eye(3), False), [])


def _rand_rot(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    """绕 z 轴（+微倾）的随机旋转——贴合实况（map 系 z 向上，倾斜极小）。"""
    a = np.radians(rng.uniform(-max_deg, max_deg))
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    tilt = rng.uniform(-0.01, 0.01, 2)
    Rx = np.array([[1, 0, 0], [0, np.cos(tilt[0]), -np.sin(tilt[0])], [0, np.sin(tilt[0]), np.cos(tilt[0])]])
    Ry = np.array([[np.cos(tilt[1]), 0, np.sin(tilt[1])], [0, 1, 0], [-np.sin(tilt[1]), 0, np.cos(tilt[1])]])
    return Rx @ Ry @ R


class TestEstimateGauge(unittest.TestCase):
    @staticmethod
    def _synth(n: int, seed: int, noise_pos: float = 0.0, noise_rot_deg: float = 0.0):
        rng = np.random.default_rng(seed)
        # 真 gauge：小 yaw + 米级平移（两会话 yaw 基准同源的实况）
        R_G = _rand_rot(rng, 2.0)
        t_G = rng.uniform(-3.0, 3.0, 3)
        R_old = np.array([_rand_rot(rng, 170.0) for _ in range(n)])
        p_old = rng.uniform(-15.0, 15.0, (n, 3))
        p_old[:, 2] = 1.5
        R_new = np.array([_rand_rot(rng, 170.0) for _ in range(n)])
        p_new = rng.uniform(-15.0, 15.0, (n, 3))
        p_new[:, 2] = 1.5
        # 约束观测：p_pred = R_old t_ab + p_old = R_G p_new + t_G（+噪声）
        p_pred = p_new @ R_G.T + t_G
        R_pred = np.einsum("ij,njk->nik", R_G, R_new)
        if noise_pos:
            p_pred = p_pred + rng.normal(0, noise_pos, (n, 3))
        if noise_rot_deg:
            for i in range(n):
                dR = _rand_rot(rng, noise_rot_deg)
                R_pred[i] = dR @ R_pred[i]
        R_ab = np.einsum("nji,njk->nik", R_old, R_pred)   # R_ab = R_old^T @ R_pred
        t_ab = np.einsum("nji,nj->ni", R_old, p_pred - p_old)
        return R_old, p_old, R_ab, t_ab, R_new, p_new, R_G, t_G

    def test_exact_recovery(self) -> None:
        R_old, p_old, R_ab, t_ab, R_new, p_new, R_G_true, t_G_true = self._synth(30, seed=1)
        out = estimate_gauge(R_old, p_old, R_ab, t_ab, R_new, p_new)
        self.assertIsNotNone(out)
        self.assertEqual(out["n_inlier"], 30)
        self.assertLess(np.abs(out["R_G"] - R_G_true).max(), 1e-9)
        self.assertLess(np.abs(out["t_G"] - t_G_true).max(), 1e-8)
        self.assertLess(out["pos_max"], 1e-6)
        self.assertLess(out["R_dev_deg"], 2.5)

    def test_noise_and_outliers(self) -> None:
        args = list(self._synth(60, seed=2, noise_pos=0.03, noise_rot_deg=0.5))
        rng = np.random.default_rng(9)
        n_out, n = 8, 60
        for i in rng.choice(n, n_out, replace=False):     # 伪造外点：平移错 ~3 m
            args[3][i] += rng.normal(0, 1.7, 3)
        out = estimate_gauge(*args[:6])
        self.assertIsNotNone(out)
        self.assertGreaterEqual(out["n_inlier"], n - n_out - 2)
        self.assertLess(out["pos_med"], 0.10)
        self.assertLess(out["rot_med"], 1.0)
        # 最大残差的 n_out 条应被踢出内点集
        order = np.argsort(out["e_pos"])[::-1]
        self.assertTrue(np.all(~out["inlier"][order[:n_out]]))

    def test_too_few_returns_none(self) -> None:
        args = list(self._synth(2, seed=3))
        self.assertIsNone(estimate_gauge(*args[:6]))
        out = estimate_gauge(*list(self._synth(10, seed=3))[:6])
        self.assertIsNotNone(out)

    def test_all_outliers_and_rot_outliers_return_none(self) -> None:
        # 全离群点（位置）→ 严禁返回初始全 True 的脏解
        args = list(self._synth(20, seed=10, noise_pos=15.0))
        self.assertIsNone(estimate_gauge(*args[:6]))
        # 仅 2 条真内点 + 14 条大外点（<3 有效内点）→ None
        args2 = list(self._synth(16, seed=11, noise_pos=0.01))
        rng = np.random.default_rng(12)
        for i in range(2, 16):
            args2[3][i] += rng.uniform(5.0, 20.0, 3) * rng.choice([-1.0, 1.0], 3)
        self.assertIsNone(estimate_gauge(*args2[:6]))
        # 旋转全部错 25°（>5° 阈值）：首轮全拒 → 必须返回 None，而非初始全 True
        args3 = list(self._synth(12, seed=13, noise_pos=0.0))
        dR = _rz(25.0)
        args3[4] = np.einsum("ij,njk->nik", dR, args3[4])  # 全体给同样 25° 会被 R_G 吸收，改半数 +25° 半数 -25°
        args3[4][6:] = np.einsum("ij,njk->nik", _rz(-50.0), args3[4][6:])
        self.assertIsNone(estimate_gauge(*args3[:6]))

    def test_tol_tightens_and_rejects_moderate_outliers(self) -> None:
        # 10 条干净内点 + 4 条中度外点（+1.0 m，刚好跨过 60 分位）+ 6 条大外点（+12 m）：
        # 旧实现 max(0.5, pct60) 永远卡在 ~1.0 m 把中度外点留在内点集；收紧后必须只留干净内点。
        args = list(self._synth(20, seed=14, noise_pos=0.01))
        for i in range(10, 14):
            args[3][i] += np.array([1.0, 0.0, 0.0])
        for i in range(14, 20):
            args[3][i] += np.array([12.0, 0.0, 0.0])
        out = estimate_gauge(*args[:6], iters=4, pos_tol_m=0.5)
        self.assertIsNotNone(out)
        self.assertLessEqual(out["pos_max"], 0.5)
        self.assertEqual(out["n_inlier"], 10)
        self.assertTrue(np.all(out["inlier"][:10]))
        self.assertTrue(np.all(~out["inlier"][10:]))

    def test_non_finite_and_svd_error_return_none(self) -> None:
        base = self._synth(10, seed=15)[:6]
        for idx, val in ((0, np.nan), (3, np.nan), (5, np.inf), (1, 1e308)):
            bad = [a.copy() for a in base]
            bad[idx].ravel()[0] = val
            self.assertIsNone(estimate_gauge(*bad), f"idx={idx}, val={val}")
        bad_w = np.ones(10)
        bad_w[0] = np.nan
        self.assertIsNone(estimate_gauge(*base, weights=bad_w))
        with mock.patch("numpy.linalg.svd", side_effect=np.linalg.LinAlgError("svd failed")):
            self.assertIsNone(estimate_gauge(*base))
        # strict_tol=False：仍拦 NaN 与全拒（<3），仅保留 pct60 粗解
        bad_nan = [a.copy() for a in base]
        bad_nan[3][0, 0] = np.nan
        self.assertIsNone(estimate_gauge(*bad_nan, strict_tol=False))
        bad_rot = list(self._synth(12, seed=16, noise_pos=0.0))
        bad_rot[4][:6] = np.einsum("ij,njk->nik", _rz(25.0), bad_rot[4][:6])
        bad_rot[4][6:] = np.einsum("ij,njk->nik", _rz(-25.0), bad_rot[4][6:])
        self.assertIsNone(estimate_gauge(*bad_rot[:6], strict_tol=False))


def _rz(deg: float) -> np.ndarray:
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])


def _t4(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def build_align_fixture(wdir: Path):
    """合成"旧会话 + 带渐进尾漂的新会话 + 25 条跨会话约束"（视觉=真值 ⇒ R_ab=I/t_ab=0）。

    返回 (p_old, p_new_true, cons_n)。供 TestAlignInto 与 test_nav_online 的接线测试复用。
    """
    rng = np.random.default_rng(0)
    R_G, t_G = _rz(4.0), np.array([0.5, 0.3, 0.01])
    n = 30
    p_old = np.column_stack([0.5 * np.arange(n), np.zeros(n), np.zeros(n)])
    R_old = np.stack([np.eye(3)] * n)
    drift = np.zeros(n)                                # 尾半段渐进漂到 5 m（存档系 x 方向）
    drift[n // 2:] = np.linspace(0.0, 5.0, n - n // 2)
    R_new = np.stack([R_G.T @ np.eye(3)] * n)          # 新帧旋转（存档系）
    p_new_true = (p_old - t_G) @ R_G                   # 无漂移真值（重合旧轨迹）
    p_new_arc = p_new_true.copy()
    p_new_arc[:, 0] += drift                           # 存档位姿带漂移
    d_des = rng.integers(1, 255, (n, 4, 32), dtype=np.uint8)
    kfs = [(r, np.zeros((1, 3), np.float32), np.zeros((1, 2), np.float32), d_des[r])
           for r in range(n)]
    write_session(wdir, "OLD", kfs, [_t4(R_old[r], p_old[r]) for r in range(n)],
                  [0.5 * r for r in range(n)])
    write_session(wdir, "NEW", kfs, [_t4(R_new[r], p_new_arc[r]) for r in range(n)],
                  [0.5 * r for r in range(n)])
    # 约束 25 条（头 10 无漂移 + 尾 15 带漂移锚，密度贴近真实渐进漂移）
    cons = []
    for r in list(range(10)) + list(range(n - 15, n)):
        cons.append({"new_sid": "NEW", "new_kf": r, "old_sid": "OLD", "old_kf": r,
                     "inliers": 100, "rot_err_deg": 0.5, "offset_m": 0.1,
                     "t_ab": [0.0, 0.0, 0.0], "R_ab": np.eye(3).tolist()})
    (wdir / "xsession").mkdir(parents=True, exist_ok=True)
    with open(wdir / "xsession" / "constraints.jsonl", "w", encoding="utf-8") as f:
        for c in cons:
            f.write(json.dumps(c) + "\n")
    return p_old, p_new_true, len(cons)


class TestAlignInto(unittest.TestCase):
    """P0.3b：align_into / align_into_auto（合成 G + 尾部漂移恢复）。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wdir = Path(self._tmp.name) / "wrld_x-abc"
        self.p_old, self.p_new_true, self.cons_n = build_align_fixture(self.wdir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_align_recovers_gauge_and_pulls_tail_back(self) -> None:
        out = align_into(self.wdir, "NEW", "OLD", tail_m=8.0)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["n_anchors"], self.cons_n)
        # gauge 恢复：R_G 偏离 ≈ 4°，t_G ≈ (0.5, 0.3)（漂移帧被 IRLS 剔除后）
        self.assertAlmostEqual(out["gauge"]["R_dev_deg"], 4.0, delta=1.0)
        self.assertLess(out["gauge"]["pos_med_m"], 0.3)
        # 优化后：尾段被拉回（留出锚 med <1 m），merged 表尾帧接近真值。
        # 已知局限：最尾帧只有单侧链（无后继锚），插值修正约一半（真实 044153 留出 p90 4.95 m 同源）。
        self.assertLess(out["holdout"]["med_m"], 1.0)
        with np.load(Path(out["merged"])) as z:
            T = np.asarray(z["T_map"], np.float64)
            self.assertEqual(z["base_sid"], "OLD")
        self.assertLess(float(np.linalg.norm(T[-1][:2, 3] - self.p_new_true[-1][:2])), 3.0)
        # align json 落盘 + inlier 掩码（掩码只对训练锚，留出锚无残差不参与）
        rec = json.loads(Path(out["align"]).read_text(encoding="utf-8"))
        self.assertEqual(len(rec["inlier"]), out["train"]["n"])
        self.assertTrue(any(rec["inlier"]))

    def test_align_into_auto_picks_best_and_gates(self) -> None:
        cfg = XSessionConfig(align_min_constraints=8)
        # 只有 3 条 → 门槛拒绝并报 best_old_sid
        (self.wdir / "xsession" / "constraints.jsonl").write_text(
            "\n".join(json.dumps({"new_sid": "NEW", "old_sid": "OLD", "new_kf": r, "old_kf": r,
                                  "inliers": 100, "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]})
                      for r in range(3)) + "\n", encoding="utf-8")
        out = align_into_auto(self.wdir, "NEW", cfg)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "too_few_constraints")
        self.assertEqual(out["best_old_sid"], "OLD")
        # 两组候选（5 vs 12 条）→ 选多的那组（OLD），并走到真对齐
        # 12 条约束最大 dist=5.5 m，调低 align_tail_m=2.0 让尾段有 ≥2 留出锚以通过 LX-2 质量闸
        cons = ([{"new_sid": "NEW", "old_sid": "OTHER", "new_kf": r, "old_kf": r, "inliers": 100,
                  "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]} for r in range(5)]
                + [{"new_sid": "NEW", "old_sid": "OLD", "new_kf": r, "old_kf": r, "inliers": 100,
                    "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]} for r in range(12)])
        (self.wdir / "xsession" / "constraints.jsonl").write_text(
            "\n".join(json.dumps(c) for c in cons) + "\n", encoding="utf-8")
        cfg_ok = XSessionConfig(align_min_constraints=8, align_tail_m=2.0)
        out = align_into_auto(self.wdir, "NEW", cfg_ok)
        self.assertTrue(out["ok"], out)
        self.assertTrue(out["written"], out)
        self.assertEqual(out["old_sid"], "OLD")

    def test_align_preserves_pitch_roll_and_so3(self) -> None:
        def rx(deg: float) -> np.ndarray:
            t = np.radians(deg)
            return np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]])

        def ry(deg: float) -> np.ndarray:
            t = np.radians(deg)
            return np.array([[np.cos(t), 0.0, np.sin(t)], [0.0, 1.0, 0.0], [-np.sin(t), 0.0, np.cos(t)]])

        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wrld_tilt"
            n = 24
            R_G = _rz(12.0)
            t_G = np.array([0.8, -0.5, 0.0])
            tilt = ry(20.0) @ rx(15.0)
            yaws = np.linspace(-40.0, 110.0, n)
            R_old = np.stack([_rz(float(a)) @ tilt for a in yaws])
            p_old = np.column_stack([0.6 * np.arange(n), 0.1 * np.sin(np.arange(n)), np.full(n, 1.5)])
            R_new = np.einsum("ij,njk->nik", R_G.T, R_old)
            p_new = (p_old - t_G) @ R_G
            rng = np.random.default_rng(77)
            des = rng.integers(1, 255, (n, 4, 32), dtype=np.uint8)
            kfs = [(r, np.zeros((1, 3), np.float32), np.zeros((1, 2), np.float32), des[r]) for r in range(n)]
            dists = [0.6 * r for r in range(n)]
            write_session(wdir, "OLD", kfs, [_t4(R_old[r], p_old[r]) for r in range(n)], dists)
            write_session(wdir, "NEW", kfs, [_t4(R_new[r], p_new[r]) for r in range(n)], dists)
            (wdir / "xsession").mkdir(parents=True, exist_ok=True)
            cons = [{"new_sid": "NEW", "new_kf": r, "old_sid": "OLD", "old_kf": r,
                     "inliers": 120, "R_ab": np.eye(3).tolist(), "t_ab": [0.0, 0.0, 0.0]}
                    for r in range(n)]
            (wdir / "xsession" / "constraints.jsonl").write_text(
                "\n".join(json.dumps(c) for c in cons) + "\n", encoding="utf-8")
            out = align_into(wdir, "NEW", "OLD", tail_m=6.0, write=True)
            self.assertTrue(out["ok"] and out["written"] and out["sol_success"] and out["finite"], out)
            with np.load(wdir / "sessions" / "NEW" / "poses.npz") as z:
                T_orig = np.asarray(z["T_map"], np.float64)
            with np.load(Path(out["merged"])) as z:
                T_out = np.asarray(z["T_map"], np.float64)
            for r in range(n):
                R_o = T_out[r, :3, :3]
                R_in = T_orig[r, :3, :3]
                self.assertTrue(np.allclose(R_o.T @ R_o, np.eye(3), atol=1e-5))
                self.assertAlmostEqual(float(np.linalg.det(R_o)), 1.0, places=5)
                yaw_new = math.atan2(R_o[1, 0], R_o[0, 0])
                yaw_in = math.atan2(R_in[1, 0], R_in[0, 0])
                yaw_tgt = math.atan2(R_old[r, 1, 0], R_old[r, 0, 0])
                # 局部 pitch/roll 与原始 T 保持一致
                tilt_out = _rz(-math.degrees(yaw_new)) @ R_o
                tilt_in = _rz(-math.degrees(yaw_in)) @ R_in
                self.assertTrue(np.allclose(tilt_out, tilt_in, atol=1e-5))
                # yaw 对齐目标（wrap 到 [-pi, pi]）
                dy = (yaw_new - yaw_tgt + math.pi) % (2 * math.pi) - math.pi
                self.assertLess(abs(dy), 1e-4)
                # 完整 3D 姿态未丢失俯仰/滚转
                self.assertTrue(np.allclose(R_o, R_old[r], atol=1e-4))

    def test_elastic_merge_no_cos_shrink_under_pitch_30deg(self) -> None:
        n = 15
        p_rad = math.radians(30.0)
        Ry = np.array([[math.cos(p_rad), 0.0, math.sin(p_rad)],
                       [0.0, 1.0, 0.0],
                       [-math.sin(p_rad), 0.0, math.cos(p_rad)]])
        yaw_deg = 25.0
        R_frame = _rz(yaw_deg) @ Ry
        step_vec = R_frame[:2, 0] / np.linalg.norm(R_frame[:2, 0])  # 单位水平步长 1.0 m
        T = np.stack([np.eye(4) for _ in range(n)])
        for r in range(n):
            T[r, :3, :3] = R_frame
            T[r, :2, 3] = r * step_vec
        dist = np.arange(n, dtype=np.float64)
        # 带 30° 俯仰的 R_G，同时校验 R_G[:2,:2] 正交化为 SO(2)
        R_G = _rz(10.0) @ Ry
        t_G = np.array([1.2, -0.7, 0.0])
        anchors = [{"row": 0, "ax": 1.2, "ay": -0.7,
                    "ayaw": math.radians(yaw_deg + 10.0), "w": 100.0, "dist": 0.0}]
        m = XS._elastic_merge(T, dist, anchors, R_G, t_G, elastic=0.15, tail_m=100.0,
                              holdout_frac=0.0, seed=7, irls_rounds=2)
        self.assertTrue(m["sol_success"] and m["x_finite"])
        steps0 = np.linalg.norm(np.diff(m["xy0"], axis=0), axis=1)
        steps = np.linalg.norm(np.diff(m["xy"], axis=0), axis=1)
        self.assertLess(float(np.max(np.abs(steps0 - 1.0))), 1e-3)
        self.assertLess(float(np.max(np.abs(steps - 1.0))), 1e-3)

    def test_align_into_auto_quality_gate_and_non_finite(self) -> None:
        xdir = self.wdir / "xsession"
        merged = xdir / "merged_NEW_into_OLD.npz"
        aj = xdir / "align_NEW_into_OLD.json"
        # 1) holdout.n == 0（默认 align_tail_m=100 > 14.5）→ 拒绝且不写盘
        out0 = align_into_auto(self.wdir, "NEW", XSessionConfig(align_min_constraints=8))
        self.assertFalse(out0["ok"])
        self.assertFalse(out0["written"])
        self.assertTrue(out0.get("skipped"))
        self.assertIn("holdout_too_few", out0.get("gate_reason", ""))
        self.assertFalse(merged.exists())
        self.assertFalse(aj.exists())
        # 2) sol.success == False → 拒绝且不写盘
        cfg_ok = XSessionConfig(align_min_constraints=8, align_tail_m=8.0)
        with mock.patch("scipy.optimize.least_squares",
                        side_effect=lambda fn, x0, **kw: SimpleNamespace(success=False, x=x0.copy())):
            out_s = align_into_auto(self.wdir, "NEW", cfg_ok)
        self.assertFalse(out_s["ok"])
        self.assertFalse(out_s["written"])
        self.assertEqual(out_s.get("gate_reason"), "solver_failed")
        self.assertFalse(merged.exists())
        # 3) align_into 直接遇到非有限解 → 绝不写盘
        with mock.patch("scipy.optimize.least_squares",
                        side_effect=lambda fn, x0, **kw: SimpleNamespace(
                            success=True, x=np.full_like(x0, np.nan))):
            out_nan = align_into(self.wdir, "NEW", "OLD", tail_m=8.0, write=True)
        self.assertFalse(out_nan["ok"])
        self.assertFalse(out_nan["written"])
        self.assertEqual(out_nan["reason"], "non_finite_solution")
        self.assertFalse(merged.exists())
        self.assertFalse(aj.exists())
        # 4) 高留出误差（保留足够干净头部使 gauge 通过，仅污染尾段锚）→ 拒绝且不写盘
        with tempfile.TemporaryDirectory() as td:
            wb = Path(td) / "wrld_bad_ho"
            _chain_fixture(wb)
            cons = [json.loads(l) for l in (wb / "xsession" / "constraints.jsonl").read_text(
                encoding="utf-8").splitlines() if l.strip()]
            for k, c in enumerate(cons):
                if c["new_sid"] == "B" and c["new_kf"] >= 22:
                    c["t_ab"] = [0.0, 5.0 if k % 2 else -5.0, 0.0]
            (wb / "xsession" / "constraints.jsonl").write_text(
                "\n".join(json.dumps(c) for c in cons) + "\n", encoding="utf-8")
            out_b = align_into_auto(wb, "B", XSessionConfig(align_min_constraints=8, align_tail_m=10.5))
            self.assertFalse(out_b["ok"])
            self.assertFalse(out_b["written"])
            self.assertTrue(out_b.get("gate_reason", "").startswith("holdout_med:"), out_b)
            self.assertFalse((wb / "xsession" / "merged_B_into_A.npz").exists())
            self.assertFalse((wb / "xsession" / "align_B_into_A.json").exists())
        # 5) 合格数据 → 正常写入，并包含 sol_success / finite / rot_med_deg
        out_ok = align_into_auto(self.wdir, "NEW", cfg_ok)
        self.assertTrue(out_ok["ok"] and out_ok["written"], out_ok)
        self.assertTrue(out_ok["sol_success"] and out_ok["finite"])
        self.assertIn("rot_med_deg", out_ok["gauge"])
        self.assertTrue(merged.is_file() and aj.is_file())
        rec = json.loads(aj.read_text(encoding="utf-8"))
        self.assertTrue(rec["sol_success"] and rec["finite"])
        self.assertIn("rot_med_deg", rec["gauge"])
        # 6) 最优候选失败时回退次优合格候选
        with tempfile.TemporaryDirectory() as td:
            wf = Path(td) / "wrld_fb"
            build_align_fixture(wf)
            good = [json.loads(l) for l in (wf / "xsession" / "constraints.jsonl").read_text(
                encoding="utf-8").splitlines() if l.strip()]
            # 缺席会话 GHOST 约束更多（30 > 25），应跳过并采纳 OLD
            ghost = [{**good[0], "old_sid": "GHOST"} for _ in range(30)]
            (wf / "xsession" / "constraints.jsonl").write_text(
                "\n".join(json.dumps(c) for c in (ghost + good)) + "\n", encoding="utf-8")
            out_fb = align_into_auto(wf, "NEW", cfg_ok)
            self.assertTrue(out_fb["ok"] and out_fb["written"], out_fb)
            self.assertEqual(out_fb["old_sid"], "OLD")

    def test_align_missing_constraints(self) -> None:
        (self.wdir / "xsession" / "constraints.jsonl").unlink()
        out = align_into(self.wdir, "NEW", "OLD")
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "no_constraints")


class TestMergedConsumption(XSessionTestBase):
    """P0 收尾：已采纳的 merged 表被**下游消费**（索引读它；换表让缓存失效）。"""

    def _write_merged(self, sid: str, base: str, dx: float, ids_override=None) -> Path:
        xdir = self.wdir / "xsession"
        xdir.mkdir(parents=True, exist_ok=True)
        with np.load(self.wdir / "sessions" / sid / "poses.npz") as z:
            ids = np.asarray(z["ids"], np.int64)
            T = np.asarray(z["T_map"], np.float64)
            dist = np.asarray(z["dist_m"], np.float64)
        T = T.copy()
        T[:, 0, 3] += dx
        p = xdir / f"merged_{sid}_into_{base}.npz"
        np.savez_compressed(p, ids=np.asarray(ids if ids_override is None else ids_override),
                            T_map=T, dist_m=np.asarray(dist, np.float64), base_sid=base)
        return p

    @staticmethod
    def _xy_of(idx, sid: str) -> np.ndarray:
        rows = [i for i, s in enumerate(idx.sids) if s == sid]
        return np.asarray([idx.xy[i] for i in rows], np.float64)

    def test_index_prefers_merged_and_invalidates_cache(self) -> None:
        idx0, _ = build_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertTrue(np.allclose(self._xy_of(idx0, "B"), 0.0, atol=1e-6))
        self._write_merged("B", "A", dx=0.3)
        idx1, info = load_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertEqual(info.get("source"), "rebuild", "换了表必须让索引缓存失效")
        self.assertTrue(np.allclose(self._xy_of(idx1, "B")[:, 0], 0.3, atol=1e-6))
        self.assertEqual(info["tables"]["B"], "merged", "info 要如实报实际用到的表")

    def test_bad_merged_falls_back_to_raw(self) -> None:
        self._write_merged("B", "A", dx=0.3, ids_override=[98, 99])
        idx, info = build_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertTrue(np.allclose(self._xy_of(idx, "B"), 0.0, atol=1e-6),
                        "ids 对不上必须退回原表（宁可旧坐标，不要错误坐标）")
        self.assertEqual(info["tables"]["B"], "raw")


class TestTrackerPosesForPrior(XSessionTestBase):
    """P0.3b：在线 gauge 估计的两把勺子 —— 旧帧位姿（索引快照系）与表坐标系根。

    ``old_pose`` 必须与索引**实际用的表**同源（重读盘可能已是另一张表 ⇒ 混 gauge）；
    ``table_base`` 是"先验坐标系根必须与约束同根"那道闸的判据。
    """

    def _tracker(self) -> XSessionTracker:
        tr = XSessionTracker(self.cfg, self.wdir, "NEW")
        self.assertTrue(tr.wait_ready(30.0), "索引装载超时")
        self.tr = tr
        return tr

    def _write_merged(self, sid: str, base: str) -> Path:
        xdir = self.wdir / "xsession"
        xdir.mkdir(parents=True, exist_ok=True)
        with np.load(self.wdir / "sessions" / sid / "poses.npz") as z:
            ids = np.asarray(z["ids"], np.int64)
            T = np.asarray(z["T_map"], np.float64)
            dist = np.asarray(z["dist_m"], np.float64)
        p = xdir / f"merged_{sid}_into_{base}.npz"
        np.savez_compressed(p, ids=ids, T_map=T, dist_m=dist, base_sid=base)
        return p

    def test_old_pose_reads_index_snapshot(self) -> None:
        tr = self._tracker()
        got = tr.old_pose("A", 0)
        self.assertIsNotNone(got)
        R, xy = got
        self.assertTrue(np.allclose(R, np.eye(3)))
        self.assertTrue(np.allclose(xy, 0.0))
        self.assertIsNone(tr.old_pose("A", 77), "快照里没有的帧 = None（不猜）")
        self.assertIsNone(tr.old_pose("ghost", 0))

    def test_table_base_raw_then_merged(self) -> None:
        tr = self._tracker()
        self.assertEqual(tr.table_base("A"), "A", "原表：坐标系根是会话自己")
        self._write_merged("A", "B")
        self.assertEqual(self._tracker().table_base("A"), "B", "已采纳：根 = merged 的 base_sid")
        self.assertIsNone(self.tr.table_base("ghost"))


class TestAlignBaseComposition(unittest.TestCase):
    """旧会话自己已被采纳时：再对齐按 ``base_sid`` **链式往上传**（C→B、B→A ⇒ C 落 A 系）。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wdir = Path(self._tmp.name) / "wrld_x-abc"
        self.p_old, self.p_new_true, _ = build_align_fixture(self.wdir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_align_reads_merged_old_and_propagates_base(self) -> None:
        delta = 1.0                                   # OLD 早已被采纳进 BASE：整体平移 1 m
        with np.load(self.wdir / "sessions" / "OLD" / "poses.npz") as z:
            ids = np.asarray(z["ids"], np.int64)
            T = np.asarray(z["T_map"], np.float64)
            dist = np.asarray(z["dist_m"], np.float64)
        T = T.copy()
        T[:, 0, 3] += delta
        np.savez_compressed(self.wdir / "xsession" / "merged_OLD_into_BASE.npz",
                            ids=ids, T_map=T, dist_m=dist, base_sid="BASE")
        out = align_into(self.wdir, "NEW", "OLD", tail_m=8.0)
        self.assertTrue(out["ok"], out)
        with np.load(Path(out["merged"])) as z:
            self.assertEqual(str(z["base_sid"]), "BASE", "最终基准要往上传，而不是停在中间会话")
            T_out = np.asarray(z["T_map"], np.float64)
        # NEW 对齐到「OLD 被平移后的系」⇒ 尾帧应接近 真值 + δ
        err = np.linalg.norm(T_out[-1][:2, 3] - (self.p_new_true[-1][:2] + delta))
        self.assertLess(float(err), 3.0, "merged 基准没被消费：尾帧没跟着平移")


class TestIndexGainAfterAdoption(unittest.TestCase):
    """端到端收益（合成夹具带真值）：采纳后**索引里** NEW 的坐标被拉回真值。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wdir = Path(self._tmp.name) / "wrld_x-abc"
        self.p_old, self.p_new_true, _ = build_align_fixture(self.wdir)
        self.vpath = Path(self._tmp.name) / "vocab.npz"
        make_vocab(self.vpath)
        self.cfg = XSessionConfig(vocab=str(self.vpath), min_session_kf=2)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _new_xy(idx) -> np.ndarray:
        rows = [i for i, s in enumerate(idx.sids) if s == "NEW"]
        order = np.argsort([idx.kfs[i] for i in rows])
        return np.asarray([idx.xy[rows[j]] for j in order], np.float64)

    def test_tail_error_drops_after_adoption(self) -> None:
        idx0, _ = build_index(self.cfg, self.wdir, exclude_sid=None)
        err0 = np.linalg.norm(self._new_xy(idx0)[20:] - self.p_new_true[20:, :2], axis=1).mean()
        out = align_into(self.wdir, "NEW", "OLD", tail_m=8.0)
        self.assertTrue(out["ok"], out)
        idx1, info = build_index(self.cfg, self.wdir, exclude_sid=None)
        err1 = np.linalg.norm(self._new_xy(idx1)[20:] - self.p_new_true[20:, :2], axis=1).mean()
        self.assertLess(err1, 0.6 * err0, f"索引尾部误差 {err0:.2f} → {err1:.2f}")
        self.assertEqual(info["tables"]["NEW"], "merged")


def _chain_fixture(wdir: Path, *, rows_b: list[int] | None = None,
                   rows_c: list[int] | None = None) -> dict[str, Any]:
    """三段同一条走廊的会话链 A ← B ← C（视觉=真值 ⇒ t_ab=0/R_ab=I）。

    B 的存档系比 A 差一个 gauge（R_ba/t_ba）、C 又比 B 差一个：align_into(B,A) 与
    align_into(C,B) 应把它俩**先后**收回 A 系（链式）。真值轨迹 p_a 供几何断言。
    """
    n = 30
    R_ba, t_ba = _rz(3.0), np.array([0.4, 0.2, 0.01])
    R_cb, t_cb = _rz(-2.5), np.array([-0.3, 0.1, 0.02])
    p_a = np.column_stack([0.5 * np.arange(n), np.zeros(n), np.zeros(n)])
    p_b = (p_a - t_ba) @ R_ba
    p_c = (p_b - t_cb) @ R_cb
    R_a = np.stack([np.eye(3)] * n)
    R_b = np.stack([R_ba.T] * n)
    R_c = np.stack([R_cb.T @ R_ba.T] * n)
    rng = np.random.default_rng(11)
    des = {k: rng.integers(1, 255, (n, 4, 32), dtype=np.uint8) for k in "abc"}
    for sid, (p, R, dk) in {"A": (p_a, R_a, "a"), "B": (p_b, R_b, "b"),
                            "C": (p_c, R_c, "c")}.items():
        kfs = [(r, np.zeros((1, 3), np.float32), np.zeros((1, 2), np.float32), des[dk][r])
               for r in range(n)]
        write_session(wdir, sid, kfs, [_t4(R[r], p[r]) for r in range(n)],
                      [0.5 * r for r in range(n)])
    cons = ([{"new_sid": "B", "new_kf": r, "old_sid": "A", "old_kf": r, "inliers": 100,
              "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]}
             for r in (rows_b if rows_b is not None else range(n))]
            + [{"new_sid": "C", "new_kf": r, "old_sid": "B", "old_kf": r, "inliers": 100,
                "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]}
               for r in (rows_c if rows_c is not None else range(n))])
    (wdir / "xsession").mkdir(parents=True, exist_ok=True)
    (wdir / "xsession" / "constraints.jsonl").write_text(
        "\n".join(json.dumps(c) for c in cons) + "\n", encoding="utf-8")
    return {"p_a": p_a}


class TestWorldTree(unittest.TestCase):
    """P0 §洞4：世界树 pass —— 合成链 A←B←C：链式采纳进 A 系、幂等、门槛与干跑。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.wdir = Path(self._tmp.name) / "wrld_x-abc"
        # tail-m=8 让 30 帧 ×0.5 m 的会话有尾段可留出（质量闸要留出锚 ≥2）
        self.cfg = XSessionConfig(min_session_kf=2, align_tail_m=8.0, align_holdout_frac=0.5)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_chain_aligns_into_one_gauge_and_is_idempotent(self) -> None:
        fx = _chain_fixture(self.wdir)
        out = align_world_tree(self.wdir, self.cfg, write=True)
        self.assertTrue(out["ok"], out)
        self.assertEqual(len(out["components"]), 1, "三个会话一条链 ⇒ 一个分量")
        comp = out["components"][0]
        self.assertEqual(comp["root"], "A")
        self.assertEqual(comp["coverage"], "3/3")
        self.assertEqual([o["status"] for o in comp["ops"]], ["aligned", "aligned"])
        self.assertEqual([(o["sid"], o["parent"]) for o in comp["ops"]],
                         [("B", "A"), ("C", "B")])
        # 链式上传：C 的基准应是 A（中间会话 B 只当跳板）而不是 B
        tab = session_pose_table(self.wdir, "C")
        self.assertEqual(tab["source"], "merged")
        self.assertEqual(tab["base_sid"], "A")
        with np.load(self.wdir / "xsession" / "merged_C_into_B.npz") as z:
            T_c = np.asarray(z["T_map"], np.float64)
        err = np.linalg.norm(T_c[-1][:2, 3] - fx["p_a"][-1][:2])
        self.assertLess(float(err), 0.5, "C 必须被收回 A 系的走廊上")
        self.assertTrue((self.wdir / "xsession" / "world_tree.json").is_file())
        # 幂等：第二遍全走 already，不重算不重写
        out2 = align_world_tree(self.wdir, self.cfg, write=True)
        st2 = [o["status"] for c in out2["components"] for o in c["ops"]]
        self.assertTrue(st2 and all(s == "already" for s in st2), st2)

    def test_below_threshold_stays_apart_until_bridge_min(self) -> None:
        # C→B 只 7 条 < 8：默认门槛下 C 自成分量；门槛降到 5 才被桥进来
        _chain_fixture(self.wdir, rows_c=[4, 8, 12, 18, 22, 26, 28])
        out = align_world_tree(self.wdir, self.cfg, write=True)
        self.assertEqual(sorted(c["root"] for c in out["components"]), ["A", "C"])
        comp_c = next(c for c in out["components"] if c["root"] == "C")
        self.assertFalse(comp_c["bridge"]["meets_min"])
        self.assertEqual(comp_c["bridge"]["count"], 7)
        self.assertFalse((self.wdir / "xsession" / "merged_C_into_B.npz").exists())
        out2 = align_world_tree(self.wdir, self.cfg, bridge_min=5, write=True)
        comp = out2["components"][0]
        self.assertEqual((comp["root"], comp["coverage"]), ("A", "3/3"))
        # 第一遍已把 B 采纳进 A ⇒ 这里 B 是 already，只有 C 是新桥
        self.assertEqual({o["sid"]: o["status"] for o in comp["ops"]},
                         {"B": "already", "C": "aligned"})
        self.assertTrue((self.wdir / "xsession" / "merged_C_into_B.npz").exists())

    def test_dry_run_writes_no_merged(self) -> None:
        _chain_fixture(self.wdir)
        out = align_world_tree(self.wdir, self.cfg, write=False)
        st = [o["status"] for c in out["components"] for o in c["ops"]]
        # B 能预演（父=A 已在系）；C 的父 B 在干跑里没真落位 ⇒ 只给计划不预演
        self.assertEqual(st, ["would_align", "planned"])
        self.assertFalse((self.wdir / "xsession" / "merged_B_into_A.npz").exists())
        self.assertFalse((self.wdir / "xsession" / "merged_C_into_B.npz").exists())

    def test_already_rechecks_align_json_gate_and_legacy_compat(self) -> None:
        _chain_fixture(self.wdir)
        out = align_world_tree(self.wdir, self.cfg, write=True)
        self.assertTrue(out["ok"], out)
        xdir = self.wdir / "xsession"
        aj_b = xdir / "align_B_into_A.json"
        aj_c = xdir / "align_C_into_B.json"
        # 1) B 的 align_*.json 留出中位超闸 → B 不得标 already，且下游 C 随 B 更新一起重对齐
        rec_b = json.loads(aj_b.read_text(encoding="utf-8"))
        rec_b["holdout"]["med_m"] = 5.0
        aj_b.write_text(json.dumps(rec_b), encoding="utf-8")
        out2 = align_world_tree(self.wdir, self.cfg, write=True)
        ops2 = {o["sid"]: o for o in out2["components"][0]["ops"]}
        self.assertEqual(ops2["B"]["status"], "aligned")
        self.assertIn("holdout_med", ops2["B"].get("prev_invalid", ""))
        self.assertNotEqual(ops2["C"]["status"], "already")
        # 2) C 的 align_*.json 缺失 → 干跑不标 already（would_align），B 仍 already
        aj_c.unlink()
        out3 = align_world_tree(self.wdir, self.cfg, write=False)
        ops3 = {o["sid"]: o for o in out3["components"][0]["ops"]}
        self.assertEqual(ops3["B"]["status"], "already")
        self.assertEqual(ops3["C"]["status"], "would_align")
        self.assertEqual(ops3["C"].get("prev_invalid"), "align_json_missing")
        # 3) 补齐 C 后，把 B 改写为旧版 JSON（不含 sol_success/finite/rot_med_deg）→ 兼容仍标 already
        align_world_tree(self.wdir, self.cfg, write=True)
        leg_b = json.loads(aj_b.read_text(encoding="utf-8"))
        for k in ("sol_success", "finite", "x_finite", "T_out_finite"):
            leg_b.pop(k, None)
        leg_b["gauge"].pop("rot_med_deg", None)
        aj_b.write_text(json.dumps(leg_b), encoding="utf-8")
        out4 = align_world_tree(self.wdir, self.cfg, write=False)
        ops4 = {o["sid"]: o for o in out4["components"][0]["ops"]}
        self.assertEqual(ops4["B"]["status"], "already")
        self.assertEqual(ops4["C"]["status"], "already")
        # 4) sol_success 显式为 False → 不得标 already
        leg_b["sol_success"] = False
        aj_b.write_text(json.dumps(leg_b), encoding="utf-8")
        out5 = align_world_tree(self.wdir, self.cfg, write=False)
        ops5 = {o["sid"]: o for o in out5["components"][0]["ops"]}
        self.assertEqual(ops5["B"]["status"], "would_align")
        self.assertIn("solver_failed", ops5["B"].get("prev_invalid", ""))
        # 5) 若重对齐仍不通过质量闸，记录 refused_gate 且下游 C 不得标 already
        with mock.patch("scipy.optimize.least_squares",
                        side_effect=lambda fn, x0, **kw: SimpleNamespace(success=False, x=x0.copy())):
            out6 = align_world_tree(self.wdir, self.cfg, write=True)
        ops6 = {o["sid"]: o for o in out6["components"][0]["ops"]}
        self.assertEqual(ops6["B"]["status"], "refused_gate")
        self.assertEqual(ops6["B"].get("gate"), "solver_failed")
        self.assertEqual(ops6["C"]["status"], "blocked_parent")


class TestYawConsensusGate(XSessionTestBase):
    """2026-10-06：绝对 6° yaw 门实测吞真重合（wrld_home，见 nav_xsession docstring）⇒
    ``yaw_consensus`` 改用"相对该会话对带符号 yaw 残差中位数"的窗；硬顶仍拦大偏置。"""

    @staticmethod
    def _cfg(vpath: Path, **kw: Any) -> XSessionConfig:
        return XSessionConfig(vocab=str(vpath), query_top=4, verify_max=2, min_session_kf=2,
                              loop=LoopConfig(min_inliers=50, max_offset_m=6.0,
                                              yaw_tol_deg=6.0, min_coverage=0.12), **kw)

    def _feed(self, tr: XSessionTracker, rot_deg: float, n: int = 12) -> None:
        v = view_of(self.W1, self.des1, np.array([0.15, 0.0, 0.0]))
        feat = feat_from(*v)
        R = _rz(rot_deg)
        for k in range(n):
            tr.on_keyframe(k, feat, 10.0 + 2.0 * k, R, False)   # 路程 2 m/帧：绕开 reconfirm 门

    def test_offset_9deg_absolute_rejects_consensus_admits(self) -> None:
        tr = self.tr = XSessionTracker(self._cfg(self.vpath, yaw_consensus=False), self.wdir, "C")
        self.assertTrue(tr.wait_ready(30.0) and tr.ready)
        self._feed(tr, 9.0)
        st = tr.status()
        self.assertEqual(st["confirmed"], 0, "9° > 绝对门 6°：旧判据全拒")
        self.assertGreaterEqual(st["rejects"].get("rotation_mismatch", 0), 4)
        tr.join(30.0)
        tr2 = self.tr = XSessionTracker(self._cfg(self.vpath, yaw_consensus=True,
                                                  yaw_consensus_min=4), self.wdir, "C2")
        self.assertTrue(tr2.wait_ready(30.0) and tr2.ready)
        self._feed(tr2, 9.0)
        self.assertGreaterEqual(tr2.status()["confirmed"], 1, "池稳到 +9° 后应放行")
        tr2.join(30.0)
        recs = [json.loads(l) for l in
                (self.wdir / "xsession" / "constraints.jsonl").read_text(encoding="utf-8")
                .strip().splitlines() if l.strip()]
        self.assertEqual([r["new_sid"] for r in recs], ["C2"] * len(recs))
        self.assertTrue(any(r["rot_err_deg"] > 6.0 for r in recs),
                        "共识门要能放行 >6° 的真匹配（rot_err 留痕应超过绝对门）")

    def test_hard_cap_still_blocks_large_offset(self) -> None:
        cfg = self._cfg(self.vpath, yaw_consensus=True, yaw_consensus_min=4, yaw_cap_deg=20.0)
        tr = self.tr = XSessionTracker(cfg, self.wdir, "C3")
        self.assertTrue(tr.wait_ready(30.0) and tr.ready)
        self._feed(tr, 40.0)
        st = tr.status()
        self.assertEqual(st["confirmed"], 0, "40° 超硬顶：共识窗再宽也不放")
        self.assertGreaterEqual(st["rejects"].get("rotation_mismatch", 0), 4)


class SameScaleTests(unittest.TestCase):
    """``_same_scale``：尺度一致性判据。

    2026-10-16 修的真 bug：原先 ``1e-6`` **绝对**阈值把 0.0009% 的浮点尾巴当成"换 avatar"。
    10-14 起 world_scale 按 ScaleFactor **逐会话**换算，新会话带上尾巴
    （043041 = 0.7550069214836606，旧会话常量 0.755，绝对差 6.9e-6 > 1e-6）⇒
    建索引时 19 场旧会话被全部排除，**索引塌成只剩自己 1 场**，跨会话检索（P0）静默失效。
    改判据为 **1% 相对容差**：浮点噪声 0.0009% 放行，真换 avatar 11.3% 仍拒。
    """

    FLOAT_TAIL = 0.7550069214836606      # 043041 的真实值

    def tearDown(self) -> None:
        XS.SCALE_REL_TOL = 0.01          # 任何单测改过都还原，避免污染其它用例

    def test_float_tail_passes(self) -> None:
        """核心回归：0.0009% 的浮点尾巴必须放行，否则索引会被清空。"""
        self.assertTrue(_same_scale({"world_scale": 0.755}, self.FLOAT_TAIL))
        self.assertTrue(_same_scale({"world_scale": self.FLOAT_TAIL}, 0.755))

    def test_identical_passes(self) -> None:
        self.assertTrue(_same_scale({"world_scale": 0.755}, 0.755))

    def test_real_avatar_change_refused(self) -> None:
        """真换 avatar（0.755 → 0.840，11.3%）必须拒：那才是"差一个倍数"的情况。"""
        self.assertFalse(_same_scale({"world_scale": 0.755}, 0.840))
        self.assertFalse(_same_scale({"world_scale": 0.840}, 0.755))

    def test_scale_anchor_tolerance_passes(self) -> None:
        """外部锚 0.762（相对 0.93%，在 ±2.3% 内）应放行 —— 别把标定误差当换 avatar。"""
        self.assertTrue(_same_scale({"world_scale": 0.755}, 0.762))

    def test_missing_or_bad_refused_or_defaulted(self) -> None:
        self.assertTrue(_same_scale({}, 0.755), "旧会话没记 ⇒ 当作一致")
        self.assertTrue(_same_scale({"world_scale": 0.755}, None), "不给基准 ⇒ 不过滤")
        self.assertFalse(_same_scale({"world_scale": 0.0}, 0.755), "非正尺度 ⇒ 拒")
        self.assertFalse(_same_scale({"world_scale": float("nan")}, 0.755))
        self.assertFalse(_same_scale({"world_scale": "x"}, 0.755))

    def test_tolerance_has_discriminating_power(self) -> None:
        """反向验证：把容差收到 1e-9 ⇒ 浮点尾巴必须被拒。

        ⇒ 证明上面的放行真的来自容差，而不是"这函数现在恒真"。
        """
        XS.SCALE_REL_TOL = 1e-9
        self.assertFalse(_same_scale({"world_scale": 0.755}, self.FLOAT_TAIL),
                         "容差收到 1e-9 仍放行 ⇒ 这条判据没有分辨力")
        self.assertTrue(_same_scale({"world_scale": 0.755}, 0.755), "完全相同仍该放行")


class TestVerifyOneNanGuard(unittest.TestCase):
    """LX-3：``_verify_one`` 必须拦截 NaN/Inf 角度与距离，不得静默穿透。"""

    def _tracker(self, tmp: str, **kw: Any) -> XSessionTracker:
        cfg = XSessionConfig(enabled=False, loop=LoopConfig(min_inliers=4), **kw)
        tr = XSessionTracker(cfg, Path(tmp), "NEW")
        tr._index = SimpleNamespace(
            doc=lambda _i: ("OLD", 0, np.zeros(2), np.eye(3)),
            load_kf=lambda _i: (np.zeros((10, 3), np.float32), np.zeros((10, 32), np.uint8)),
        )
        return tr

    def test_verify_one_rejects_nonfinite_angle_and_distance(self) -> None:
        feat = feat_from(np.zeros((10, 3), np.float32), np.zeros((10, 2), np.float32),
                         np.zeros((10, 32), np.uint8))
        base = {"inliers": 10, "coverage": 0.5, "reproj_px": 0.5}
        r_offdiag_nan = np.eye(3)
        r_offdiag_nan[0, 1] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            tr = self._tracker(tmp, yaw_consensus=False)
            rot_cases = [np.full((3, 3), np.nan), r_offdiag_nan]
            for i, R_bad in enumerate(rot_cases, 1):
                with mock.patch.object(XS, "relative_pose",
                                       return_value=({**base, "R_ab": R_bad, "t_ab": np.zeros(3)}, "ok")):
                    self.assertIsNone(tr._verify_one(0, 0.9, feat, np.eye(3), 1.0, i))
                self.assertEqual(tr.status()["rejects"].get("rotation_mismatch"), i)
            dist_cases = [
                np.array([np.nan, 0.0, 0.0]),
                np.array([0.0, 0.0, np.nan]),
                np.array([np.inf, 0.0, 0.0]),
            ]
            for i, t_bad in enumerate(dist_cases, 1):
                with mock.patch.object(XS, "relative_pose",
                                       return_value=({**base, "R_ab": np.eye(3), "t_ab": t_bad}, "ok")):
                    self.assertIsNone(tr._verify_one(0, 0.9, feat, np.eye(3), 1.0, 10 + i))
                self.assertEqual(tr.status()["rejects"].get("too_far"), i)
            self.assertEqual(tr.status()["confirmed"], 0)
            self.assertFalse((Path(tmp) / "xsession" / "constraints.jsonl").exists())

            # 共识池中位数为 NaN 时，abs(signed - theta) 为 NaN，也必须拒绝而非穿透（Batch 2 守卫）。
            tr_c = self._tracker(tmp, yaw_consensus=True, yaw_consensus_min=2)
            tr_c._yaw_pool[("NEW", "OLD")] = XS.deque([0.0, 0.0], maxlen=256)
            with mock.patch.object(XS, "_circular_median_deg", return_value=float("nan")), \
                    mock.patch.object(XS, "relative_pose",
                                      return_value=({**base, "R_ab": np.eye(3), "t_ab": np.zeros(3)}, "ok")):
                self.assertIsNone(tr_c._verify_one(0, 0.9, feat, np.eye(3), 1.0, 20))
            self.assertEqual(tr_c.status()["rejects"].get("rotation_mismatch"), 1)

            # LX-6：通过 _verify_one 喂入 NaN 不得进入池；池中已有 NaN 也不得毒化后续中位数。
            tr_np = self._tracker(tmp, yaw_consensus=True, yaw_consensus_min=2)
            with mock.patch.object(XS, "relative_pose",
                                   return_value=({**base, "R_ab": np.full((3, 3), np.nan),
                                                 "t_ab": np.zeros(3)}, "ok")):
                self.assertIsNone(tr_np._verify_one(0, 0.9, feat, np.eye(3), 1.0, 21))
            self.assertEqual(len(tr_np._yaw_pool.get(("NEW", "OLD"), ())), 0)
            tr_np._yaw_pool[("NEW", "OLD")] = XS.deque([0.0, float("nan")], maxlen=256)
            with mock.patch.object(XS, "relative_pose",
                                   return_value=({**base, "R_ab": np.eye(3), "t_ab": np.zeros(3)}, "ok")):
                # 仅 1 条有限样本 < min=2：退回绝对门，9° 仍拒、0° 放行
                self.assertIsNone(tr_np._verify_one(0, 0.9, feat, _rz(9.0), 1.0, 22))
            tr_np._yaw_pool[("NEW", "OLD")] = XS.deque([9.0, 9.0, float("nan"), 9.0], maxlen=256)
            with mock.patch.object(XS, "relative_pose",
                                   return_value=({**base, "R_ab": np.eye(3), "t_ab": np.zeros(3)}, "ok")):
                self.assertIsNotNone(tr_np._verify_one(0, 0.9, feat, _rz(9.0), 1.0, 23))


def _rx(deg: float) -> np.ndarray:
    t = math.radians(deg)
    return np.array([[1.0, 0.0, 0.0], [0.0, math.cos(t), -math.sin(t)], [0.0, math.sin(t), math.cos(t)]])


def _ry(deg: float) -> np.ndarray:
    t = math.radians(deg)
    return np.array([[math.cos(t), 0.0, math.sin(t)], [0.0, 1.0, 0.0], [-math.sin(t), 0.0, math.cos(t)]])


class TestLX6YawConsensusPool(unittest.TestCase):
    """LX-6：入池顺序（过硬顶/倾角/距离后、过 yaw_tol 前）、±180° 回绕与俯仰/滚转门。"""

    def _tracker(self, tmp: str, *, R_old: np.ndarray | None = None, **kw: Any) -> XSessionTracker:
        loop = kw.pop("loop", LoopConfig(min_inliers=4, yaw_tol_deg=6.0, max_offset_m=6.0))
        cfg = XSessionConfig(enabled=False, yaw_consensus=True, loop=loop, **kw)
        tr = XSessionTracker(cfg, Path(tmp), "NEW")
        ro = np.eye(3) if R_old is None else R_old
        tr._index = SimpleNamespace(
            doc=lambda _i: ("OLD", 0, np.zeros(2), ro),
            load_kf=lambda _i: (np.zeros((10, 3), np.float32), np.zeros((10, 32), np.uint8)),
        )
        return tr

    def _feat(self) -> KeyframeFeatures:
        return feat_from(np.zeros((10, 3), np.float32), np.zeros((10, 2), np.float32),
                         np.zeros((10, 32), np.uint8))

    def test_bad_candidates_do_not_enter_pool_and_cold_start_converges(self) -> None:
        feat = self._feat()
        base = {"inliers": 20, "coverage": 0.5, "reproj_px": 0.5}
        with tempfile.TemporaryDirectory() as tmp:
            tr = self._tracker(tmp, yaw_consensus_min=3, yaw_cap_deg=20.0)
            bad = [
                (_rz(40.0), np.zeros(3)),                 # 超 yaw_cap_deg
                (_rz(10.0), np.array([10.0, 0.0, 0.0])),  # too_far
                (_rz(10.0) @ _ry(8.0), np.zeros(3)),      # pitch 8° > 6°（总角 12.8° ≤ 20°）
                (_rz(10.0) @ _rx(8.0), np.zeros(3)),      # roll 8° > 6°
            ]
            for i, (R_m, t_ab) in enumerate(bad):
                with mock.patch.object(XS, "relative_pose",
                                       return_value=({**base, "R_ab": np.eye(3), "t_ab": t_ab}, "ok")):
                    self.assertIsNone(tr._verify_one(0, 0.9, feat, R_m, 1.0, i))
            self.assertEqual(len(tr._yaw_pool.get(("NEW", "OLD"), ())), 0)

            # 冷启动：9° > yaw_tol_deg(6°) 仍必须先入池再拒，满 3 条后第 4 条放行（C18 §洞 4）
            with mock.patch.object(XS, "relative_pose",
                                   return_value=({**base, "R_ab": np.eye(3), "t_ab": np.zeros(3)}, "ok")):
                for k in range(3):
                    self.assertIsNone(tr._verify_one(0, 0.9, feat, _rz(9.0), 2.0 + k, 10 + k))
                self.assertEqual(len(tr._yaw_pool[("NEW", "OLD")]), 3)
                self.assertIsNotNone(tr._verify_one(0, 0.9, feat, _rz(9.0), 6.0, 13))
                # θ 已建立后，yaw 吻合但 pitch/roll 超 6° 仍必须拒且不入池
                n_before = len(tr._yaw_pool[("NEW", "OLD")])
                self.assertIsNone(tr._verify_one(0, 0.9, feat, _rz(9.0) @ _ry(8.0), 8.0, 14))
                self.assertIsNone(tr._verify_one(0, 0.9, feat, _rz(9.0) @ _rx(8.0), 9.0, 15))
                self.assertEqual(len(tr._yaw_pool[("NEW", "OLD")]), n_before)
                # 小倾角 2° 仍放行
                self.assertIsNotNone(tr._verify_one(0, 0.9, feat, _rz(9.0) @ _ry(2.0), 10.0, 16))

    def test_tilted_hmd_pure_world_yaw_offset_has_no_spurious_tilt(self) -> None:
        feat = self._feat()
        base = {"inliers": 20, "coverage": 0.5, "reproj_px": 0.5}
        R_old = _ry(30.0)
        R_map = _rz(15.0) @ _ry(30.0)
        with tempfile.TemporaryDirectory() as tmp:
            tr = self._tracker(tmp, R_old=R_old, yaw_consensus_min=2, yaw_cap_deg=20.0)
            with mock.patch.object(XS, "relative_pose",
                                   return_value=({**base, "R_ab": np.eye(3), "t_ab": np.zeros(3)}, "ok")):
                for k in range(2):
                    tr._verify_one(0, 0.9, feat, R_map, float(k), k)
                self.assertEqual(len(tr._yaw_pool[("NEW", "OLD")]), 2)
                self.assertIsNotNone(tr._verify_one(0, 0.9, feat, R_map, 3.0, 2))

    def test_circular_wraparound_near_180_deg(self) -> None:
        feat = self._feat()
        base = {"inliers": 20, "coverage": 0.5, "reproj_px": 0.5}
        med = XS._circular_median_deg([178.0, 179.0, -179.0, -178.0], 4)
        self.assertIsNotNone(med)
        self.assertAlmostEqual(abs(med), 180.0, places=6)
        med_bi = XS._circular_median_deg([179.0, 179.0, -179.0, -179.0, 0.0, 0.0, 0.0], 4)
        self.assertIsNotNone(med_bi)
        self.assertLess(abs(XS._wrap_deg(med_bi - 180.0)), 3.0)
        with tempfile.TemporaryDirectory() as tmp:
            tr = self._tracker(tmp, yaw_consensus_min=4, yaw_cap_deg=180.0)
            tr._yaw_pool[("NEW", "OLD")] = XS.deque([178.0, 179.0, -179.0, -178.0], maxlen=256)
            with mock.patch.object(XS, "relative_pose",
                                   return_value=({**base, "R_ab": np.eye(3), "t_ab": np.zeros(3)}, "ok")):
                self.assertIsNotNone(tr._verify_one(0, 0.9, feat, _rz(-178.0), 1.0, 1))
                self.assertIsNotNone(tr._verify_one(0, 0.9, feat, _rz(178.0), 2.0, 2))
                self.assertIsNone(tr._verify_one(0, 0.9, feat, _rz(0.0), 3.0, 3))
                self.assertIsNone(tr._verify_one(0, 0.9, feat, _rz(170.0), 4.0, 4))


class TestLX9AndLX10PersistenceAndLineage(XSessionTestBase):
    """LX-9（损坏 zip/JSON 容错、原子写、built_wall 成对校验、constraints.jsonl 跳过坏行）
    与 LX-10（parent_sid 持久化与中间父过期检测、build_index manifest 真实来源）。"""

    def test_corrupt_npz_and_non_dict_json_handled_cleanly(self) -> None:
        # 1) BadZipFile / zlib.error / EOFError in merged -> session_pose_table 回退 raw
        mp = self.wdir / "xsession" / "merged_B_into_A.npz"
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_bytes(b"PK\x03\x04truncated")
        for exc_type in (zipfile.BadZipFile, zlib.error, EOFError):
            with mock.patch.object(XS.np, "load", side_effect=[
                np.load(self.wdir / "sessions" / "B" / "poses.npz"),
                exc_type("corrupt"),
            ]):
                tab = session_pose_table(self.wdir, "B")
            self.assertIsNotNone(tab)
            self.assertEqual(tab["source"], "raw")
        # 2) BadZipFile in build_index -> 实际回退 raw，manifest 必须写 "raw"，table_base 返回 "B"
        idx, info = build_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertIsNotNone(idx)
        self.assertEqual(info["tables"]["B"], "raw")
        man_b = next(s for s in idx.manifest["sessions"] if s["sid"] == "B")
        self.assertEqual(man_b["table"], "raw")
        tr = self.tr = XSessionTracker(self.cfg, self.wdir, "NEW")
        self.assertTrue(tr.wait_ready(30.0) and tr.ready)
        self.assertEqual(tr.table_base("B"), "B")
        # 3) table_base 直接遇到损坏 merged 返回 None
        idx.manifest["sessions"] = [{"sid": "B", "features": 2, "table": f"merged:{mp.name}:1"}]
        tr._index = idx
        tr._base_cache.clear()
        self.assertIsNone(tr.table_base("B"))
        # 4) manifest 为 null / [] 或 index.npz 损坏或 built_wall 不一致 -> load_index 重建
        for bad_json in ("null", "[]", "{bad"):
            (self.wdir / "xsession" / "manifest.json").write_text(bad_json, encoding="utf-8")
            idx2, info2 = load_index(self.cfg, self.wdir, exclude_sid=None)
            self.assertIsNotNone(idx2)
            self.assertEqual(info2["source"], "rebuild")
        (self.wdir / "xsession" / "index.npz").write_bytes(b"PK\x03\x04corrupt")
        idx3, info3 = load_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertIsNotNone(idx3)
        self.assertEqual(info3["source"], "rebuild")
        # built_wall 成对校验（需先移除损坏 merged 使表标记匹配）
        mp.unlink()
        build_index(self.cfg, self.wdir, exclude_sid=None)
        m_path = self.wdir / "xsession" / "manifest.json"
        m_doc = json.loads(m_path.read_text(encoding="utf-8"))
        m_doc["built_wall"] = float(m_doc["built_wall"]) + 10.0
        m_path.write_text(json.dumps(m_doc), encoding="utf-8")
        _, info4 = load_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertEqual(info4["source"], "rebuild")
        # 5) session.json 为 null/[] 时跳过；kf/*.npz 损坏时 _verify_one 拒为 kf_unreadable
        (self.wdir / "sessions" / "BAD").mkdir(parents=True)
        (self.wdir / "sessions" / "BAD" / "session.json").write_text("null", encoding="utf-8")
        self.assertNotIn("BAD", [s["sid"] for s in XS._scan_sessions(self.wdir, 1)])
        (self.wdir / "sessions" / "A" / "kf" / "000000.npz").write_bytes(b"PK\x03\x04corrupt")
        tr_bad = XSessionTracker(XSessionConfig(enabled=False, loop=self.cfg.loop), self.wdir, "Q")
        tr_bad._index = idx3
        idx3._kf_cache.clear()
        doc_a0 = idx3.index_of("A", 0)
        assert doc_a0 is not None
        self.assertIsNone(tr_bad._verify_one(doc_a0, 0.9, feat_from(*self.a0), np.eye(3), 1.0, 0))
        self.assertEqual(tr_bad.status()["rejects"].get("kf_unreadable"), 1)
        # 6) 损坏 poses.npz -> align_into 返回 ok=False
        (self.wdir / "sessions" / "B" / "poses.npz").write_bytes(b"PK\x03\x04bad")
        self.assertIsNone(session_pose_table(self.wdir, "B"))
        ao = align_into(self.wdir, "B", "A")
        self.assertFalse(ao["ok"])
        self.assertTrue(ao["reason"].startswith("poses_unreadable:"), ao)

    def test_build_index_manifest_matches_actual_source_both_ways(self) -> None:
        # ids 不匹配回退 raw -> manifest 写 raw，且跳过无法读取的会话
        xdir = self.wdir / "xsession"
        xdir.mkdir(parents=True, exist_ok=True)
        with np.load(self.wdir / "sessions" / "B" / "poses.npz") as z:
            T = np.asarray(z["T_map"], np.float64)
            dist = np.asarray(z["dist_m"], np.float64)
        np.savez_compressed(xdir / "merged_B_into_A.npz", ids=np.array([99, 100]),
                            T_map=T, dist_m=dist, base_sid="A")
        idx, info = build_index(self.cfg, self.wdir, exclude_sid=None)
        assert idx is not None
        self.assertEqual(info["tables"]["B"], "raw")
        self.assertEqual(next(s for s in idx.manifest["sessions"] if s["sid"] == "B")["table"], "raw")

        # 反向：扫描时标 raw，但加载时 session_pose_table 返回 merged -> manifest 写 merged:...
        with np.load(self.wdir / "sessions" / "B" / "poses.npz") as z:
            ids = np.asarray(z["ids"], np.int64)
        mp = xdir / "merged_B_into_A.npz"
        np.savez_compressed(mp, ids=ids, T_map=T, dist_m=dist, base_sid="A", parent_sid="A")
        real_scan = XS._scan_sessions

        def stale_raw_scan(*a, **kw):
            rows = real_scan(*a, **kw)
            for r in rows:
                r["table"] = "raw"
            return rows

        with mock.patch.object(XS, "_scan_sessions", side_effect=stale_raw_scan):
            idx2, info2 = build_index(self.cfg, self.wdir, exclude_sid=None)
        assert idx2 is not None
        self.assertEqual(info2["tables"]["B"], "merged")
        man_b = next(s for s in idx2.manifest["sessions"] if s["sid"] == "B")["table"]
        self.assertTrue(man_b.startswith(f"merged:{mp.name}:"), man_b)

    def test_constraints_jsonl_skips_blank_and_corrupt_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wrld_c"
            build_align_fixture(wdir)
            cpath = wdir / "xsession" / "constraints.jsonl"
            valid_bytes = cpath.read_bytes()
            cpath.write_bytes(
                b"\n   \n{truncated\nnull\n[1,2,3]\n\xff\xfe\n{}\n"
                + valid_bytes
                + b"\n{\"new_sid\":\"NEW\",\"old_sid\":\"OLD\",\"new_kf\":0,\"old_kf\":0,\"R_ab\":\"bad\",\"t_ab\":[0,0,0],\"inliers\":10}\n"
            )
            edges = XS._constraint_edges(wdir)
            self.assertGreaterEqual(edges.get(("NEW", "OLD"), 0), 25)
            out = align_into_auto(wdir, "NEW", XSessionConfig(align_min_constraints=8, align_tail_m=8.0))
            self.assertTrue(out["ok"] and out["written"], out)

    def test_align_into_atomic_npz_retry_and_parent_sid_chain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wrld_p"
            _chain_fixture(wdir)
            cfg = XSessionConfig(min_session_kf=2, align_tail_m=8.0, align_holdout_frac=0.5)
            # 模拟一次瞬态 PermissionError，确认 _write_npz_atomic / _write_json 正常重试且无 .tmp 残留
            from neko_anyadance_body.backend import nav_memory
            real_replace = os.replace
            flaky_count = {"n": 0}

            def flaky_replace(src, dst):
                if str(dst).endswith("merged_B_into_A.npz") and flaky_count["n"] == 0:
                    flaky_count["n"] += 1
                    raise PermissionError(5, "busy")
                return real_replace(src, dst)

            with mock.patch.object(nav_memory.os, "replace", side_effect=flaky_replace), \
                    mock.patch.object(nav_memory.time, "sleep"):
                out = align_world_tree(wdir, cfg, write=True)
            self.assertTrue(out["ok"], out)
            self.assertEqual(flaky_count["n"], 1)
            xdir = wdir / "xsession"
            self.assertEqual(list(xdir.glob("*.tmp*")), [])

            with np.load(xdir / "merged_C_into_B.npz") as z:
                self.assertEqual(str(z["base_sid"]), "A")
                self.assertEqual(str(z["parent_sid"]), "B")
            rec_c = json.loads((xdir / "align_C_into_B.json").read_text(encoding="utf-8"))
            self.assertEqual(rec_c["parent_sid"], "B")
            self.assertEqual(rec_c["base_sid"], "A")
            self.assertEqual(XS._chain_sids(wdir, "C"), ["C", "B", "A"])

            # 1) 中间父 B 更新 mtime（A 未动）-> C 链必须失效，align_world_tree 重对齐 C
            mp_b = xdir / "merged_B_into_A.npz"
            mp_c = xdir / "merged_C_into_B.npz"
            t_c = mp_c.stat().st_mtime_ns
            os.utime(mp_b, ns=(t_c + 5_000_000_000, t_c + 5_000_000_000))
            self.assertIsNone(XS._chain_sids(wdir, "C"))
            out2 = align_world_tree(wdir, cfg, write=True)
            ops2 = {o["sid"]: o["status"] for o in out2["components"][0]["ops"]}
            self.assertEqual(ops2, {"B": "already", "C": "aligned"})
            # 2) 中间父 B 改系（先对齐 mtime 确认原本有效，同 mtime 下 base_sid 变为 OTHER -> C 链必须失效）
            with np.load(mp_b) as z:
                data_b = {k: z[k] for k in z.files}
            t_b = mp_b.stat().st_mtime_ns
            os.utime(mp_c, ns=(t_b, t_b))
            self.assertEqual(XS._chain_sids(wdir, "C"), ["C", "B", "A"])
            data_b["base_sid"] = "OTHER"
            nav_memory._write_npz_atomic(mp_b, **data_b)
            os.utime(mp_b, ns=(t_b, t_b))
            self.assertIsNone(XS._chain_sids(wdir, "C"))
            # 3) 兼容旧版 merged_*.npz（移除 parent_sid）
            data_b["base_sid"] = "A"
            data_b.pop("parent_sid", None)
            nav_memory._write_npz_atomic(mp_b, **data_b)
            with np.load(mp_c) as z:
                data_c = {k: z[k] for k in z.files if k != "parent_sid"}
            nav_memory._write_npz_atomic(mp_c, **data_c)
            t_base = max(mp_b.stat().st_mtime_ns, mp_c.stat().st_mtime_ns)
            os.utime(mp_b, ns=(t_base, t_base))
            os.utime(mp_c, ns=(t_base + 1_000_000, t_base + 1_000_000))
            tab_c = session_pose_table(wdir, "C")
            self.assertIsNotNone(tab_c)
            self.assertIsNone(tab_c["parent_sid"])
            self.assertEqual(XS._chain_sids(wdir, "C"), ["C", "B", "A"])
            out3 = align_world_tree(wdir, cfg, write=False)
            self.assertEqual({o["sid"]: o["status"] for o in out3["components"][0]["ops"]},
                             {"B": "already", "C": "already"})
            # 4) _plan_tree：C 同时有强边 C->B(99) 与弱边 C->A(8) 时，必须挂回直接父 B 而非 A
            plan = XS._plan_tree(
                "A", ["A", "B", "C"],
                {"B": [("A", 50)], "C": [("B", 99), ("A", 8)]},
                {"A": 30, "B": 30, "C": 30},
                {"A": ["A"], "B": ["B", "A"], "C": ["C", "B", "A"]},
            )
            self.assertEqual(plan["parent"]["C"], ("B", 99))


class TestLx13ShortMapKfBudget(XSessionTestBase):
    """LX-13：short_map_kf 必须在消耗 verify_max 预算之前跳过，且保留拒绝计数与有界循环。"""

    def test_short_map_kf_skipped_via_indptr_before_consuming_verify_max(self) -> None:
        # 写入一个含 2 帧短特征（des3d=20 < min_inliers=50）的会话 S
        s0 = view_of(self.W1[:20], self.des1[:20], np.zeros(3))
        s1 = view_of(self.W1[:20], self.des1[:20], np.array([0.05, 0.0, 0.0]))
        write_session(self.wdir, "S", [(0, *s0), (1, *s1)], eye(2), [0.0, 1.0])
        cfg = XSessionConfig(
            vocab=str(self.vpath), query_top=6, verify_max=2, min_session_kf=2,
            reconfirm_path_m=1.5,
            loop=LoopConfig(min_inliers=50, max_offset_m=6.0, yaw_tol_deg=6.0, min_coverage=0.12),
        )
        tr = self.tr = XSessionTracker(cfg, self.wdir, "Q")
        self.assertTrue(tr.wait_ready(30.0) and tr.ready)
        assert tr._index is not None
        idx = tr._index
        doc_s0 = idx.index_of("S", 0)
        doc_s1 = idx.index_of("S", 1)
        doc_a0 = idx.index_of("A", 0)
        doc_b0 = idx.index_of("B", 0)
        assert None not in (doc_s0, doc_s1, doc_a0, doc_b0)
        loaded: list[int] = []
        orig_load = idx.load_kf

        def spy_load(i: int):
            loaded.append(int(i))
            return orig_load(i)

        ranked = [(doc_s0, 0.99), (doc_s1, 0.98), (doc_a0, 0.90), (doc_b0, 0.85)]
        q_feat = feat_from(*view_of(self.W1, self.des1, np.array([0.1, 0.0, 0.0])))
        with mock.patch.object(idx, "query", return_value=ranked), \
                mock.patch.object(idx, "load_kf", side_effect=spy_load):
            confirmed = tr.on_keyframe(0, q_feat, 0.0, np.eye(3), False)
        st = tr.status()
        # 两个短帧经 indptr 直接跳过（未读盘），不消耗 verify_max=2；A/0 与 B/0 均被验证并确认
        self.assertEqual(loaded, [doc_a0, doc_b0])
        self.assertEqual(st["rejects"].get("short_map_kf"), 2)
        self.assertEqual(st["verified"], 2)
        self.assertEqual({(r["old_sid"], r["old_kf"]) for r in confirmed}, {("A", 0), ("B", 0)})

    def test_short_map_kf_skipped_via_load_kf_and_bounded_when_all_short(self) -> None:
        cfg = XSessionConfig(
            enabled=False, query_top=6, verify_max=2, min_session_kf=2,
            loop=LoopConfig(min_inliers=50, max_offset_m=6.0, yaw_tol_deg=6.0, min_coverage=0.12),
        )
        tr = XSessionTracker(cfg, self.wdir, "Q")
        tr._vocab = SimpleNamespace(transform=lambda des: np.zeros(len(des), dtype=np.int16))
        tr._ready.set()

        short_kf = (np.zeros((10, 3), np.float32), np.zeros((10, 32), np.uint8))
        valid_kf = (self.a0[0].copy(), self.a0[2].copy())
        loaded: list[int] = []
        rel_calls: list[int] = []

        def fake_load(i: int):
            loaded.append(int(i))
            return short_kf if i in (0, 1, 2) else valid_kf

        def fake_rel(_mkf, _q, _c):
            rel_calls.append(len(rel_calls))
            return {"R_ab": np.eye(3), "t_ab": np.zeros(3),
                    "inliers": 80, "coverage": 0.4, "reproj_px": 0.5}, "ok"

        # 无 indptr 的 stub：前 3 个短帧经 load_kf 跳过，随后仅验证 3/4，5 因 verify_max=2 截断
        tr._index = SimpleNamespace(
            query=lambda _w, top_n: [(0, 0.99), (1, 0.98), (2, 0.97), (3, 0.95), (4, 0.94), (5, 0.93)],
            doc=lambda i: ("A", int(i), np.zeros(2, np.float32), np.eye(3, dtype=np.float32)),
            load_kf=fake_load,
        )
        q_feat = feat_from(*self.a0)
        with mock.patch.object(XS, "relative_pose", side_effect=fake_rel):
            rec = tr.on_keyframe(0, q_feat, 0.0, np.eye(3), False)
        self.assertEqual(loaded, [0, 1, 2, 3, 4])          # 有效帧不重复读盘，5 未触发
        self.assertEqual(len(rel_calls), 2)
        self.assertEqual(len(rec), 2)
        self.assertEqual([r["old_kf"] for r in rec], [3, 4])
        st = tr.status()
        self.assertEqual(st["rejects"].get("short_map_kf"), 3)
        self.assertEqual(st["verified"], 2)

        # 全部候选皆为短帧：扫描完有限 ranked 即退出，不死循环、verified 不增
        loaded.clear()
        tr._index.query = lambda _w, top_n: [(0, 0.9), (1, 0.8), (2, 0.7)]
        with mock.patch.object(XS, "relative_pose", side_effect=fake_rel):
            rec_empty = tr.on_keyframe(1, q_feat, 5.0, np.eye(3), False)
        self.assertEqual(rec_empty, [])
        self.assertEqual(loaded, [0, 1, 2])
        self.assertEqual(len(rel_calls), 2)
        self.assertEqual(tr.status()["verified"], 2)
        self.assertEqual(tr.status()["rejects"].get("short_map_kf"), 6)

        # 直接调用 _verify_one 对短帧仍返回 None 并计 short_map_kf
        self.assertIsNone(tr._verify_one(0, 0.9, q_feat, np.eye(3), 5.0, 2))
        self.assertEqual(tr.status()["rejects"].get("short_map_kf"), 7)

        # verify_max=0：不验证、不跳过任何候选
        loaded.clear()
        tr.cfg.verify_max = 0
        self.assertEqual(tr.on_keyframe(3, q_feat, 10.0, np.eye(3), False), [])
        self.assertEqual(loaded, [])
        self.assertEqual(tr.status()["verified"], 2)


class TestLx15CacheWriteBackAndElastic(XSessionTestBase):
    """LX-15：max_docs 缓存一致与失效、首次重建 write_back、_elastic_merge 权重/边界、
    align_world_tree world_scale 透传、write_back max_docs/_bow._cap 截断。"""

    def _add_session(self, wdir: Path, sid: str, seed: int, n_kf: int = 2) -> list[tuple]:
        rng = np.random.default_rng(seed)
        W, des = make_place(rng, np.array([20.0 + seed, 0.0, 0.5]), 1.2, 90)
        views = [view_of(W, des, np.array([18.0 + seed - 0.1 * i, 0.0, 0.0])) for i in range(n_kf)]
        write_session(wdir, sid, [(i, *views[i]) for i in range(n_kf)],
                      eye(n_kf), [2.0 * i for i in range(n_kf)])
        return views

    def _write_merged(self, wdir: Path, sid: str, base: str, dx: float = 0.2) -> Path:
        xdir = wdir / "xsession"
        xdir.mkdir(parents=True, exist_ok=True)
        with np.load(wdir / "sessions" / sid / "poses.npz") as z:
            ids = np.asarray(z["ids"], np.int64)
            T = np.asarray(z["T_map"], np.float64).copy()
            dist = np.asarray(z["dist_m"], np.float64)
        T[:, 0, 3] += dx
        mp = xdir / f"merged_{sid}_into_{base}.npz"
        np.savez_compressed(mp, ids=ids, T_map=T, dist_m=dist, base_sid=base, parent_sid=base)
        return mp

    def test_load_index_hits_cache_when_exceeding_max_docs_and_invalidates_on_changes(self) -> None:
        self._add_session(self.wdir, "C", seed=31, n_kf=2)
        cfg4 = XSessionConfig(vocab=str(self.vpath), min_session_kf=2, max_docs=4, loop=self.cfg.loop)
        idx0, _ = build_index(cfg4, self.wdir, exclude_sid=None)
        assert idx0 is not None
        self.assertEqual(idx0.sessions(), ["B", "C"])
        self.assertEqual(idx0.n_docs, 4)
        self.assertEqual(idx0.manifest.get("max_docs"), 4)

        # 总文档 6 > max_docs=4：仍应命中缓存，不得触发 build_index
        with mock.patch.object(XS, "build_index", side_effect=AssertionError("unexpected rebuild")):
            idx1, info1 = load_index(cfg4, self.wdir, exclude_sid=None)
        assert idx1 is not None
        self.assertEqual(info1.get("source"), "cache")
        self.assertEqual(idx1.sessions(), ["B", "C"])

        # 被淘汰的旧会话 A 换表：不影响当前截断集 [B, C]，继续命中缓存
        self._write_merged(self.wdir, "A", "Z", dx=0.5)
        _, info_ev = load_index(cfg4, self.wdir, exclude_sid=None)
        self.assertEqual(info_ev.get("source"), "cache")

        # 兼容旧版 manifest（缺 max_docs 键）：截断集一致仍命中，扩大 max_docs 后重建
        mpath = self.wdir / "xsession" / "manifest.json"
        legacy = json.loads(mpath.read_text(encoding="utf-8"))
        legacy.pop("max_docs", None)
        mpath.write_text(json.dumps(legacy), encoding="utf-8")
        _, info_leg = load_index(cfg4, self.wdir, exclude_sid=None)
        self.assertEqual(info_leg.get("source"), "cache")
        cfg10 = XSessionConfig(vocab=str(self.vpath), min_session_kf=2, max_docs=10, loop=self.cfg.loop)
        idx_big, info_big = load_index(cfg10, self.wdir, exclude_sid=None)
        assert idx_big is not None
        self.assertEqual(info_big.get("source"), "rebuild")
        self.assertEqual(idx_big.sessions(), ["A", "B", "C"])

        # manifest 记录的 max_docs 变化（无论缩小/扩大，即使会话集未变）均重建
        cfg20 = XSessionConfig(vocab=str(self.vpath), min_session_kf=2, max_docs=20, loop=self.cfg.loop)
        idx20, info20 = load_index(cfg20, self.wdir, exclude_sid=None)
        assert idx20 is not None
        self.assertEqual(info20.get("source"), "rebuild")
        self.assertEqual(idx20.manifest.get("max_docs"), 20)
        cfg2 = XSessionConfig(vocab=str(self.vpath), min_session_kf=2, max_docs=2, loop=self.cfg.loop)
        idx2, info2 = load_index(cfg2, self.wdir, exclude_sid=None)
        assert idx2 is not None
        self.assertEqual(info2.get("source"), "rebuild")
        self.assertEqual(idx2.sessions(), ["C"])

        # 非法 max_docs 字段（bool / null）触发重建
        for bad_md in (True, None, "oops"):
            doc = json.loads(mpath.read_text(encoding="utf-8"))
            doc["max_docs"] = bad_md
            mpath.write_text(json.dumps(doc), encoding="utf-8")
            _, info_bad = load_index(cfg4, self.wdir, exclude_sid=None)
            self.assertEqual(info_bad.get("source"), "rebuild")

        # 已包含会话 B 换表 → 重建
        self._write_merged(self.wdir, "B", "A", dx=0.3)
        _, info_tbl = load_index(cfg4, self.wdir, exclude_sid=None)
        self.assertEqual(info_tbl.get("source"), "rebuild")

        # 新增更新会话 D → 重建为 [C, D]；exclude_sid="D" 仍按 [B, C] 命中缓存
        self._add_session(self.wdir, "D", seed=41, n_kf=2)
        idx_d, info_d = load_index(cfg4, self.wdir, exclude_sid=None)
        assert idx_d is not None
        self.assertEqual(info_d.get("source"), "rebuild")
        self.assertEqual(idx_d.sessions(), ["C", "D"])
        idx_ex, _ = build_index(cfg4, self.wdir, exclude_sid="D")
        assert idx_ex is not None and idx_ex.sessions() == ["B", "C"]
        _, info_ex = load_index(cfg4, self.wdir, exclude_sid="D")
        self.assertEqual(info_ex.get("source"), "cache")

    def test_write_back_first_rebuild_including_self_returns_written_true(self) -> None:
        wdir_new = self.root / "wrld_fresh"
        tr = self.tr = XSessionTracker(self.cfg, wdir_new, "S1",
                                       session_dir=wdir_new / "sessions" / "S1")
        self.assertTrue(tr.wait_ready(30.0))
        self.assertFalse(tr.ready)
        self.assertIsNone(tr._index)
        views = self._add_session(wdir_new, "S1", seed=51, n_kf=2)
        for i, v in enumerate(views):
            tr.on_keyframe(i, feat_from(*v), 2.0 * i, np.eye(3), False)
        table = {"ids": np.array([0, 1]), "T_map": np.asarray(eye(2)), "dist_m": np.array([0.0, 2.0])}

        # 写盘失败时返回 written=False 且不占位 self._index，允许后续重试
        with mock.patch.object(XS, "_save_index", side_effect=OSError("disk full")):
            wb_fail = tr.write_back(table)
        self.assertFalse(wb_fail["written"])
        self.assertTrue(wb_fail.get("rebuilt"))
        self.assertEqual(wb_fail.get("reason"), "cache_write_failed")
        self.assertIsNone(tr._index)

        # 正常首次重建含本会话：必须返回 written=True（不跳过下游 align_into_auto / align_world_tree）
        wb = tr.write_back(table)
        self.assertTrue(wb["written"], wb)
        self.assertTrue(wb.get("rebuilt"))
        self.assertEqual(wb.get("docs"), 2)
        self.assertNotIn("reason", wb)
        self.assertTrue(tr.ready)

        # 双重 stop 防护仍生效
        wb2 = tr.write_back(table)
        self.assertFalse(wb2["written"])
        self.assertEqual(wb2.get("reason"), "already_written")

        # 持久化缓存可直接命中
        idx, info = load_index(self.cfg, wdir_new, exclude_sid=None)
        assert idx is not None
        self.assertEqual(info.get("source"), "cache")
        self.assertEqual(idx.sessions(), ["S1"])

        # 重建时磁盘尚无本会话（仅有旧会话 A）：重建后回落增量追加本会话 S2
        tr2 = XSessionTracker(self.cfg, self.wdir, "S2")
        self.assertTrue(tr2.wait_ready(30.0))
        tr2._index = None
        tr2.on_keyframe(0, feat_from(*self.a0), 0.0, np.eye(3), False)
        tr2.on_keyframe(1, feat_from(*self.a0), 2.0, np.eye(3), False)
        wb_app = tr2.write_back(table)
        self.assertTrue(wb_app["written"], wb_app)
        self.assertTrue(wb_app.get("rebuilt"))
        self.assertEqual(wb_app.get("docs"), 2)
        self.assertEqual([s["sid"] for s in wb_app["sessions"]], ["A", "B", "S2"])

    def test_elastic_merge_sqrt_cauchy_single_tail_and_zero_train_med(self) -> None:
        # 1) 验证 IRLS 第 2 轮传入 least_squares 的权重为 aw * sqrt(cau)（非 aw * cau）
        from scipy.optimize import least_squares as real_lsq
        T = np.asarray([np.eye(4)], dtype=np.float64)
        dist = np.array([0.0], dtype=np.float64)
        anchors = [
            {"row": 0, "ax": 0.0, "ay": 0.0, "ayaw": 0.0, "w": 1.0, "dist": 0.0},
            {"row": 0, "ax": 1.6, "ay": 0.0, "ayaw": 0.0, "w": 1.0, "dist": 0.0},
        ]
        seen_w: list[np.ndarray] = []

        def fake_lsq(fn, x0, args=(), **kw):
            seen_w.append(np.asarray(args[1], dtype=np.float64).copy())
            # 固定返回 x=0 使残差严格为 e=[0.0, 1.6] ⇒ cau=[1.0, 1/(1+4)=0.2]
            return SimpleNamespace(success=True, x=np.zeros_like(x0))

        with mock.patch("scipy.optimize.least_squares", side_effect=fake_lsq):
            m_w = XS._elastic_merge(T, dist, anchors, np.eye(3), np.zeros(3),
                                    elastic=0.15, tail_m=100.0, holdout_frac=0.0,
                                    seed=7, irls_rounds=2)
        self.assertTrue(m_w["sol_success"])
        self.assertEqual(len(seen_w), 2)
        np.testing.assert_allclose(seen_w[0], [1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(seen_w[1], np.sqrt([1.0, 0.2]), atol=1e-12)

        # 端到端单节点解析解：第 1 轮均权得 x1=0.8 ⇒ e=[0.8, 0.8]；改不等初权 w=[4, 1] 使两锚残差分离
        anchors_asym = [
            {"row": 0, "ax": 0.0, "ay": 0.0, "ayaw": 0.0, "w": 4.0, "dist": 0.0},
            {"row": 0, "ax": 2.0, "ay": 0.0, "ayaw": 0.0, "w": 1.0, "dist": 0.0},
        ]
        with mock.patch("scipy.optimize.least_squares", side_effect=real_lsq):
            m_real = XS._elastic_merge(T, dist, anchors_asym, np.eye(3), np.zeros(3),
                                       elastic=0.15, tail_m=100.0, holdout_frac=0.0,
                                       seed=7, irls_rounds=2)
        # Round 1: x1 = 1*2 / 5 = 0.4; e1 = [0.4, 1.6]; cau = [1/1.25, 1/5] = [0.8, 0.2]
        # Round 2 (sqrt(cau) ⇒ squared weight = w * cau): x2 = (1*0.2*2) / (4*0.8 + 1*0.2) = 0.4 / 3.4
        expected_x2 = (1.0 * 0.2 * 2.0) / (4.0 * 0.8 + 1.0 * 0.2)
        self.assertAlmostEqual(float(m_real["xy"][0, 0]), expected_x2, places=6)

        # 2) 仅 1 个尾段锚行且无头段锚时不得清空 tr_an（holdout_frac > 1 也安全）
        T5 = np.asarray(eye(5), dtype=np.float64)
        d5 = np.array([6.0, 7.0, 8.0, 9.0, 10.0], dtype=np.float64)
        one_tail = [{"row": 4, "ax": 0.0, "ay": 0.0, "ayaw": 0.0, "w": 10.0, "dist": 10.0}]
        for hf in (0.3, 1.0, 2.5):
            m1 = XS._elastic_merge(T5, d5, one_tail, np.eye(3), np.zeros(3),
                                   elastic=0.15, tail_m=5.0, holdout_frac=hf, seed=7, irls_rounds=2)
            self.assertEqual(m1["n_train"], 1)
            self.assertEqual(m1["n_holdout"], 0)
            self.assertTrue(m1["sol_success"] and m1["x_finite"])
            self.assertIsNotNone(m1["train_med"])
            self.assertAlmostEqual(float(m1["train_med"]), 0.0, places=9)
        two_tail = [
            {"row": 3, "ax": 0.0, "ay": 0.0, "ayaw": 0.0, "w": 10.0, "dist": 9.0},
            {"row": 4, "ax": 0.0, "ay": 0.0, "ayaw": 0.0, "w": 10.0, "dist": 10.0},
        ]
        m2 = XS._elastic_merge(T5, d5, two_tail, np.eye(3), np.zeros(3),
                               elastic=0.15, tail_m=5.0, holdout_frac=1.0, seed=7, irls_rounds=2)
        self.assertEqual((m2["n_train"], m2["n_holdout"]), (1, 1))

        # 3) train_med == 0.0 不得被真值判断吞掉（保留 0.0 且 thr=max(2*0, 1.0)=1.0）；全尾段 head_med=None
        with tempfile.TemporaryDirectory() as td:
            wa = Path(td) / "wrld_zero"
            n = 10
            kfs = [(r, np.zeros((1, 3), np.float32), np.zeros((1, 2), np.float32),
                    np.ones((4, 32), np.uint8)) for r in range(n)]
            poses = [_t4(np.eye(3), np.array([float(r), 0.0, 0.0])) for r in range(n)]
            dists = [10.0 + float(r) for r in range(n)]
            write_session(wa, "OLD", kfs, poses, dists)
            write_session(wa, "NEW", kfs, poses, dists)
            (wa / "xsession").mkdir(parents=True, exist_ok=True)
            cons = [{"new_sid": "NEW", "new_kf": r, "old_sid": "OLD", "old_kf": r,
                     "inliers": 100, "R_ab": np.eye(3).tolist(), "t_ab": [0.0, 0.0, 0.0]}
                    for r in range(n)]
            (wa / "xsession" / "constraints.jsonl").write_text(
                "\n".join(json.dumps(c) for c in cons) + "\n", encoding="utf-8")
            out_z = align_into(wa, "NEW", "OLD", tail_m=5.0, holdout_frac=0.0, write=True)
            self.assertTrue(out_z["ok"] and out_z["written"], out_z)
            self.assertEqual(out_z["train"]["med_m"], 0.0)
            self.assertIsNotNone(out_z["train"]["med_m"])
            self.assertIsNone(out_z["moved_m"]["head_med"])

            stub_m = {
                "xy": np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n)]),
                "yaw": np.zeros(n), "xy0": np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n)]),
                "head_u": np.zeros(n), "n_train": 3, "n_holdout": 0,
                "train_med": 0.0, "train_p90": 0.0, "holdout_med": None, "holdout_p90": None,
                "e_train": np.array([0.5, 1.5, 2.5]),
                "moved": np.zeros(n), "sol_success": True, "x_finite": True,
            }
            with mock.patch.object(XS, "_elastic_merge", return_value=stub_m):
                out_s = align_into(wa, "NEW", "OLD", tail_m=5.0, write=True)
            rec = json.loads(Path(out_s["align"]).read_text(encoding="utf-8"))
            self.assertEqual(out_s["train"]["med_m"], 0.0)
            self.assertEqual(rec["train"]["med_m"], 0.0)
            # thr = max(2*0.0, 1.0) = 1.0（若 0.0 被误当假值回退 1.0 则 thr=2.0 会把 1.5 判 True）
            self.assertEqual(rec["inlier"], [True, False, False])

            stub_nan = {**stub_m, "train_med": float("nan")}
            with mock.patch.object(XS, "_elastic_merge", return_value=stub_nan):
                out_n = align_into(wa, "NEW", "OLD", tail_m=5.0, write=True)
            rec_n = json.loads(Path(out_n["align"]).read_text(encoding="utf-8"))
            self.assertIsNone(out_n["train"]["med_m"])
            self.assertEqual(rec_n["inlier"], [True, True, False])

    def test_align_world_tree_passes_world_scale_with_backward_compat_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wt = Path(td) / "wrld_scale"
            _chain_fixture(wt)
            cfg = XSessionConfig(min_session_kf=2, align_tail_m=8.0, align_holdout_frac=0.5)

            def _set_ws(sid: str, ws: float | None) -> None:
                p = wt / "sessions" / sid / "session.json"
                doc = json.loads(p.read_text(encoding="utf-8"))
                if ws is None:
                    doc.pop("world_scale", None)
                else:
                    doc["world_scale"] = ws
                p.write_text(json.dumps(doc), encoding="utf-8")

            _set_ws("A", 0.755)
            _set_ws("B", 0.7550069214836606)          # 1% 容差内浮点尾巴
            _set_ws("C", 0.840)                       # 11.3% 异缩放

            # 默认 world_scale=None 不过滤（向后兼容）
            out_all = align_world_tree(wt, cfg, write=False)
            self.assertTrue(out_all["ok"], out_all)
            self.assertEqual(sorted(out_all["sessions"]), ["A", "B", "C"])
            self.assertEqual(out_all["excluded_sessions"], [])

            # 指定 world_scale=0.755：仅保留 A/B，排除 C 且不为其生成 merged
            out_755 = align_world_tree(wt, cfg, write=True, world_scale=0.755)
            self.assertTrue(out_755["ok"], out_755)
            self.assertEqual(sorted(out_755["sessions"]), ["A", "B"])
            self.assertEqual(out_755["excluded_sessions"], ["C"])
            self.assertTrue((wt / "xsession" / "merged_B_into_A.npz").is_file())
            self.assertFalse((wt / "xsession" / "merged_C_into_B.npz").exists())

            # 旧会话缺 world_scale 仍照收
            _set_ws("A", None)
            out_leg = align_world_tree(wt, cfg, write=False, world_scale=0.755)
            self.assertEqual(sorted(out_leg["sessions"]), ["A", "B"])

            # 切到 world_scale=0.840：仅保留 C
            _set_ws("A", 0.755)
            out_840 = align_world_tree(wt, cfg, write=False, world_scale=0.840)
            self.assertEqual(sorted(out_840["sessions"]), ["C"])
            self.assertEqual(out_840["excluded_sessions"], ["A", "B"])

    def test_write_back_enforces_max_docs_bow_cap_and_invariants(self) -> None:
        # B 已有 merged 表（验证 LX-10 表标记在 write_back 淘汰后仍完整保留）
        mp_b = self._write_merged(self.wdir, "B", "A", dx=0.4)
        cfg4 = XSessionConfig(vocab=str(self.vpath), min_session_kf=2, max_docs=4, loop=self.cfg.loop)
        tr = self.tr = XSessionTracker(cfg4, self.wdir, "C", session_dir=self.wdir / "sessions" / "C")
        self.assertTrue(tr.wait_ready(30.0) and tr.ready)
        assert tr._index is not None
        self.assertEqual(tr._index.sessions(), ["A", "B"])
        self.assertEqual(tr.table_base("A"), "A")
        self.assertEqual(tr.table_base("B"), "A")
        self.assertIsNotNone(tr._index.index_of("A", 0))

        views_c = self._add_session(self.wdir, "C", seed=61, n_kf=2)
        for i, v in enumerate(views_c):
            tr.on_keyframe(i, feat_from(*v), 2.0 * i, np.eye(3), False)
        table = {"ids": np.array([0, 1]), "T_map": np.asarray(eye(2)), "dist_m": np.array([0.0, 2.0])}

        # _save_index 失败不污染内存索引
        with mock.patch.object(XS, "_save_index", side_effect=OSError("io fail")):
            wb_err = tr.write_back(table)
        self.assertFalse(wb_err["written"])
        self.assertEqual(tr._index.sessions(), ["A", "B"])

        # 写回 C(2) 触发 max_docs=4 淘汰最旧会话 A(2)，保留 [B, C]
        wb = tr.write_back(table)
        self.assertTrue(wb["written"], wb)
        self.assertEqual(wb["docs"], 2)
        self.assertEqual(wb.get("evicted"), ["A"])
        idx = tr._index
        self.assertEqual(idx.sessions(), ["B", "C"])
        self.assertEqual(idx.n_docs, 4)
        self.assertEqual(len(idx._bow), 4)
        self.assertIsNone(idx.index_of("A", 0))
        self.assertIsNotNone(idx.index_of("C", 0))
        self.assertNotIn("A", idx.dirs)
        self.assertIn("C", idx.dirs)
        self.assertNotIn("A", tr._base_cache)

        # 验证 manifest / built_wall 成对校验与 LX-10 merged 标记
        man = json.loads((self.wdir / "xsession" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(man.get("max_docs"), 4)
        self.assertEqual([s["sid"] for s in man["sessions"]], ["B", "C"])
        self.assertTrue(man["sessions"][0]["table"].startswith(f"merged:{mp_b.name}:"))
        self.assertEqual(man["sessions"][1]["table"], "raw")
        with np.load(self.wdir / "xsession" / "index.npz") as z:
            self.assertAlmostEqual(float(z["built_wall"]), float(man["built_wall"]), places=5)

        # 与 build_index 口径一致，load_index 直接命中缓存
        idx_l, info_l = load_index(cfg4, self.wdir, exclude_sid=None)
        assert idx_l is not None
        self.assertEqual(info_l.get("source"), "cache")
        self.assertEqual(idx_l.sessions(), ["B", "C"])
        self.assertEqual(idx_l.n_docs, 4)

        # 重建后的 _bow 查询仅返回合法下标且可命中 C
        q_words = idx.vocab.transform(views_c[0][2])
        hits = idx.query(q_words, top_n=4)
        self.assertEqual(hits, idx_l.query(q_words, top_n=4))
        self.assertTrue(idx._bow._C.flags.f_contiguous)
        self.assertTrue(all(0 <= di < 4 for di, _ in hits))
        self.assertEqual(idx.sids[hits[0][0]], "C")

        # max_docs=3（与 build_index 原子会话截断一致）：新增 D(2) 淘汰 B，保留 [C, D] 并命中缓存
        cfg3 = XSessionConfig(vocab=str(self.vpath), min_session_kf=2, max_docs=3, loop=self.cfg.loop)
        tr3 = XSessionTracker(cfg3, self.wdir, "D", session_dir=self.wdir / "sessions" / "D")
        self.assertTrue(tr3.wait_ready(30.0) and tr3.ready)
        views_d = self._add_session(self.wdir, "D", seed=71, n_kf=2)
        for i, v in enumerate(views_d):
            tr3.on_keyframe(i, feat_from(*v), 2.0 * i, np.eye(3), False)
        wb3 = tr3.write_back(table)
        self.assertTrue(wb3["written"], wb3)
        self.assertEqual(tr3._index.sessions(), ["C", "D"])
        _, info3 = load_index(cfg3, self.wdir, exclude_sid=None)
        self.assertEqual(info3.get("source"), "cache")

        # max_docs=2（清空全部旧会话，覆盖 keep_idx=[] 空切片）
        cfg2 = XSessionConfig(vocab=str(self.vpath), min_session_kf=2, max_docs=2, loop=self.cfg.loop)
        tr2 = XSessionTracker(cfg2, self.wdir, "E", session_dir=self.wdir / "sessions" / "E")
        self.assertTrue(tr2.wait_ready(30.0) and tr2.ready)
        views_e = self._add_session(self.wdir, "E", seed=81, n_kf=2)
        for i, v in enumerate(views_e):
            tr2.on_keyframe(i, feat_from(*v), 2.0 * i, np.eye(3), False)
        wb2 = tr2.write_back(table)
        self.assertTrue(wb2["written"], wb2)
        self.assertEqual(tr2._index.sessions(), ["E"])
        self.assertEqual(tr2._index.n_docs, 2)
        self.assertEqual(len(tr2._index._bow), 2)
        _, info2 = load_index(cfg2, self.wdir, exclude_sid=None)
        self.assertEqual(info2.get("source"), "cache")

        # 无淘汰但超过 _bow._cap：自动重建 _bow 扩容，不静默丢帧
        cfg_big = XSessionConfig(vocab=str(self.vpath), min_session_kf=2, max_docs=100, loop=self.cfg.loop)
        tr_b = XSessionTracker(cfg_big, self.wdir, "F")
        self.assertTrue(tr_b.wait_ready(30.0) and tr_b.ready)
        assert tr_b._index is not None
        n_before = tr_b._index.n_docs
        tr_b._index._bow._cap = n_before + 1
        for i, v in enumerate(views_e):
            tr_b.on_keyframe(i, feat_from(*v), 2.0 * i, np.eye(3), False)
        wb_b = tr_b.write_back(table)
        self.assertTrue(wb_b["written"], wb_b)
        self.assertEqual(len(tr_b._index._bow), n_before + 2)
        self.assertGreaterEqual(tr_b._index._bow._cap, n_before + 2)

        # 本会话比已饱和的最新会话更旧 → 拒绝写回 evicted_by_max_docs 且不改动索引
        tr_old = XSessionTracker(cfg4, self.wdir, "0_OLD")
        self.assertTrue(tr_old.wait_ready(30.0) and tr_old.ready)
        assert tr_old._index is not None
        prev_sids = list(tr_old._index.sessions())
        for i, v in enumerate(views_e):
            tr_old.on_keyframe(i, feat_from(*v), 2.0 * i, np.eye(3), False)
        wb_old = tr_old.write_back(table)
        self.assertFalse(wb_old["written"])
        self.assertEqual(wb_old.get("reason"), "evicted_by_max_docs")
        self.assertEqual(tr_old._index.sessions(), prev_sids)

    def test_load_kf_uses_true_lru_and_float16_storage(self) -> None:
        """load_kf 满容量时按 LRU 淘汰最久未用单帧而非全清，并保持 float16 紧凑存储。"""
        idx, info = load_index(self.cfg, self.wdir, exclude_sid=None)
        self.assertIsNotNone(idx, info)
        assert idx is not None
        self.assertGreaterEqual(idx.n_docs, 3)
        idx._kf_cache_max = 2
        idx._kf_cache.clear()
        reads: list[Path] = []
        real_load = np.load

        def spy_load(p, *a, **kw):
            reads.append(Path(p))
            return real_load(p, *a, **kw)

        with mock.patch("neko_anyadance_body.backend.nav_xsession.np.load", side_effect=spy_load):
            xyz0, _ = idx.load_kf(0)
            self.assertEqual(xyz0.dtype, np.float32)
            self.assertEqual(idx._kf_cache[0][0].dtype, np.float16)
            idx.load_kf(1)
            # 访问 0 使其变为最近使用，随后加载 2 应只淘汰 1 而保留 0
            idx.load_kf(0)
            self.assertEqual(len(reads), 2)
            idx.load_kf(2)
            self.assertEqual(len(reads), 3)
            self.assertEqual(list(idx._kf_cache.keys()), [0, 2])
            # 再次访问 0 与 2 均命中 LRU 缓存，不回盘读取
            idx.load_kf(0)
            idx.load_kf(2)
            self.assertEqual(len(reads), 3)


class TestBandedLmAndWorldTreeRecovery(unittest.TestCase):
    """回归：带状 Cholesky LM 精度/长会话收敛、单次约束解析+单次求解、世界树备选父回退。"""

    def test_banded_lm_matches_scipy_and_converges_on_long_chain(self) -> None:
        import time
        import scipy.optimize

        rng = np.random.default_rng(42)
        orig_lsq = scipy.optimize.least_squares
        for N in (1, 25):
            xy = np.cumsum(rng.normal(0.0, 0.5, size=(N, 2)), axis=0)
            yaw = np.cumsum(rng.normal(0.0, 0.15, size=N))
            T = np.zeros((N, 4, 4), dtype=np.float64)
            T[:, 3, 3] = 1.0
            T[:, :2, 3] = xy
            T[:, 2, 3] = 1.5
            T[:, 0, 0] = np.cos(yaw)
            T[:, 0, 1] = -np.sin(yaw)
            T[:, 1, 0] = np.sin(yaw)
            T[:, 1, 1] = np.cos(yaw)
            T[:, 2, 2] = 1.0
            dist = (np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
                    if N > 1 else np.array([0.0]))
            pick = [0] if N == 1 else [0, 5, 10, 15, 20, 24]
            anchors = [
                {"row": i, "ax": float(xy[i, 0] + 0.3 + rng.normal(0, 0.05)),
                 "ay": float(xy[i, 1] - 0.2 + rng.normal(0, 0.05)),
                 "ayaw": float(yaw[i] + 0.1 + rng.normal(0, 0.02)),
                 "w": 25.0, "dist": float(dist[i])}
                for i in pick
            ]
            m_lm = XS._elastic_merge(
                T, dist, [dict(a) for a in anchors], np.eye(3), np.zeros(3),
                elastic=0.15, tail_m=100.0, holdout_frac=0.0, seed=7, irls_rounds=4,
            )
            with mock.patch("scipy.optimize.least_squares", side_effect=lambda *a, **kw: orig_lsq(*a, **kw)):
                m_trf = XS._elastic_merge(
                    T, dist, [dict(a) for a in anchors], np.eye(3), np.zeros(3),
                    elastic=0.15, tail_m=100.0, holdout_frac=0.0, seed=7, irls_rounds=4,
                )
            self.assertTrue(m_lm["sol_success"] and m_trf["sol_success"])
            np.testing.assert_allclose(m_lm["xy"], m_trf["xy"], atol=1e-4)
            np.testing.assert_allclose(m_lm["yaw"], m_trf["yaw"], atol=1e-5)

        # 千帧级长链（旧版 jac_sparsity+lsmr 在此规模下 max_nfev=200 假失败且耗时 ~60 s）
        N_big = 1600
        step_x = 0.25
        x_true = np.arange(N_big, dtype=np.float64) * step_x
        y_true = 2.0 * np.sin(x_true / 25.0)
        yaw_true = np.arctan2(np.gradient(y_true), np.gradient(x_true))
        drift_x = np.linspace(0.0, 2.5, N_big)
        drift_y = np.linspace(0.0, -1.2, N_big)
        T_big = np.zeros((N_big, 4, 4), dtype=np.float64)
        T_big[:, 3, 3] = 1.0
        T_big[:, 0, 3] = x_true + drift_x
        T_big[:, 1, 3] = y_true + drift_y
        T_big[:, 0, 0] = np.cos(yaw_true)
        T_big[:, 0, 1] = -np.sin(yaw_true)
        T_big[:, 1, 0] = np.sin(yaw_true)
        T_big[:, 1, 1] = np.cos(yaw_true)
        T_big[:, 2, 2] = 1.0
        dist_big = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(T_big[:, :2, 3], axis=0), axis=1))])
        anchors_big = [
            {"row": i, "ax": float(x_true[i]), "ay": float(y_true[i]),
             "ayaw": float(yaw_true[i]), "w": 60.0, "dist": float(dist_big[i])}
            for i in range(0, N_big, 15)
        ]
        t0 = time.perf_counter()
        m_big = XS._elastic_merge(
            T_big, dist_big, anchors_big, np.eye(3), np.zeros(3),
            elastic=0.15, tail_m=100.0, holdout_frac=0.3, seed=7, irls_rounds=4,
        )
        dt = time.perf_counter() - t0
        self.assertTrue(m_big["sol_success"] and m_big["x_finite"])
        self.assertIsNotNone(m_big["train_med"])
        self.assertIsNotNone(m_big["holdout_med"])
        self.assertLess(float(m_big["train_med"]), 0.05)
        self.assertLess(float(m_big["holdout_med"]), 0.15)
        self.assertLess(dt, 2.0, f"N={N_big} 带状 LM 耗时异常偏慢: {dt:.2f}s")

    def test_single_pass_constraints_and_solve_in_auto_and_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wrld_single"
            _chain_fixture(wdir)
            cfg = XSessionConfig(min_session_kf=2, align_tail_m=8.0, align_holdout_frac=0.5)
            real_read = XS._read_constraints
            real_merge = XS._elastic_merge
            reads = {"n": 0}
            solves = {"n": 0}

            def spy_read(*a, **kw):
                reads["n"] += 1
                return real_read(*a, **kw)

            def spy_merge(*a, **kw):
                solves["n"] += 1
                return real_merge(*a, **kw)

            with mock.patch.object(XS, "_read_constraints", side_effect=spy_read), \
                    mock.patch.object(XS, "_elastic_merge", side_effect=spy_merge):
                out_auto = align_into_auto(wdir, "B", cfg)
            self.assertTrue(out_auto["ok"] and out_auto["written"], out_auto)
            self.assertEqual(reads["n"], 1)
            self.assertEqual(solves["n"], 1)

            # 新目录测 align_world_tree(write=True)：两条边 (B->A, C->B) 仅读盘 1 次、求解 2 次（不预览+落盘重复算）
            wdir2 = Path(td) / "wrld_tree_once"
            _chain_fixture(wdir2)
            reads["n"] = 0
            solves["n"] = 0
            with mock.patch.object(XS, "_read_constraints", side_effect=spy_read), \
                    mock.patch.object(XS, "_elastic_merge", side_effect=spy_merge):
                out_tree = align_world_tree(wdir2, cfg, write=True)
            self.assertTrue(out_tree["ok"] and out_tree["aligned"] == 2, out_tree)
            self.assertEqual(reads["n"], 1)
            self.assertEqual(solves["n"], 2)

    def test_world_tree_fallback_parent_when_planned_parent_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wrld_fb"
            n = 30
            R_ba, t_ba = _rz(3.0), np.array([0.4, 0.2, 0.01])
            R_ca, t_ca = _rz(-2.0), np.array([-0.5, 0.3, 0.02])
            R_da, t_da = _rz(1.5), np.array([0.2, -0.4, 0.01])
            p_a = np.column_stack([0.5 * np.arange(n), np.zeros(n), np.zeros(n)])
            p_b = (p_a - t_ba) @ R_ba
            p_c = (p_a - t_ca) @ R_ca
            p_d = (p_a - t_da) @ R_da
            rng = np.random.default_rng(19)
            for sid, p, R, d_scale in (
                ("A", p_a, np.eye(3), 0.5),
                ("B", p_b, R_ba.T, 0.1),   # dist_max = 2.9m < tail_m=8.0 ⇒ B->A 留出 0 必被拒
                ("C", p_c, R_ca.T, 0.5),
                ("D", p_d, R_da.T, 0.5),
            ):
                des = rng.integers(1, 255, (n, 4, 32), dtype=np.uint8)
                kfs = [(r, np.zeros((1, 3), np.float32), np.zeros((1, 2), np.float32), des[r])
                       for r in range(n)]
                write_session(wdir, sid, kfs, [_t4(R, p[r]) for r in range(n)],
                              [d_scale * r for r in range(n)])
            # 边：B->A(25)、C->B(28, 计划优先父)、C->A(16, 备选直连根)、D->B(16, 无备选)
            cons = (
                [{"new_sid": "B", "new_kf": r, "old_sid": "A", "old_kf": r, "inliers": 100,
                  "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]} for r in range(25)]
                + [{"new_sid": "C", "new_kf": r, "old_sid": "B", "old_kf": r, "inliers": 100,
                    "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]} for r in range(28)]
                + [{"new_sid": "C", "new_kf": r, "old_sid": "A", "old_kf": r, "inliers": 100,
                    "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]} for r in range(0, n, 2)]
                + [{"new_sid": "D", "new_kf": r, "old_sid": "B", "old_kf": r, "inliers": 100,
                    "R_ab": np.eye(3).tolist(), "t_ab": [0, 0, 0]} for r in range(0, n, 2)]
            )
            (wdir / "xsession").mkdir(parents=True, exist_ok=True)
            (wdir / "xsession" / "constraints.jsonl").write_text(
                "\n".join(json.dumps(c) for c in cons) + "\n", encoding="utf-8"
            )
            cfg = XSessionConfig(min_session_kf=2, align_tail_m=8.0, align_holdout_frac=0.5)
            out = align_world_tree(wdir, cfg, root="A", write=True)
            self.assertTrue(out["ok"], out)
            ops = {o["sid"]: o for o in out["components"][0]["ops"]}
            self.assertEqual(ops["B"]["status"], "refused_gate")
            self.assertEqual(ops["C"]["status"], "aligned")
            self.assertEqual(ops["C"]["parent"], "A")
            self.assertEqual(ops["C"].get("planned_parent"), "B")
            self.assertEqual(ops["D"]["status"], "blocked_parent")
            tab_c = session_pose_table(wdir, "C")
            self.assertIsNotNone(tab_c)
            assert tab_c is not None
            self.assertEqual(tab_c["base_sid"], "A")
            self.assertLess(float(np.median(np.linalg.norm(tab_c["T_map"][:, :2, 3] - p_a[:, :2], axis=1))), 0.05)
            # 二次调用幂等：C 直接 already，不重算
            out2 = align_world_tree(wdir, cfg, root="A", write=True)
            ops2 = {o["sid"]: o for o in out2["components"][0]["ops"]}
            self.assertEqual(ops2["C"]["status"], "already")

    def test_bidirectional_root_reroot_stability_and_multiparent_anchoring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wdir = Path(td) / "wrld_bi"
            # S_SMALL(20帧，老小会话) ← S_HUB(40帧，大会话) ← S_LEAF(30帧) 且 S_LEAF→S_SMALL 也有约束
            R_hs, t_hs = _rz(5.0), np.array([0.8, -0.4, 0.01])
            R_lh, t_lh = _rz(-4.0), np.array([-0.5, 0.6, 0.02])
            p_hub = np.column_stack([0.5 * np.arange(40), np.zeros(40), np.zeros(40)])
            # S_SMALL 坐标 = p_hub[:20] 变到 small 系；S_LEAF 坐标 = p_hub[:30] 变到 leaf 系
            p_small = (p_hub[:20] - t_hs) @ R_hs
            p_leaf = (p_hub[:30] - t_lh) @ R_lh
            rng = np.random.default_rng(29)
            for sid, p, R in (
                ("S_SMALL", p_small, R_hs.T),
                ("S_HUB", p_hub, np.eye(3)),
                ("S_LEAF", p_leaf, R_lh.T),
            ):
                m_n = len(p)
                des = rng.integers(1, 255, (m_n, 4, 32), dtype=np.uint8)
                kfs = [(r, np.zeros((1, 3), np.float32), np.zeros((1, 2), np.float32), des[r])
                       for r in range(m_n)]
                write_session(wdir, sid, kfs, [_t4(R, p[r]) for r in range(m_n)],
                              [0.5 * r for r in range(m_n)])
            # 全部约束按时间单向（只有 S_HUB→S_SMALL、S_LEAF→S_HUB、S_LEAF→S_SMALL，无反向边）
            cons = (
                [{"new_sid": "S_HUB", "new_kf": r, "old_sid": "S_SMALL", "old_kf": r, "inliers": 100,
                  "R_ab": np.eye(3).tolist(), "t_ab": [0.0, 0.0, 0.0]} for r in range(20)]
                + [{"new_sid": "S_LEAF", "new_kf": r, "old_sid": "S_HUB", "old_kf": r, "inliers": 100,
                    "R_ab": np.eye(3).tolist(), "t_ab": [0.0, 0.0, 0.0]} for r in range(30)]
                + [{"new_sid": "S_LEAF", "new_kf": r, "old_sid": "S_SMALL", "old_kf": r, "inliers": 100,
                    "R_ab": np.eye(3).tolist(), "t_ab": [0.0, 0.0, 0.0]} for r in range(20)]
            )
            (wdir / "xsession").mkdir(parents=True, exist_ok=True)
            (wdir / "xsession" / "constraints.jsonl").write_text(
                "\n".join(json.dumps(c) for c in cons) + "\n", encoding="utf-8",
            )
            cfg = XSessionConfig(min_session_kf=2, align_tail_m=5.0, align_holdout_frac=0.4)

            # 1) 先强制把旧小会话 S_SMALL 设为根（模拟历史遗留状态）
            old_tree = align_world_tree(wdir, cfg, root="S_SMALL", write=True)
            self.assertEqual(old_tree["components"][0]["root"], "S_SMALL")
            self.assertTrue((wdir / "xsession" / "merged_S_HUB_into_S_SMALL.npz").is_file())

            # 2) 不指定 root：S_HUB(40帧) >= 1.5*S_SMALL(20帧) ⇒ 自动双向升级选 S_HUB 为新根，
            #    清理 S_HUB 旧 merged 文件，并把 S_SMALL（反向约束求逆）与 S_LEAF（多父联合 S_HUB+S_SMALL）对齐到 S_HUB 系
            tree = align_world_tree(wdir, cfg, write=True)
            self.assertTrue(tree["ok"], tree)
            comp = tree["components"][0]
            self.assertEqual(comp["root"], "S_HUB")
            self.assertEqual(comp["coverage"], "3/3")
            self.assertFalse((wdir / "xsession" / "merged_S_HUB_into_S_SMALL.npz").exists())
            ops = {o["sid"]: o for o in comp["ops"]}
            self.assertEqual(ops["S_SMALL"]["status"], "aligned")
            self.assertEqual(ops["S_LEAF"]["status"], "aligned")
            # S_SMALL 通过反向求逆精准收回 S_HUB 系
            tab_s = session_pose_table(wdir, "S_SMALL")
            assert tab_s is not None
            self.assertEqual(tab_s["base_sid"], "S_HUB")
            self.assertLess(float(np.median(np.linalg.norm(tab_s["T_map"][:, :2, 3] - p_hub[:20, :2], axis=1))), 0.05)
            # 强子 S_LEAF 先入树，随后 S_SMALL 对齐时自动合并主父与已落位同根邻会话（多父联合锚定）
            small_parent = ops["S_SMALL"]["parent"]
            aj_s = json.loads((wdir / "xsession" / f"align_S_SMALL_into_{small_parent}.json").read_text(encoding="utf-8"))
            self.assertEqual(set(aj_s.get("ref_sids") or []), {"S_HUB", "S_LEAF"})
            self.assertEqual(aj_s["n_constraints"], 40)
            # 幂等：二次调用均 already
            tree2 = align_world_tree(wdir, cfg, write=True)
            self.assertEqual(tree2["components"][0]["root"], "S_HUB")
            self.assertEqual({o["sid"]: o["status"] for o in tree2["components"][0]["ops"]},
                             {"S_SMALL": "already", "S_LEAF": "already"})

            # 3) 稳态防抖：新加入略大一点的 S_NEW(50帧 < 1.5*40=60) 不应无谓翻根
            p_new = np.column_stack([0.5 * np.arange(50), np.zeros(50), np.zeros(50)])
            des_n = rng.integers(1, 255, (50, 4, 32), dtype=np.uint8)
            kfs_n = [(r, np.zeros((1, 3), np.float32), np.zeros((1, 2), np.float32), des_n[r]) for r in range(50)]
            write_session(wdir, "S_NEW", kfs_n, [_t4(np.eye(3), p_new[r]) for r in range(50)],
                          [0.5 * r for r in range(50)])
            cons_more = [{"new_sid": "S_NEW", "new_kf": r, "old_sid": "S_HUB", "old_kf": r, "inliers": 100,
                          "R_ab": np.eye(3).tolist(), "t_ab": [0.0, 0.0, 0.0]} for r in range(30)]
            with open(wdir / "xsession" / "constraints.jsonl", "a", encoding="utf-8") as f:
                for c in cons_more:
                    f.write(json.dumps(c) + "\n")
            tree3 = align_world_tree(wdir, cfg, write=True)
            self.assertEqual(tree3["components"][0]["root"], "S_HUB")
            ops3 = {o["sid"]: o for o in tree3["components"][0]["ops"]}
            self.assertEqual(ops3["S_SMALL"]["status"], "already")
            self.assertEqual(ops3["S_LEAF"]["status"], "already")
            self.assertEqual(ops3["S_NEW"]["status"], "aligned")


if __name__ == "__main__":
    unittest.main()
