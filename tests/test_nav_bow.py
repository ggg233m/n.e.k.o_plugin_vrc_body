from __future__ import annotations

import math
import tracemalloc
import unittest
import warnings

import numpy as np

from tests import _bootstrap  # noqa: F401
from neko_anyadance_body.backend.nav_bow import BowIndex, BowVocabulary


def _ref_query_words(idx: BowIndex, words: np.ndarray, top_n: int, min_score: float,
                     norm: str) -> list[tuple[int, float]]:
    """原稠密 D = C * idf_all 参考实现（仅用于数值等价校验，带 0 分母安全映射）。"""
    if idx._n == 0 or top_n <= 0:
        return []
    n = idx._n
    q = np.bincount(np.asarray(words, np.int64), minlength=idx.V).astype(np.float32)
    nz = np.nonzero(q)[0]
    if not len(nz):
        return []
    idf_all = np.log((n + 1.0) / (idx._df.astype(np.float32) + 1.0)) + 1.0
    D = idx._C[:n] * idf_all
    qv = (q * idf_all)[nz]
    qs = float(qv.sum())
    if not (math.isfinite(qs) and qs > 0.0):
        return []
    num = np.minimum(D[:, nz], qv[None, :]).sum(1)
    dn = D.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        if norm == "l1":
            s = 0.5 + num / np.maximum(dn + qs, 1e-9)
        else:
            s = num / np.minimum(dn, qs)
    s = np.where(np.isfinite(s), s, 0.0)
    order = np.argsort(-s)
    return [(idx._ids[int(j)], float(s[j])) for j in order[:top_n] if s[j] >= min_score]


def _make_populated_index(n: int, V: int, seed: int, words_per_doc: int = 120) -> BowIndex:
    branching = 16
    depth = 1
    while branching ** depth < V:
        depth += 1
    vocab = BowVocabulary(branching=branching, depth=depth, seed=0)
    vocab.n_words = V
    idx = BowIndex(vocab, cap_docs=max(n, 256))
    rng = np.random.default_rng(seed)
    idx._C = np.zeros((max(n, 256), V), dtype=np.float32)
    rows = np.repeat(np.arange(n), words_per_doc)
    cols = rng.integers(0, V, size=n * words_per_doc)
    np.add.at(idx._C, (rows, cols), 1.0)
    idx._df = (idx._C[:n] > 0).sum(axis=0).astype(np.int32)
    idx._ids = list(range(100, 100 + n))
    idx._n = n
    return idx


class TestBowQueryWordsLx13(unittest.TestCase):
    """LX-13：query_words 数值等价、零/非有限分母守卫与无 (n, V) 稠密临时分配。"""

    def test_score_equivalence_min_and_l1(self) -> None:
        rng = np.random.default_rng(123)
        for V, n in ((64, 40), (512, 300), (4096, 128)):
            idx = _make_populated_index(n, V, seed=V + n, words_per_doc=min(200, V))
            # 覆盖稀疏查询、重复词查询与稠密全词查询（触发多块分片）
            queries = [
                rng.integers(0, V, size=25),
                rng.integers(0, V, size=min(400, V * 2)),
                np.concatenate([np.arange(V, dtype=np.int64), rng.integers(0, V, size=V // 2)]),
            ]
            for norm in ("min", "l1"):
                for q in queries:
                    got = dict(idx.query_words(q, top_n=n, min_score=0.0, norm=norm))
                    ref = dict(_ref_query_words(idx, q, top_n=n, min_score=0.0, norm=norm))
                    self.assertEqual(got.keys(), ref.keys())
                    max_diff = max(abs(got[k] - ref[k]) for k in ref)
                    self.assertLess(max_diff, 1e-5, f"V={V}, n={n}, norm={norm}, diff={max_diff}")
                    # min_score 过滤与 top_n=0/负数
                    thr = 0.7 if norm == "l1" else 0.3
                    filt = idx.query_words(q, top_n=10, min_score=thr, norm=norm)
                    self.assertTrue(all(sc >= thr for _k, sc in filt))
                    self.assertLessEqual(len(filt), 10)
                    self.assertEqual(idx.query_words(q, top_n=0, norm=norm), [])
                    self.assertEqual(idx.query_words(q, top_n=-3, norm=norm), [])

    def test_zero_tiny_and_nonfinite_norms_no_nan_inf(self) -> None:
        vocab = BowVocabulary(branching=4, depth=2, seed=0)  # V=16
        idx = BowIndex(vocab, cap_docs=32)
        self.assertEqual(idx.query_words(np.array([1, 2, 3]), top_n=4), [])

        idx.add_words(10, np.array([1, 2, 3, 4], dtype=np.int16))   # 正常匹配文档
        idx.add_words(11, np.array([], dtype=np.int16))             # 空文档（dn == 0）
        idx.add_words(12, np.array([1], dtype=np.int16))            # 极小范数（下调 _C）
        idx.add_words(13, np.array([1, 2], dtype=np.int16))         # NaN 文档
        idx.add_words(14, np.array([1, 2], dtype=np.int16))         # +Inf 文档
        idx._C[2, :] = np.float32(0.0)
        idx._C[2, 1] = np.float32(1e-20)
        idx._C[3, 1] = np.nan
        idx._C[4, 1] = np.inf

        q = np.array([1, 2, 3, 4], dtype=np.int16)
        self.assertEqual(idx.query_words(np.array([], dtype=np.int16), top_n=5), [])

        for norm in ("min", "l1"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                res = idx.query_words(q, top_n=10, min_score=-1.0, norm=norm)
            self.assertEqual([w for w in caught], [], f"unexpected warning for norm={norm}: {caught}")
            scores = dict(res)
            self.assertEqual(len(scores), 5)
            for doc_id, sc in scores.items():
                self.assertTrue(math.isfinite(sc), f"norm={norm} doc={doc_id} score={sc}")
            self.assertEqual(res[0][0], 10)
            self.assertEqual(scores[13], 0.0)
            self.assertEqual(scores[14], 0.0)
            if norm == "min":
                self.assertEqual(scores[11], 0.0)
            else:
                self.assertAlmostEqual(scores[11], 0.5, places=6)

    def test_no_dense_n_by_v_temp_allocation(self) -> None:
        V, n = 4096, 1024
        dense_bytes = n * V * 4  # 16 MB
        idx = _make_populated_index(n, V, seed=77, words_per_doc=400)
        rng = np.random.default_rng(88)
        q_sparse = rng.integers(0, V, size=600)
        q_dense = np.arange(V, dtype=np.int64)
        for q in (q_sparse, q_dense):
            for norm in ("min", "l1"):
                # 预热避免一次性 import/缓存干扰
                idx.query_words(q, top_n=8, norm=norm)
                tracemalloc.start()
                try:
                    out = idx.query_words(q, top_n=8, norm=norm)
                    _cur, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                self.assertEqual(len(out), 8)
                self.assertLess(
                    peak, dense_bytes // 4,
                    f"peak={peak} bytes >= {dense_bytes // 4} (n*V*4={dense_bytes}), len(q)={len(q)}, norm={norm}",
                )

    def test_query_matches_query_words_default_signature(self) -> None:
        rng = np.random.default_rng(9)
        des = rng.integers(0, 256, (600, 32), dtype=np.uint8)
        v = BowVocabulary(branching=4, depth=2, seed=0).train(des, iters=3)
        idx = BowIndex(v, cap_docs=32)
        for i in range(4):
            idx.add(i, des[i * 150:(i + 1) * 150])
        q_des = des[:150]
        self.assertEqual(idx.query(q_des, top_n=3, min_score=0.1),
                         idx.query_words(v.transform(q_des), top_n=3, min_score=0.1, norm="min"))


if __name__ == "__main__":
    unittest.main()
