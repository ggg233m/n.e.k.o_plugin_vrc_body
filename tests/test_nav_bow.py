from __future__ import annotations

import math
import threading
import tracemalloc
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor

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


class TestPackedBowIndex(unittest.TestCase):
    def test_session_index_keeps_original_first_block(self) -> None:
        idx = BowIndex(BowVocabulary(branching=4, depth=2), cap_docs=32)
        for i in range(257):
            idx.add_words(i, np.array([1, 2]))
        self.assertEqual(len(idx), 256)
        self.assertEqual(idx._C.dtype, np.float32)

    def test_empty_batch_growth_and_capacity_limit(self) -> None:
        vocab = BowVocabulary(branching=4, depth=2)
        empty = np.array([], np.int16)
        idx = BowIndex.from_word_rows(vocab, empty, np.array([0]))
        q = np.array([2, 2, 1])
        self.assertEqual(idx.query_words(q), [])
        self.assertEqual(idx._C.nbytes, 0)
        idx.add_words(0, q)
        self.assertEqual(idx.query_words(q, norm="l1"), [(0, 1.0)])
        idx.reserve(idx._cap + 1)
        self.assertEqual(idx._C.shape[0], idx._cap)
        for i in range(1, idx._cap):
            idx.add_words(i, empty)
        result = idx.query_words(q)
        idx.add_words(idx._cap, q)
        self.assertEqual(len(idx), idx._cap)
        self.assertEqual(idx.query_words(q), result)
        self.assertTrue(idx._C.flags.f_contiguous)

    def test_document_norms_match_full_matrix_at_row_boundaries(self) -> None:
        # 分块矩阵乘遇到单行尾块或触发多线程切分时，浮点求和顺序可能与原版不同。
        vocab = BowVocabulary()
        rng = np.random.default_rng(4)
        docs = rng.integers(0, vocab.n_words, size=(258, 522), dtype=np.int16)
        for n in (33, 129, 257):
            with self.subTest(n=n):
                ref = BowIndex(vocab)
                for i, row in enumerate(docs[:n]):
                    ref.add_words(i, row)
                idx = BowIndex.from_word_rows(vocab, docs[:n].ravel(), np.arange(n + 1) * docs.shape[1])
                idf, dn = idx._weights
                np.testing.assert_array_equal(dn, ref._C[:n] @ idf)
                idx.add_words(n, docs[n])
                ref.add_words(n, docs[n])
                self.assertEqual(idx.query_words(docs[n], n + 1), ref.query_words(docs[n], n + 1))

    def test_concurrent_query_and_append_use_the_same_document_prefix(self) -> None:
        # 每轮并发追加一帧，单次查询可以读到追加前或追加后的整套结果，不能混用。
        vocab = BowVocabulary(branching=8, depth=2)
        rng = np.random.default_rng(30)
        docs = rng.integers(0, vocab.n_words, size=(20, 350), dtype=np.int16)
        docs[3] = 7  # 查询期间发生一次词频升位。
        idx = BowIndex.from_word_rows(vocab, docs[0], np.array([0, docs.shape[1]]))
        ref = BowIndex(vocab)
        expected = []
        for i, row in enumerate(docs):
            ref.add_words(i, row)
            expected.append(ref.query_words(docs[-1], len(docs), norm="l1"))
        sync = threading.Barrier(4, timeout=10)

        def run(writer: bool):
            results = []
            for i, row in enumerate(docs[1:], 1):
                sync.wait()
                if writer:
                    idx.add_words(i, row)
                else:
                    results.append(idx.query_words(docs[-1], len(docs), norm="l1"))
            return results

        with ThreadPoolExecutor(max_workers=4) as pool:
            _, *readers = pool.map(run, (True, False, False, False))
        for results in readers:
            for i, hits in enumerate(results):
                self.assertIn(hits, expected[i:i + 2])
        self.assertEqual(idx.query_words(docs[-1], len(docs), norm="l1"), expected[-1])

    def test_compact_columns_preserve_scores_ranking_and_threshold(self) -> None:
        # 多个分块、重复帧和短文档同时出现时，前八名的顺序和阈值边界仍须一致。
        vocab = BowVocabulary(branching=16, depth=3)
        rng = np.random.default_rng(1227)
        docs = [rng.integers(0, vocab.n_words, size=420, dtype=np.int16) for _ in range(410)]
        docs += [docs[3], docs[3][:1], docs[3][:0]]
        ptr = np.cumsum([0] + [len(doc) for doc in docs])
        packed = BowIndex.from_word_rows(vocab, np.concatenate(docs), ptr)
        reference = BowIndex(vocab)
        for i, doc in enumerate(docs):
            reference.add_words(i, doc)
        self.assertTrue(packed._C.flags.f_contiguous)
        self.assertEqual(packed._C.nbytes, len(docs) * vocab.n_words)
        np.testing.assert_array_equal(packed._C, reference._C[:len(docs)])
        for norm in ("l1", "min"):
            for q in (docs[3], docs[-2], np.arange(vocab.n_words)):
                expected = reference.query_words(q, top_n=len(docs), norm=norm)
                self.assertEqual(packed.query_words(q, top_n=len(docs), norm=norm), expected)
                threshold = expected[7][1]
                self.assertEqual(packed.query_words(q, 8, threshold, norm), expected[:8])

    def test_count_width_growth_and_weight_invalidation(self) -> None:
        vocab = BowVocabulary(branching=4, depth=2)
        q = np.array([3, 3, 0, 5])
        for repeats, dtype in ((255, np.uint8), (256, np.uint16), (65536, np.float32)):
            with self.subTest(repeats=repeats):
                first = np.full(repeats, 3, dtype=np.int16)
                packed = BowIndex.from_word_rows(vocab, first, np.array([0, repeats]))
                self.assertEqual(packed._C.dtype, dtype)
                reference = BowIndex(vocab)
                reference.add_words(0, first)
                self.assertEqual(packed.query_words(q, norm="l1"), reference.query_words(q, norm="l1"))
                packed.reserve(3)
                for i, doc in enumerate((np.full(65537, 5), q, q[:1]), 1):
                    packed.add_words(i, doc)
                    reference.add_words(i, doc)
                    self.assertEqual(packed.query_words(q, norm="l1"), reference.query_words(q, norm="l1"))
                np.testing.assert_array_equal(packed._C[:4], reference._C[:4])


if __name__ == "__main__":
    unittest.main()
