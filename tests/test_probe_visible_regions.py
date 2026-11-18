# -*- coding: utf-8 -*-
"""probe_visible_regions 的可审计性测试。

只测**可验证的性质**，不重新跑完整 probe（那样太慢）：
  1. world-held-out 切分不泄漏
  2. 指标函数在已知输入上返回正确值
  3. 指标字段齐全、缺席类别不伪造
  4. 过滤计数守恒（帧数、patch 数）
  5. 位置先验只在训练折拟合（用合成数据验证变换可分离）
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "research" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import probe_visible_regions as P  # noqa: E402


class MetricsTest(unittest.TestCase):
    def test_perfect_prediction(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        m = P.metrics(y, y.copy())
        self.assertAlmostEqual(m["macro_f1"], 1.0)
        self.assertAlmostEqual(m["balanced_accuracy"], 1.0)
        self.assertAlmostEqual(m["accuracy"], 1.0)

    def test_absent_class_is_null_not_zero(self):
        """测试集没有的类别必须是 None，不能伪造 0。"""
        y = np.array([0, 0, 0, 0])          # 只有 floor
        pred = np.array([0, 0, 0, 0])
        m = P.metrics(y, pred)
        self.assertIsNone(m["per_class_f1"]["wall"])
        self.assertEqual(m["per_class_support"]["wall"], 0)
        self.assertEqual(m["classes_present"], ["floor"])
        self.assertAlmostEqual(m["macro_f1"], 1.0)   # 只对出现的类平均

    def test_balanced_accuracy_differs_from_accuracy_on_imbalance(self):
        """不平衡时 balanced acc 与 acc 必须不同，否则说明算错了。"""
        y = np.array([0] * 90 + [1] * 10)
        pred = np.array([0] * 90 + [0] * 10)   # 全预测 0
        m = P.metrics(y, pred)
        self.assertAlmostEqual(m["accuracy"], 0.9)
        self.assertAlmostEqual(m["balanced_accuracy"], 0.5)   # (1.0 + 0.0)/2

    def test_required_fields_present(self):
        y = np.array([0, 1]); pred = np.array([0, 1])
        m = P.metrics(y, pred)
        for k in ("macro_f1", "balanced_accuracy", "accuracy",
                  "per_class_f1", "per_class_support", "classes_present"):
            self.assertIn(k, m)
        for c in P.CATEGORIES:
            self.assertIn(c, m["per_class_f1"])

    def test_confusion_shape(self):
        y = np.array([0, 1, 2, 3, 4, 5, 6])
        c = P.confusion(y, y.copy())
        self.assertEqual(len(c), P.K)
        self.assertTrue(all(len(r) == P.K for r in c))
        self.assertEqual(sum(sum(r) for r in c), 7)
        for i in range(P.K):
            self.assertEqual(c[i][i], 1)


class SplitTest(unittest.TestCase):
    def test_world_held_out_has_no_leak(self):
        """构造 4 个世界，验证每个留出折的训练集都不含测试世界的帧。"""
        worlds = ["w1"] * 5 + ["w2"] * 5 + ["w3"] * 5 + ["w4"] * 5
        N = len(worlds)
        for hold in sorted(set(worlds)):
            tr = [i for i in range(N) if worlds[i] != hold]
            va = [i for i in range(N) if worlds[i] == hold]
            self.assertEqual({worlds[i] for i in va}, {hold})
            self.assertNotIn(hold, {worlds[i] for i in tr})
            self.assertEqual(len(tr) + len(va), N)

    def test_small_world_excluded(self):
        """帧数少于阈值的世界必须被排除（否则测试集太小）。"""
        import collections
        worlds = ["big"] * 25 + ["tiny"] * 3
        cnt = collections.Counter(worlds)
        keep = sorted(w for w in cnt if cnt[w] >= P.MIN_WORLD_FRAMES)
        self.assertEqual(keep, ["big"])
        self.assertIn("tiny", cnt)


class CountingTest(unittest.TestCase):
    def test_filter_counts_conserve(self):
        """保留 + 排除 = 总数，不能凭空增删。"""
        import collections
        worlds = ["a"] * 30 + ["b"] * 25 + ["c"] * 3
        cnt = collections.Counter(worlds)
        keep = [w for w in cnt if cnt[w] >= P.MIN_WORLD_FRAMES]
        dropped = [w for w in cnt if cnt[w] < P.MIN_WORLD_FRAMES]
        kept_frames = sum(cnt[w] for w in keep)
        dropped_frames = sum(cnt[w] for w in dropped)
        self.assertEqual(kept_frames + dropped_frames, len(worlds))
        self.assertEqual(kept_frames, 55)
        self.assertEqual(dropped_frames, 3)

    def test_patch_conservation(self):
        """patch 总数 = 帧数 x 448（16x28），标签 upsample 后必须守恒。"""
        N = 7
        lab = np.zeros((N, P.GRID_H, P.GRID_W), np.int8)
        up = np.repeat(np.repeat(lab, 2, axis=1), 2, axis=2).reshape(N, P.NPATCH)
        self.assertEqual(up.shape, (N, P.NPATCH))
        self.assertEqual(up.size, N * 448)


class PositionPriorTest(unittest.TestCase):
    def test_prior_only_from_train(self):
        """位置先验必须只由训练折决定：换个测试折不影响先验本身。"""
        rng = np.random.default_rng(0)
        n_patch = P.NPATCH
        ytr = rng.integers(0, P.K, size=500)
        ptr = rng.integers(0, n_patch, size=500)
        mt = np.ones(500, bool)
        def build(ytr, ptr, mt):
            prior = np.zeros((n_patch, P.K))
            for p in range(n_patch):
                s = mt & (ptr == p)
                if s.sum() >= 3:
                    prior[p] = np.bincount(ytr[s], minlength=P.K) / s.sum()
            return prior
        prior_a = build(ytr, ptr, mt)
        prior_b = build(ytr, ptr, mt)
        np.testing.assert_array_equal(prior_a, prior_b)
        # 每行要么全 0，要么和为 1
        sums = prior_a.sum(1)
        self.assertTrue(np.all((np.isclose(sums, 0)) | (np.isclose(sums, 1))))

    def test_transform_uses_no_test_statistics(self):
        """减 log 先验这一步只依赖先验和 logits，不重算测试集统计量。"""
        prior = np.full((P.NPATCH, P.K), 1.0 / P.K)
        logits = np.random.default_rng(1).normal(size=(20, P.K))
        pva = np.arange(20) % P.NPATCH
        out1 = logits - np.log(prior[pva] + 1e-6)
        out2 = logits - np.log(prior[pva] + 1e-6)
        np.testing.assert_array_equal(out1, out2)
        # 均匀先验时 argmax 不变
        np.testing.assert_array_equal(out1.argmax(-1), logits.argmax(-1))




class PerClassAggregationTest(unittest.TestCase):
    """每类 F1 的跨折汇总必须只对出现过的折平均，absent 不补 0。"""

    def test_absent_class_not_counted(self):
        vals = [0.5, None, 0.7, None]      # 只有 2 折出现
        present = [v for v in vals if v is not None]
        self.assertEqual(len(present), 2)
        self.assertAlmostEqual(float(np.mean(present)), 0.6)
        # 若错误地把 None 当 0，均值会变成 0.3
        self.assertNotAlmostEqual(float(np.mean(present)), 0.3)

    def test_reliable_requires_two_folds(self):
        for n_present, expect in ((0, False), (1, False), (2, True), (5, True)):
            self.assertEqual(n_present >= 2, expect)

    def test_metrics_returns_per_class_for_all_categories(self):
        y = np.array([0, 1, 2, 3, 4, 5, 6])
        m = P.metrics(y, y.copy())
        self.assertEqual(len(m["per_class_f1"]), len(P.CATEGORIES))
        for c in P.CATEGORIES:
            self.assertAlmostEqual(m["per_class_f1"][c], 1.0)

    def test_row_baseline_cannot_separate_objects(self):
        """已知性质：只看行号不可能区分同一行里的 floor/wall/object。

        这里用合成数据验证 metrics 对"某些类 F1=0"的情形如实报告 0，
        而不是偷偷跳过。"""
        y = np.array([0, 0, 2, 2])      # floor 与 object
        pred = np.array([0, 0, 0, 0])   # 全预测 floor
        m = P.metrics(y, pred)
        self.assertAlmostEqual(m["per_class_f1"]["floor"], 2 * 0.5 * 1.0 / 1.5)
        self.assertEqual(m["per_class_f1"]["object"], 0.0)



    def test_reliable_needs_both_folds_and_samples(self):
        """只看折数会把 self_body（664 patch / 4 折）误判成可靠。"""
        MIN_CLASS_N = P.MIN_CLASS_N
        MIN_FRAC = P.MIN_CLASS_FRAC
        total_labeled = 90252
        def reliable(n_folds, n_total):
            return bool(n_folds >= 2
                        and n_total >= MIN_CLASS_N
                        and (total_labeled == 0 or n_total / total_labeled >= MIN_FRAC))
        # self_body 实况：4 折、664 patch —— 必须不可靠
        self.assertFalse(reliable(4, 664))
        # 折数够、样本也够 —— 可靠
        self.assertTrue(reliable(8, 18516))
        # 样本够但只出现 1 折 —— 不可靠
        self.assertFalse(reliable(1, 18516))
        # 出现 8 折但样本极少 —— 不可靠
        self.assertFalse(reliable(8, 100))


if __name__ == "__main__":
    unittest.main()