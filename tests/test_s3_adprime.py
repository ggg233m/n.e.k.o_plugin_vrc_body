# -*- coding: utf-8 -*-
"""S3 第一阶段（A″ 动作基线 + 遮挡反事实）的可审计性测试。

只测**可验证的性质**，不重跑训练（训练要 20+ 分钟、要 XPU）：
  1. 数据集口径硬校验：四项固定值不符必须中止（不是警告）
  2. 泄漏硬门：wp 非零 / 数值维数不对 / 卡含 [mode] 必须中止
  3. world-held-out 折不泄漏（复用与训练完全相同的 make_folds）
  4. 逐类 mse 与 12 步 masked mse 的分母口径一致（缺席类不伪造 0）
  5. 遮挡：patch→像素映射精确、等面积控制不重叠、颜色只落在 mask 内
  6. 遮挡：原始帧不被就地修改（反事实必须是非破坏的）
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'research' / 'tools'
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import probe_s3_occlusion as OCC  # noqa: E402
import train_s3_adprime as S3  # noqa: E402


def make_manifest(root: Path, **over) -> Path:
    '''写一个最小 manifest.json（只含口径校验读的字段）。'''
    mf = {
        'size': [448, 256],
        'jpeg_q': 90,
        'grid_hz': 5.0,
        'steps': 12,
        'step_s': 0.1,
        'act_dim': 3,
        'wp_mode': 'causal',
        'omega': {'source_hz': 30, 'aggregation': 'interval_abs_peak'},
        'totals': {'kept': 23082},
        'build_cmd': 'test',
        'sessions': {},
    }
    mf.update(over)
    p = root / 'manifest.json'
    p.write_text(json.dumps(mf, ensure_ascii=False), encoding='utf-8')
    return p


class DatasetContractTest(unittest.TestCase):
    '''口径硬校验：任何一项与 v6peak 固定口径不符都必须中止。'''

    def test_accepts_v6peak_contract(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_manifest(root)
            got = S3.check_dataset_contract(root)
            self.assertEqual(got['contract']['grid_hz'], 5.0)
            self.assertEqual(got['contract']['steps'], 12)
            self.assertEqual(got['contract']['step_s'], 0.1)
            self.assertEqual(got['contract']['omega_source_hz'], 30)
            self.assertEqual(got['contract']['omega_aggregation'], 'interval_abs_peak')
            self.assertEqual(got['contract']['wp_mode'], 'causal')
            self.assertEqual(len(got['manifest_sha256']), 64)

    def test_rejects_v5_mean_aggregation(self):
        '''v5omega30 是 interval_abs_mean；静默拿它当 v6peak 必须被拦住。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_manifest(root, omega={'source_hz': 30, 'aggregation': 'interval_abs_mean'})
            with self.assertRaises(SystemExit):
                S3.check_dataset_contract(root)

    def test_rejects_wrong_omega_source_hz(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_manifest(root, omega={'source_hz': 5, 'aggregation': 'interval_abs_peak'})
            with self.assertRaises(SystemExit):
                S3.check_dataset_contract(root)

    def test_rejects_wrong_steps_or_grid(self):
        for over in ({'steps': 8}, {'grid_hz': 10.0}, {'step_s': 0.2},
                     {'wp_mode': 'near'}, {'size': [224, 128]}):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                make_manifest(root, **over)
                with self.assertRaises(SystemExit, msg=str(over)):
                    S3.check_dataset_contract(root)

    def test_rejects_non_causal_wp_mode(self):
        '''wp_mode=far/near 意味着 wp 含未来信息，必须中止。'''
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_manifest(root, wp_mode='far')
            with self.assertRaises(SystemExit):
                S3.check_dataset_contract(root)


def _samples(n=6, wp=(0.0, 0.0), topo=(1.0, 0.5, 0.0), body=(0.2, -0.1),
             path=None, guide=None) -> list:
    out = []
    for i in range(n):
        out.append(dict(sid='s', t=float(i), wp=wp, topo=topo, body=body,
                        path=path, guide=guide, cls='move'))
    return out


class LeakGateTest(unittest.TestCase):
    '''输入白名单是硬门：任何一条泄漏都必须中止，不是警告。'''

    def test_clean_inputs_pass(self):
        r = S3.assert_no_leak(_samples(), 7)
        self.assertTrue(r['forbidden_tags_absent'])
        self.assertEqual(r['numeric_dim'], 7)
        self.assertAlmostEqual(r['wp_abs_max'], 0.0)
        self.assertFalse(r['mode_in_input'])
        self.assertFalse(r['astar_in_input'])
        self.assertFalse(r['future_wp_in_input'])

    def test_nonzero_wp_is_rejected(self):
        '''wp 非零 = 未来路径进了输入；causal 口径下必须是 0。'''
        with self.assertRaises(SystemExit):
            S3.assert_no_leak(_samples(wp=(0.6, 0.0)), 7)

    def test_astar_path_is_rejected(self):
        with self.assertRaises(SystemExit):
            S3.assert_no_leak(_samples(path=[[0.0, 0.8], [0.0, 1.6]]), 7)

    def test_guide_is_rejected(self):
        with self.assertRaises(SystemExit):
            S3.assert_no_leak(_samples(guide={'valid': True}), 7)

    def test_wrong_numeric_dim_is_rejected(self):
        '''8 维 = 含 [mode] 的旧卡口径，必须拒绝。'''
        with self.assertRaises(SystemExit):
            S3.assert_no_leak(_samples(), 8)


class FoldSplitTest(unittest.TestCase):
    '''折必须与训练用的同一函数、同一 seed，且世界不交叉。'''

    def test_no_world_leak_across_folds(self):
        worlds = np.array(['w%02d' % i for i in range(10)] * 5)
        folds = S3.make_folds(worlds, 5, 0)
        self.assertEqual(len(folds), 5)
        seen = []
        for f in folds:
            self.assertGreaterEqual(len(f), 1)
            seen += list(f)
        self.assertEqual(sorted(seen), sorted(set(worlds.tolist())))
        self.assertEqual(len(seen), len(set(seen)), '世界在折间重复出现')

    def test_deterministic_given_seed(self):
        worlds = np.array(['w%02d' % i for i in range(10)] * 3)
        a = S3.make_folds(worlds, 5, 0)
        b = S3.make_folds(worlds, 5, 0)
        c = S3.make_folds(worlds, 5, 1)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_same_function_as_probe_baseline(self):
        '''训练与 ridge 基线必须共用同一折定义，否则不可比。'''
        from probe_s1_baselines import make_folds as baseline_folds
        worlds = np.array(['a', 'b', 'c', 'd', 'e'] * 4)
        self.assertEqual(S3.make_folds(worlds, 5, 0), baseline_folds(worlds, 5, 0))


class MetricTest(unittest.TestCase):
    '''12 步 masked mse 的口径：分母是 mask 和，不是样本数。'''

    def test_by_class_uses_same_denominator(self):
        n = 4
        pred = np.zeros((n, 12, 3), np.float32)
        act = np.zeros((n, 12, 3), np.float32)
        act[0, :, :2] = 1.0
        mask = np.ones((n, 12), np.float32)
        cls = np.array(['move', 'move', 'idle', 'idle'])
        out = S3.by_class_mse(pred, act, mask, cls)
        # move 两窗：第 0 窗 err = 12*2*1^2 = 24，第 1 窗 err = 0；分母是 mask 和 = 24
        # ⇒ 24/24 = 1.0。**不是**按窗口数 2 平均（那会得到 12.0），也不是 0.5。
        self.assertAlmostEqual(out['move'], 1.0)
        self.assertAlmostEqual(out['idle'], 0.0)

    def test_absent_class_not_fabricated(self):
        pred = np.zeros((2, 12, 3), np.float32)
        act = np.zeros((2, 12, 3), np.float32)
        mask = np.ones((2, 12), np.float32)
        cls = np.array(['move', 'move'])
        out = S3.by_class_mse(pred, act, mask, cls)
        self.assertIn('move', out)
        self.assertNotIn('idle', out)     # 缺席类不出现，不伪造 0

    def test_masked_steps_do_not_dilute(self):
        '''被 mask 掉的步不能进分母，否则误差被稀释。'''
        pred = np.zeros((2, 12, 3), np.float32)
        act = np.zeros((2, 12, 3), np.float32)
        act[:, :6, :2] = 2.0
        mask = np.zeros((2, 12), np.float32)
        mask[:, :6] = 1.0
        m = S3.masked_mse12(pred, act, mask, ch=2)
        self.assertAlmostEqual(m, 8.0)    # 每步 (2^2+2^2)/1 = 8（分母是 mask 和 = 6）
        self.assertAlmostEqual(m, 4.0 * 2.0)


class OcclusionGeometryTest(unittest.TestCase):
    '''遮挡几何：patch 网格 → 像素，必须精确且不越界。'''

    def test_mask_upscale_is_exact(self):
        m = np.zeros((OCC.GRID_H, OCC.GRID_W), bool)
        m[0, 0] = True
        px = OCC.mask_to_pixel(m)
        self.assertEqual(px.shape, (256, 448))
        self.assertEqual(int(px.sum()), OCC.PATCH_PX * OCC.PATCH_PX)
        self.assertTrue(px[:32, :32].all())
        self.assertFalse(px[32:, :].any())

    def test_grid_shape_matches_export(self):
        '''导出的 patch 网格就是 8x14；不一致说明像素口径算错了。'''
        self.assertEqual((OCC.GRID_H, OCC.GRID_W), (8, 14))
        self.assertEqual(OCC.PATCH_PX * OCC.GRID_W, 448)
        self.assertEqual(OCC.PATCH_PX * OCC.GRID_H, 256)

    def test_occlusion_only_touches_mask(self):
        img = np.full((256, 448, 3), 200, np.uint8)
        m = np.zeros((OCC.GRID_H, OCC.GRID_W), bool)
        m[3, 5] = True
        out = OCC.apply_occlusion(img, m)
        changed = (out != img).any(-1)
        self.assertEqual(int(changed.sum()), OCC.PATCH_PX * OCC.PATCH_PX)
        self.assertTrue(changed[3 * 32:(3 + 1) * 32, 5 * 32:(5 + 1) * 32].all())

    def test_original_frame_not_mutated(self):
        '''反事实必须非破坏：原始帧不能被就地改掉。'''
        img = np.full((256, 448, 3), 200, np.uint8)
        before = img.copy()
        m = np.zeros((OCC.GRID_H, OCC.GRID_W), bool)
        m[0, 0] = True
        OCC.apply_occlusion(img, m)
        np.testing.assert_array_equal(img, before)


class RandomControlTest(unittest.TestCase):
    '''随机等面积对照：面积相等、与类别不重叠、可复现。'''

    def test_same_area_and_disjoint(self):
        cat = np.zeros((OCC.GRID_H, OCC.GRID_W), bool)
        cat[0, :4] = True
        rng = np.random.default_rng(0)
        ctl, deg = OCC.random_control_mask(cat, rng)
        self.assertEqual(int(ctl.sum()), int(cat.sum()))
        self.assertFalse(deg)
        self.assertFalse((ctl & cat).any(), '候选充足时对照必须与该类不重叠')

    def test_reproducible_with_same_seed(self):
        cat = np.zeros((OCC.GRID_H, OCC.GRID_W), bool)
        cat[2, 2:7] = True
        a, _ = OCC.random_control_mask(cat, np.random.default_rng(7))
        b, _ = OCC.random_control_mask(cat, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)

    def test_empty_category_gives_empty_control(self):
        cat = np.zeros((OCC.GRID_H, OCC.GRID_W), bool)
        ctl, deg = OCC.random_control_mask(cat, np.random.default_rng(0))
        self.assertEqual(int(ctl.sum()), 0)
        self.assertFalse(deg)

    def test_full_frame_category_still_gets_full_area_control(self):
        '''2026-11-08 修 bug：整帧都是该类时**也必须**给出等面积对照。

        旧实现返回全 False ⇒ delta_rand≡0 ⇒ 该帧无条件判「类别>随机」，这正是审计
        抓到的 floor 结论失真来源（201 帧里 50 帧踩中）。现在面积必须严格等于 k，
        并标记 degraded=True 表示对照被迫与类别重叠。
        '''
        cat = np.ones((OCC.GRID_H, OCC.GRID_W), bool)
        ctl, deg = OCC.random_control_mask(cat, np.random.default_rng(0))
        self.assertEqual(int(ctl.sum()), OCC.GRID_H * OCC.GRID_W)
        self.assertTrue(deg)

    def test_control_area_always_covers_all_sizes(self):
        '''k 从 1 到 112 全扫：面积必须恒等于 k，且只有 k>56 才 degraded。'''
        rng = np.random.default_rng(3)
        total = OCC.GRID_H * OCC.GRID_W
        for k in range(1, total + 1):
            cat = np.zeros(total, bool)
            cat[rng.choice(total, size=k, replace=False)] = True
            cat = cat.reshape(OCC.GRID_H, OCC.GRID_W)
            ctl, deg = OCC.random_control_mask(cat, np.random.default_rng(k))
            self.assertEqual(int(ctl.sum()), k, 'k=%d 时对照面积不等于 k' % k)
            self.assertEqual(deg, k > total - k, 'k=%d 时 degraded 标记不对' % k)

    def test_control_never_empty_means_never_free_win(self):
        '''关键回归：对照非空 ⇒ delta_rand 不会恒 0 ⇒ 不再有「无对照必胜」。'''
        cat = np.zeros((OCC.GRID_H, OCC.GRID_W), bool)
        cat[0, :10] = True      # k=10
        ctl, deg = OCC.random_control_mask(cat, np.random.default_rng(1))
        self.assertGreater(int(ctl.sum()), 0)
        self.assertFalse(deg)


class Num7Test(unittest.TestCase):
    '''数值旁路必须是 7 维、无 mode，顺序固定。'''

    def test_order_and_dim(self):
        s = dict(wp=(0.1, 0.2), topo=(3.0, 4.0, 0.0), body=(5.0, 6.0))
        v = OCC.build_num7(s)
        self.assertEqual(v.shape, (7,))
        np.testing.assert_allclose(v, [0.1, 0.2, 3.0, 4.0, 0.0, 5.0, 6.0], rtol=1e-6)

    def test_missing_fields_default_to_zero(self):
        '''缺失值契约：一律 0.0，不写 NaN。'''
        v = OCC.build_num7({})
        np.testing.assert_allclose(v, np.zeros(7))
        self.assertFalse(np.isnan(v).any())


class BlockNormTest(unittest.TestCase):
    '''动作块范数只吃 vx/vz 两通道，与 mse12 主口径一致。'''

    def test_ignores_omega_channel(self):
        d = np.zeros((12, 3), np.float32)
        d[:, 0] = 3.0
        d[:, 2] = 100.0     # omega 很大但不该计入
        self.assertAlmostEqual(OCC.block_norm(d), 3.0 * np.sqrt(12), places=5)

    def test_zero_delta_is_zero(self):
        self.assertAlmostEqual(OCC.block_norm(np.zeros((12, 3), np.float32)), 0.0)


if __name__ == '__main__':
    unittest.main()