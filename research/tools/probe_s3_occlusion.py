# -*- coding: utf-8 -*-
"""S3 视觉反事实诊断（只读）：在留出世界上遮挡 object / wall / floor，
看动作块变化，并与同面积的随机遮挡对照。

为什么这么设计
--------------
* 只做推理时干预，不改训练口径、不改数据、不改权重；本脚本不产生任何 checkpoint。
* 遮挡只作用于当前帧（t）；历史帧（t-0.2 s）保持原样 —— 干预的是「此刻看到什么」，
  不是「过去看到什么」。
* 每帧三个类别各配一个等面积随机遮挡对照（在非该类 patch 里均匀抽同样多块），
  于是「类别有效性」= 类别遮挡引起的动作变化 减去 等面积随机遮挡引起的动作变化。
* 所有变体（含 original）都经过同一套 JPEG q=90 重编码再送主干，保证差异只来自遮挡。

能说什么、不能说什么
-------------------
允许：视觉表征 / 动作反事实敏感性证据（遮挡该类区域会改变动作块多少、方向是否一致）。
禁止：写成「模型理解场景」「模型知道什么是墙」。遮挡是分布外输入，本诊断只反映
      该动作头对这段像素的依赖强度，不是语义理解的证明。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_s3_occlusion.py \\
        --run .venv_xpu\\runs\\s3_free_explore_adprime \\
        --export-dir G:\\vrc_annotation\\export_v2 \\
        --out .venv_xpu\\runs\\s3_free_explore_adprime\\occlusion
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

CATS = ('floor', 'wall', 'object')
GRID_H, GRID_W = 8, 14
PATCH_PX = 32          # 448/14 = 256/8 = 32
JPEG_Q = 90            # 与数据集 manifest 的 jpeg_q 一致
RANDOM_SEED = 0


def grid_of_mask(labels_2d, cat_idx: int):
    '''(8,14) 布尔：该类别覆盖的 patch。'''
    return np.asarray(labels_2d) == int(cat_idx)


def mask_to_pixel(mask2d):
    '''(8,14) 布尔 -> (256,448) 布尔。'''
    return np.repeat(np.repeat(np.asarray(mask2d, dtype=bool), PATCH_PX, axis=0),
                     PATCH_PX, axis=1)


def apply_occlusion(img, mask2d, color=0):
    '''把命中的 patch 涂成 color（默认黑）。返回新数组，不修改入参。'''
    out = np.array(img, copy=True)
    px = mask_to_pixel(mask2d)
    out[px] = color
    return out


def random_control_mask(cat_mask, rng):
    '''等面积随机遮挡：抽与 cat_mask **同样多**的 patch 抹掉。

    ⚠️ 2026-11-08 修正（审计发现，这条曾让 floor 结论失真）：
    原实现在非该类候选数不足 k（即类别占画面过半，k > 56/112）时**返回全 False 掩码**，
    而空掩码涂黑后图像逐像素不变 ⇒ delta_rand 恒等于 0 ⇒ 该帧无条件计入「类别 > 随机」。
    floor 201 帧里有 50 帧踩中（24.9%），把胜率从真实的 ~0.54 抬到了 0.65。

    现在的抽法：先从「非该类」patch 里抽 min(k, 非该类数) 个；若不足，再从该类里补齐。
    于是**任何 k 都能抽到、面积严格等于 k**，只在必要时才与类别重叠。
    返回值是 (mask, degraded)：degraded=True 表示这一帧的对照被迫与类别重叠。
    '''
    cat = np.asarray(cat_mask, dtype=bool)
    k = int(cat.sum())
    flat = np.zeros(cat.size, dtype=bool)
    if k <= 0:
        return flat.reshape(cat.shape), False
    non = np.flatnonzero(~cat.ravel())
    take_non = min(k, int(len(non)))
    degraded = take_non < k          # True = 必须与类别重叠才能凑够面积
    chosen = list(rng.choice(non, size=take_non, replace=False)) if take_non else []
    rest = k - take_non
    if rest > 0:
        inside = np.flatnonzero(cat.ravel())
        chosen += list(rng.choice(inside, size=min(rest, int(len(inside))), replace=False))
    flat[chosen] = True
    return flat.reshape(cat.shape), degraded


def build_num7(sample: dict):
    '''数值旁路 7 维：wp2 + topo3 + body2（卡 v2，无 mode）。'''
    wp = sample.get('wp') or (0.0, 0.0)
    tp = sample.get('topo') or (0.0, 0.0, 0.0)
    bd = sample.get('body') or (0.0, 0.0)
    return np.array([float(wp[0]), float(wp[1]),
                     float(tp[0]), float(tp[1]), float(tp[2]),
                     float(bd[0]), float(bd[1])], dtype=np.float32)


def block_norm(d):
    '''动作块范数：12 步 x (vx,vz)，与 mse12 主口径同样的通道。'''
    return float(np.linalg.norm(np.asarray(d)[:, :2]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=r'.venv_xpu\runs\s3_free_explore_adprime')
    ap.add_argument('--export-dir', default=r'G:\vrc_annotation\export_v2')
    ap.add_argument('--dataset',
                    default=r'G:\vrc_recording\vrc_model\dataset\m0_policy_448_v6peak')
    ap.add_argument('--model',
                    default=r'G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3')
    ap.add_argument('--out', default='')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='xpu')
    ap.add_argument('--seed', type=int, default=RANDOM_SEED)
    a = ap.parse_args(argv)

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from PIL import Image

    import train_policy_lora as T
    import train_readout_s2 as S2
    from probe_s1_baselines import load_world_map

    run = Path(a.run)
    out = Path(a.out) if a.out else run / 'occlusion'
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / 'tmp_imgs'
    tmp.mkdir(parents=True, exist_ok=True)

    summary = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    folds = summary['worlds_test_folds']
    dataset = Path(a.dataset)
    world_map = load_world_map(dataset)

    # ---------- 1) 标注 -> 数据集窗口 ----------
    exp = Path(a.export_dir)
    z = np.load(exp / 'patch_labels.npz')
    labels = z['labels']                      # (n,8,14) int8，0=未标注，1..7=类别
    cats = [str(x) for x in z['categories']]
    sample_ids = [str(x) for x in z['sample_id']]
    cat_idx = {c: cats.index(c) + 1 for c in CATS}
    print('[anno] n=%d categories=%s' % (len(sample_ids), cats), flush=True)

    samples = T.build_index(dataset, None)
    samples = [s for s in samples
               if int(np.asarray(s['mask']).sum()) > 0 and s['act'].shape[0] >= T.K_STEPS]
    samples.sort(key=lambda s: (s['sid'], float(s['t'])))
    by_key = {}
    for s in samples:
        stem = Path(s['img']).stem
        if stem.endswith('_L'):
            stem = stem[:-2]
        by_key.setdefault((s['sid'], stem), s)

    recs = []
    miss = 0
    for i, sid in enumerate(sample_ids):
        parts = sid.split('/')
        if len(parts) != 3:
            miss += 1
            continue
        world, sess, stem = parts
        s = by_key.get((sess, stem))
        if s is None:
            miss += 1
            continue
        recs.append(dict(idx=int(i), world=str(world), sess=sess, stem=stem,
                         sample=s, labels=labels[i]))
    print('[anno] 映射到数据集窗口 %d / 缺 %d' % (len(recs), miss), flush=True)
    if not recs:
        raise SystemExit('没有任何标注帧能映射到数据集窗口，无法做反事实诊断')

    # ---------- 2) 逐折拿到留出世界的标注帧 ----------
    per_fold = {}
    for fi, test_worlds in enumerate(folds):
        sel = [r for r in recs if r['world'] in set(test_worlds)]
        per_fold[fi] = sel
        print('[fold %d] test_worlds=%s  标注帧=%d' % (fi, test_worlds, len(sel)),
              flush=True)

    # ---------- 3) 生成所有变体图像（含 original 的同步重编码） ----------
    t0 = time.time()
    variants = {}
    # 对照被迫与类别重叠的帧数（只在类别占画面过半时发生，必须如实报）
    degraded_frames = {}
    for r in recs:
        cur = np.asarray(Image.open(r['sample']['img']).convert('RGB'))
        rng = np.random.default_rng(a.seed * 100003 + r['idx'])
        vs = [('original', cur)]
        for c in CATS:
            cm = grid_of_mask(r['labels'], cat_idx[c])
            if int(cm.sum()) == 0:
                continue
            _ctl, _deg = random_control_mask(cm, rng)
            if _deg:
                degraded_frames[c] = degraded_frames.get(c, 0) + 1
            vs.append((c, apply_occlusion(cur, cm)))
            vs.append(('random_%s' % c, apply_occlusion(cur, _ctl)))
        paths = []
        for name, img in vs:
            p = tmp / ('a%05d_%s.jpg' % (r['idx'], name))
            Image.fromarray(img).save(p, quality=JPEG_Q)
            paths.append((name, str(p)))
        variants[r['idx']] = paths
    print('[occ] 变体图像 %d 个（%d 帧），%.1fs'
          % (sum(len(v) for v in variants.values()), len(recs), time.time() - t0),
          flush=True)

    # ---------- 4) 冻结主干 -> 末位 hidden ----------
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()
    inner = getattr(model, 'model', model)

    flat = []
    for r in recs:
        for name, p in variants[r['idx']]:
            flat.append((r['idx'], name, p))
    rec_by_idx = {r['idx']: r for r in recs}

    hiddens = {}
    B = int(a.batch)
    with torch.no_grad():
        for s0 in range(0, len(flat), B):
            chunk = flat[s0:s0 + B]
            sub = []
            for anno_idx, name, p in chunk:
                s2 = dict(rec_by_idx[anno_idx]['sample'])
                s2['img'] = Path(p)
                sub.append(s2)
            ds = T.PolicyDataset(sub, proc, 448 * 256, 448 * 256, training=False)
            dl = DataLoader(ds, batch_size=len(sub), shuffle=False,
                            collate_fn=T.make_collate(proc, 448 * 256, 448 * 256),
                            num_workers=0)
            for batch in dl:
                o = inner(**{k: v.to(a.device) for k, v in batch['inputs'].items()},
                          use_cache=False, output_hidden_states=True)
                am = batch['inputs']['attention_mask'].to(a.device)
                pos = am.sum(1) - 1
                h = o.hidden_states[-1]
                h = h[torch.arange(h.shape[0], device=h.device), pos]
                hs = h.float().cpu().numpy()
                for j, (anno_idx, name, _p) in enumerate(chunk):
                    hiddens[(anno_idx, name)] = hs[j]
                del o, h, hs
            done = min(s0 + B, len(flat))
            if done == len(flat) or (s0 // B) % 20 == 0:
                print('  [backbone] %d/%d  %.0fs' % (done, len(flat), time.time() - t0),
                      flush=True)
    print('[backbone] hidden 完成 %d 条，%.1fs' % (len(hiddens), time.time() - t0),
          flush=True)
    del model

    # ---------- 5) 逐折喂各自的留出世界动作头 ----------
    results = {}
    for fi, test_worlds in enumerate(folds):
        sel = per_fold[fi]
        if not sel:
            results[fi] = []
            continue
        wpath = run / 'weights' / ('a_dprime_fold%d.pt' % fi)
        w = torch.load(wpath, weights_only=False)
        # use_stop=True：训练侧存的是带 stop_head 的完整 state_dict，strict 载入必须
        # 结构一致。这里只是**不读** stop 输出（logit 丢弃），stop 不参与任何结论。
        head = S2.ArmModel('last_mlp', num_dim=7, q_dim=256, n_query=4,
                           stop_hidden=64, use_stop=True)
        head.load_state_dict(w['state_dict'])
        head.eval()
        mu = np.asarray(w['num_mu'], dtype=np.float32)
        sd = np.asarray(w['num_sd'], dtype=np.float32)

        def predict(hvec, num7):
            x = ((np.asarray(num7, dtype=np.float32) - mu) / (sd + 1e-8))[None, :]
            with torch.no_grad():
                p, _ = head(torch.from_numpy(np.asarray(hvec, dtype=np.float32))[None, :],
                            torch.from_numpy(x))
            return p.numpy()[0]          # (12,3)

        rows = []
        for r in sel:
            num7 = build_num7(r['sample'])
            h0 = hiddens.get((r['idx'], 'original'))
            if h0 is None:
                continue
            a0 = predict(h0, num7)
            rec = dict(idx=r['idx'], world=r['world'], fold=fi, a_orig=a0)
            for c in CATS:
                hc = hiddens.get((r['idx'], c))
                hr = hiddens.get((r['idx'], 'random_%s' % c))
                if hc is None or hr is None:
                    continue
                ac = predict(hc, num7)
                ar = predict(hr, num7)
                rec[c] = dict(delta=ac - a0, delta_rand=ar - a0,
                              n_patch=int(grid_of_mask(r['labels'], cat_idx[c]).sum()))
            rows.append(rec)
        results[fi] = rows
        print('[fold %d] 反事实帧 %d' % (fi, len(rows)), flush=True)

    # ---------- 6) 汇总 ----------
    agg = {c: {'n_frames': 0, 'n_patch_sum': 0, 'cat': [], 'rand': []} for c in CATS}
    all_deltas = {c: [] for c in CATS}
    for fi, rows in results.items():
        for rec in rows:
            for c in CATS:
                if c not in rec:
                    continue
                dc, dr = rec[c]['delta'], rec[c]['delta_rand']
                nc, nr = block_norm(dc), block_norm(dr)
                agg[c]['n_frames'] += 1
                agg[c]['n_patch_sum'] += rec[c]['n_patch']
                agg[c]['cat'].append(nc)
                agg[c]['rand'].append(nr)
                all_deltas[c].append(np.asarray(dc)[:, :2].reshape(-1))

    report = {'design': {
        'intervention': '当前帧 patch 涂黑（32x32 px/patch），历史帧不动',
        'control': '等面积随机遮挡（在非该类 patch 里均匀抽同样多块，逐帧固定 seed）',
        'reencode': '所有变体（含 original）统一 JPEG q=%d 重编码后再送主干' % JPEG_Q,
        'backbone': 'frozen GameScaling-0.8B-S3（视觉塔 + LM）末位 hidden',
        'head': 'A″（1024->256+LayerNorm -> ActionHead），使用该世界的留出折权重',
        'metric': '12 步 x (vx,vz) 动作块 L2 差异',
    }, 'categories': {}}

    for c in CATS:
        d = agg[c]
        if not d['cat']:
            report['categories'][c] = dict(n_frames=0, note='该类别在留出世界无样本')
            continue
        cat = np.asarray(d['cat'])
        rnd = np.asarray(d['rand'])
        deltas = np.stack(all_deltas[c])
        mean_dir = deltas.mean(0)
        cos = []
        for v in deltas:
            nv, nm = float(np.linalg.norm(v)), float(np.linalg.norm(mean_dir))
            cos.append(float(v @ mean_dir / (nv * nm + 1e-12)) if nv > 1e-9 else 0.0)
        report['categories'][c] = dict(
            n_frames=int(d['n_frames']),
            n_patch_total=int(d['n_patch_sum']),
            n_patch_mean=float(d['n_patch_sum'] / max(d['n_frames'], 1)),
            delta_norm_cat=dict(mean=float(cat.mean()), std=float(cat.std()),
                                median=float(np.median(cat))),
            delta_norm_random=dict(mean=float(rnd.mean()), std=float(rnd.std()),
                                   median=float(np.median(rnd))),
            delta_norm_diff=dict(mean=float((cat - rnd).mean()),
                                 std=float((cat - rnd).std())),
            frac_cat_gt_random=float((cat > rnd).mean()),
            direction_consistency=dict(
                mean_cos_to_category_mean=float(np.mean(cos)),
                frac_positive_cos=float((np.asarray(cos) > 0).mean()),
                note='与「该类平均动作变化方向」的余弦；1=完全同向'),
        )

    report['per_fold_n_frames'] = {str(fi): len(rows) for fi, rows in results.items()}
    report['degraded_control_frames'] = degraded_frames
    report['degraded_control_note'] = (
        '对照被迫与类别重叠的帧数（类别占画面 >56/112 时才会发生）。'
        '2026-11-08 修 bug 前这些帧的对照是**全空掩码**（等于没遮挡 ⇒ delta_rand≡0 ⇒ 无条件判类别胜'
        '），floor 有 50/201 帧受影响并抬高了胜率；修好后对照面积严格相等，只在必要时重叠。')
    report['caveats'] = [
        '遮挡是分布外输入：黑块从未在训练中出现过，变化量含分布外成分；',
        '随机等面积对照吸收了一部分分布外成分，所以看差值而不是绝对值；',
        '本诊断是表征/动作敏感性证据，不得写成「模型理解场景」或「模型认得墙」；',
        'self_body / unknown / ceiling / sky 不在本轮三类的报告范围内；',
        '样本量受人工标注帧限制（每类帧数见 n_frames），不能外推到全数据集；',
        '本脚本只读推理，不训练、不改权重、不改数据。',
    ]
    report['n_anno_frames'] = len(recs)
    report['elapsed_s'] = round(time.time() - t0, 1)

    (out / 'occlusion_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')

    print()
    print('%-8s %6s %7s %9s %9s %9s %8s %8s'
          % ('cat', 'frames', 'patches', 'cat_delta', 'rand_delta', 'diff',
             'cat>rand', 'cos'))
    for c in CATS:
        r = report['categories'].get(c, {})
        if not r.get('n_frames'):
            print('%-8s %6d  (no samples)' % (c, 0))
            continue
        print('%-8s %6d %7d %9.4f %9.4f %9.4f %8.3f %8.3f'
              % (c, r['n_frames'], r['n_patch_total'],
                 r['delta_norm_cat']['mean'], r['delta_norm_random']['mean'],
                 r['delta_norm_diff']['mean'], r['frac_cat_gt_random'],
                 r['direction_consistency']['mean_cos_to_category_mean']))
    print('[done] %s' % (out / 'occlusion_report.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())