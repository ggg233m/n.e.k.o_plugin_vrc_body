# -*- coding: utf-8 -*-
"""S3 第一阶段基线：自由探索与视觉运动的 A″ 动作基线（冻结主干，只训读出+动作头）。

口径（2026-11-08 拍板，本脚本是这轮唯一真源）
---------------------------------------------
* 数据：m0_policy_448_v6peak（10 session = 10 world / 23,068 可评估窗口）。
  manifest 原始 kept=23,082，其中 14 窗 cls='none' / mask 全 0，按既有口径
  在 build_index 处跳过（train_policy_lora.py:111）⇒ 23,068。
* 固定采样口径（不许改）：原始录制 30 Hz、观测 5 Hz、动作标签 10 Hz、
  12 步 / 1.2 s、omega 用 30 Hz 子采样 peak 聚合。这四项由数据集 manifest 的
  grid_hz / steps / step_s / omega 段读出来并写字面校验，不接受命令行改。
* 折：world 名排序 → seed 打乱 → array_split 成 5 折（world/session-held-out）。
  v6peak 里 session 与 world 一一对应，所以「会话隔离」与「留一世界」在此等价。
* 输入（严格白名单）：当前帧 + t−0.2 s 历史帧图像、当前/历史本体数值、
  因果历史 [topo]（causal 模式下 = (past_prog, past_lateral, 0.0)，只依赖 t 之前的
  轨迹）。禁止：未来 wp、A* 路径、task card、[mode]、特权 nav_state。
* 主干全冻结；只训 A″ 读出（1024→256 + LayerNorm）+ 动作头。
* 指标：完整 12 步 masked mse（12 × (vx,vz)），与 ridge 基线同分母；
  另报 move / trans / idle 分项。3 通道（含 omega）只作诊断。

⚠️ stop_head 只作诊断：它不进任何「安全能力」结论，也不落 stop_head.pt、
不生成 deployment manifest。真正的停止语义属于后续阶段，本轮不宣称。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_policy_lora as T                       # noqa: E402
import train_readout_s2 as S2                       # noqa: E402  复用同一 A″ 结构定义
from policy_text import assert_card_clean, build_policy_text  # noqa: E402
from probe_s1_baselines import (load_world_map, make_folds,  # noqa: E402
                                numeric7, sample_key)

# 折定义与 ridge 基线**共用同一个函数**（probe_s1_baselines.make_folds），
# 否则「模型 vs 基线」不可比。这里只做一次 re-export，不允许另写一套。
make_folds = make_folds
# 主指标：12 步 × (vx,vz) 的 masked mse，分母 = mask 和。
# 直接复用 S2.mse_masked，保证与神经网络训练侧、ridge 侧同一分母。
masked_mse12 = S2.mse_masked

K_STEPS = T.K_STEPS
ARM_KEY = 'A_dprime'
DTYPE_POLICY = 'fp16_cache_float32_train'

# ---- 数据集口径硬校验：四项固定值，manifest 对不上就中止 ----
EXPECT = {
    'grid_hz': 5.0,          # 观测 5 Hz
    'steps': 12,             # 12 步
    'step_s': 0.1,           # 10 Hz 动作标签 -> 12 步 = 1.2 s
    'act_dim': 3,            # (vx, vz, omega)
    'wp_mode': 'causal',     # wp 恒 0（无未来）
    'omega_source_hz': 30,   # omega 用 30 Hz 子采样
    'omega_aggregation': 'interval_abs_peak',
    'size': [448, 256],
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def check_dataset_contract(dataset: Path) -> dict:
    '''把 manifest 的固定口径读出来逐项校验；任何一项不符即 SystemExit。'''
    mf = json.loads((dataset / 'manifest.json').read_text(encoding='utf-8'))
    om = mf.get('omega') or {}
    got = {
        'grid_hz': float(mf.get('grid_hz')),
        'steps': int(mf.get('steps')),
        'step_s': float(mf.get('step_s')),
        'act_dim': int(mf.get('act_dim')),
        'wp_mode': str(mf.get('wp_mode')),
        'omega_source_hz': int(om.get('source_hz') or 0),
        'omega_aggregation': str(om.get('aggregation')),
        'size': list(mf.get('size')),
    }
    bad = {k: (EXPECT[k], got[k]) for k in EXPECT if got[k] != EXPECT[k]}
    if bad:
        raise SystemExit('数据集口径不符（期望, 实际）：%s' % bad)
    return dict(manifest_sha256=sha256_file(dataset / 'manifest.json'),
                totals=mf.get('totals'), contract=got,
                build_cmd=mf.get('build_cmd'))


def load_hidden_full(cache_dir: Path, samples: list) -> tuple:
    '''读末位 hidden 缓存（(n,1024) fp16），按样本键逐条对齐，缺一条就报错。'''
    index = json.loads((cache_dir / 'index.json').read_text(encoding='utf-8'))
    key2row = {k: i for i, k in enumerate(index['keys'])}
    want = [sample_key(s) for s in samples]
    missing = [k for k in want if k not in key2row]
    if missing:
        raise RuntimeError('hidden 缓存缺 %d 条（首例 %s）；缓存与当前样本键序列不一致，'
                           '必须重抽而不是静默复用' % (len(missing), missing[0]))
    row_of = np.array([key2row[k] for k in want], dtype=np.int64)
    parts = [np.load(cache_dir / info['file']) for _, info in index['sessions'].items()]
    big = np.concatenate(parts, axis=0).astype(np.float32)
    if big.shape[0] != len(index['keys']):
        raise RuntimeError('缓存行数 %d != keys %d' % (big.shape[0], len(index['keys'])))
    hashes = {info['file']: sha256_file(cache_dir / info['file'])
              for _, info in index['sessions'].items()}
    meta = dict(dir=str(cache_dir), spec=index.get('spec'), model=index.get('model'),
                hash=index.get('hash'), n_keys=len(index['keys']),
                total_bytes=int(index.get('total_bytes') or 0),
                file_sha256=hashes,
                aggregate_sha256=sha256_text(''.join(sorted(hashes.values()))))
    return big[row_of], meta


def assert_no_leak(samples: list, num_dim: int) -> dict:
    '''泄漏硬门：不许 A* 路径 / task card / [mode] / 未来 wp。

    两层检查：字段级全量扫 path/guide；文本级把全部样本的卡文本拼起来统一断言。
    '''
    n_path = sum(1 for s in samples if s.get('path'))
    n_guide = sum(1 for s in samples if s.get('guide'))
    if n_path or n_guide:
        raise SystemExit('数据集含 A*/任务卡字段：path=%d guide=%d => 本实验拒绝读取'
                         % (n_path, n_guide))
    if num_dim != 7:
        raise SystemExit('数值旁路必须是 7 维（wp2+topo3+body2，卡 v2 无 [mode]），实得 %d'
                         % num_dim)
    wp_max = 0.0
    for s in samples:
        wp = s.get('wp') or (0.0, 0.0)
        wp_max = max(wp_max, abs(float(wp[0])), abs(float(wp[1])))
    if wp_max > 1e-9:
        raise SystemExit('wp 非零（max=%.6f）：因果模式要求 wp 恒 0，否则属于未来信息泄漏'
                         % wp_max)
    blob = '\n'.join(build_policy_text(s.get('wp'), s.get('topo'), s.get('body'))
                     for s in samples)
    assert_card_clean(blob)
    # 2026-11-08 修正（审计发现）：原来这几项是**字面量 False**，等于「自己宣布自己干净」。
    # 现在改成从实际数据/实际卡文本量出来，任何一项为真就中止。
    #   * [mode]：mode 字段可能存在于 labels.jsonl（运行时停止决策要用），但绝不许进卡；
    #     因此测的是「卡文本里有没有 [mode]」以及「数值旁路是否只有 7 维」。
    #   * A* / 任务卡：卡里不得出现 [guide] / "Path ahead" / "Task instruction"。
    #   * 未来 wp：causal 口径下 wp 必须恒 0（上面已断言）。
    from policy_text import FORBIDDEN_CARD_TAGS
    card_mode = '[mode]' in blob
    card_guide = ('[guide]' in blob) or ('Path ahead' in blob)
    card_task = 'Task instruction' in blob
    if card_mode or card_guide or card_task:
        raise SystemExit('卡文本含被禁字段：mode=%s guide=%s task=%s'
                         % (card_mode, card_guide, card_task))
    # mode 字段本身在数据集里的分布（只记录，不作为输入）
    n_mode_field = sum(1 for s in samples if int(s.get('mode', 0) or 0) != 0)
    # 特权 nav_state：判据是「mode 有没有以任何形式进入模型输入」。两层量：
    #   (a) 卡文本里出现 [mode]（上面已测）；
    #   (b) 数值旁路维数不是 7（8 维 = 旧卡含 mode 维）。
    # 两者任一成立即视为特权状态进了输入。注意 mode **字段本身在数据集里是存在的**
    # （运行时停止决策要用），存在 ≠ 进输入。
    privileged_in = bool(card_mode) or int(num_dim) != 7
    if privileged_in:
        raise SystemExit('特权 nav_state 进了模型输入：card_mode=%s numeric_dim=%d'
                         % (card_mode, num_dim))
    return dict(n_samples=len(samples), n_path=n_path, n_guide=n_guide,
                wp_abs_max=float(wp_max), numeric_dim=int(num_dim),
                card_version=2,
                # 以下五项都是**量出来的**，不是写死的
                mode_in_input=bool(card_mode),
                astar_in_input=bool(card_guide),
                task_card_in_input=bool(card_task),
                future_wp_in_input=bool(wp_max > 1e-9),
                privileged_nav_state_in_input=bool(privileged_in),
                forbidden_tags_absent=not (card_mode or card_guide or card_task),
                forbidden_tags_checked=list(FORBIDDEN_CARD_TAGS),
                mode_field_present_but_not_input=int(n_mode_field),
                privileged_state_rule='card 无 [mode] 且 numeric_dim==7',
                asserted_not_returned=['path', 'guide', 'wp_nonzero',
                                       'card_forbidden_tags',
                                       'privileged_nav_state'])


def by_class_mse(pred, act, mask, cls) -> dict:
    """逐类 12 步 masked mse。**缺席的类别不出现在结果里**（不伪造 0）。

    分母口径与主指标一致：mask 和（sum over steps），误差是 vx/vz 两通道的平方和。
    """
    out = {}
    for c in sorted(set(cls.tolist())):
        sel = cls == c
        out[c] = S2.mse_masked(pred[sel], act[sel], mask[sel], ch=2)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset',
                    default=r'G:\vrc_recording\vrc_model\dataset\m0_policy_448_v6peak')
    ap.add_argument('--hidden-cache',
                    default=r'.venv_xpu\cache\hidden_m0_policy_448_v6peak_full')
    ap.add_argument('--model',
                    default=r'G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3')
    ap.add_argument('--out', default=r'.venv_xpu\runs\s3_free_explore_adprime')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--patience', type=int, default=2)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-2)
    ap.add_argument('--stop-hidden', type=int, default=64)
    ap.add_argument('--stop-weight', type=float, default=1.0)
    a = ap.parse_args(argv)

    dataset = Path(a.dataset)
    out = Path(a.out)
    (out / 'weights').mkdir(parents=True, exist_ok=True)

    # ---------------- 数据与口径 ----------------
    contract = check_dataset_contract(dataset)
    samples = T.build_index(dataset, None)
    samples = [s for s in samples
               if int(np.asarray(s['mask']).sum()) > 0 and s['act'].shape[0] >= K_STEPS]
    samples.sort(key=lambda s: (s['sid'], float(s['t'])))
    n = len(samples)
    world_map = load_world_map(dataset)
    worlds = np.array([world_map.get(s['sid'], s['sid']) for s in samples])
    cls = np.array([str(s['cls']) for s in samples])
    num = np.array([numeric7(s) for s in samples], dtype=np.float32)
    act = np.stack([np.asarray(s['act'])[:K_STEPS] for s in samples]).astype(np.float32)
    mask = np.stack([np.asarray(s['mask'])[:K_STEPS] for s in samples]).astype(np.float32)
    leak = assert_no_leak(samples, int(num.shape[1]))

    print('[data] n=%d worlds=%d sessions=%d cls=%s' %
          (n, len(set(worlds.tolist())), len({s['sid'] for s in samples}),
           {c: int((cls == c).sum()) for c in sorted(set(cls.tolist()))}), flush=True)
    kept = (contract.get('totals') or {}).get('kept')
    print('[data] manifest kept=%s 未用=%s 口径=%s' %
          (kept, (int(kept) - n) if kept else None, contract['contract']), flush=True)

    hidden, hid_meta = load_hidden_full(Path(a.hidden_cache), samples)
    print('[hidden] %s %s hash=%s' % (hidden.shape, hid_meta['spec'], hid_meta['hash']),
          flush=True)
    if hidden.shape[0] != n:
        raise SystemExit('hidden 行数 %d != 样本数 %d' % (hidden.shape[0], n))

    folds = make_folds(worlds, a.folds, a.seed)
    print('[folds] %s' % json.dumps(folds, ensure_ascii=False), flush=True)

    # ridge 基线用的视觉 token 缓存的标识（若还没跑 ridge，就留 None 并在 README 里说明）
    _vision_keys, _vision_ident = None, None
    for _p in sorted((Path('.venv_xpu') / 'cache').glob('vision_%s_*/index.json' % dataset.name)):
        try:
            _j = json.loads(_p.read_text(encoding='utf-8'))
        except Exception:  # noqa: BLE001
            continue
        _vision_keys = ((_j.get('payload') or {}).get('keys_sha256'))
        _vision_ident = _j.get('ident')
        break
    print('[vision-cache] ident=%s keys_sha256=%s'
          % (_vision_ident, (_vision_keys or '')[:16]), flush=True)

    ds_sha = contract['manifest_sha256']
    cfg = dict(
        task='S3 第一阶段 · 自由探索与视觉运动 · A″ 动作基线（冻结主干）',
        dataset=str(dataset), dataset_name=dataset.name,
        dataset_manifest_sha256=ds_sha,
        dataset_totals=contract.get('totals'), dataset_contract=contract['contract'],
        dataset_build_cmd=contract.get('build_cmd'),
        model=str(a.model),
        model_config_sha256=sha256_file(Path(a.model) / 'config.json'),
        model_weights_sha256=sha256_file(Path(a.model) / 'model.safetensors'),
        hidden_cache=hid_meta,
        hidden_spec=hid_meta.get('spec'),
        n_windows=int(n),
        arm=ARM_KEY, arm_label='A″',
        readout='last_mlp(1024->256+LayerNorm) -> ActionHead(use_hidden=False, extra=256+7)',
        backbone='frozen（视觉塔 + LM 全冻结；只训读出 + 动作头）',
        stop_head='diagnostic_only（不进安全结论；不落 stop_head.pt；不生成 deployment manifest）',
        stop_loss_note=('⚠️ stop_head 的 BCE 以 stop_weight 加进总 loss（train_readout_s2.py:364-368），'
                        '而 A″ 的 proj MLP 与 stop_head 共享输入 ⇒ 读出的特征被「动作 MSE + 停止 BCE」'
                        '联合塑形。主指标 mse12_raw 不计 stop 输出，但表征确实受过 stop 监督影响。'
                        '这一点不影响 stop_head「不可作安全能力」的定性，但必须写明。'),
        n_query_inert=True,
        n_query_note='q_dim/n_query 对 last_mlp 臂惰性，仅用于保持 cfg 键集合与 S2 一致',
        folds=int(a.folds), seed=int(a.seed),
        folds_definition='world names sorted -> seed-shuffled -> array_split',
        epochs=int(a.epochs), patience=int(a.patience), batch=int(a.batch),
        lr=float(a.lr), weight_decay=float(a.weight_decay),
        stop_hidden=int(a.stop_hidden), stop_weight=float(a.stop_weight),
        steps=K_STEPS, step_s=0.1, obs_hz=5.0, label_hz=10.0, omega_src_hz=30,
        omega_agg='interval_abs_peak',
        metric_primary='mse12_raw = masked mse over 12 steps x (vx,vz)',
        inner_holdout='训练折内留一个世界（sorted 第一个）用于早停与 stop 阈值；测试折从不参与',
        dtype_policy=DTYPE_POLICY, device='cpu（特征已缓存，训练在 CPU 上跑）',
        leak_gate=leak,
    )
    (out / 'args.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=1),
                                   encoding='utf-8')

    # ---------------- 输入口径 manifest ----------------
    schema = {
        'version': 1, 'card_version': 2, 'numeric_dim': 7,
        'numeric_fields': ['wp_dx', 'wp_dz', 'topo_past_prog', 'topo_past_lateral',
                           'topo_zero', 'body_vx', 'body_vz'],
        'numeric_note': 'wp 在 causal 模式下恒 0（非未来信息）；topo 三项 = policy_causal.causal_topo，'
                        '只依赖 t 之前的轨迹；body 是上一拍（t-0.2 s）本体速度',
        'card_tags': ['[wp]', '[topo]', '[self]'],
        'forbidden_tags_absent': ['[mode]', '[guide]', 'Path ahead', 'Task instruction'],
        'image': {'size': [448, 256], 'frames': 2, 'history_frame_s': 0.2,
                  'current': 't', 'history': 't-0.2s'},
        'readout': 'last_mlp', 'readout_dim': 256, 'use_hidden': False,
        'act_dim': 3, 'steps': 12, 'step_s': 0.1,
        'action_head_in_dim': 256 + 7, 'action_head_out_dim': 36,
        'stop_head': 'diagnostic_only',
        'backbone_frozen': True, 'readout_only': True,
        # 2026-11-08 二修（第二轮审计）：原来这五项是**字面量 False**，等于自己宣布自己干净。
        # 现在直接取 leak_gate 里**量出来**的值；privileged_nav_state 用「数值旁路维数==7 且 mode≠0
        # 的样本没有进入卡文本」来判定（两者任一不成立即为 True）。
        'mode_in_input': bool(leak['mode_in_input']),
        'astar_in_input': bool(leak['astar_in_input']),
        'task_card_in_input': bool(leak['task_card_in_input']),
        'future_wp_in_input': bool(leak['future_wp_in_input']),
        'privileged_nav_state_in_input': bool(leak['privileged_nav_state_in_input']),
        'leak_source': 'leak_gate（从 23,068 条样本实测，不是字面量）',
        'leak_gate_snapshot': leak,
    }
    (out / 'input_schema.json').write_text(
        json.dumps(schema, ensure_ascii=False, indent=1), encoding='utf-8')

    # ---------------- 逐折训练 ----------------
    per_fold, weights_hashes = [], {}
    t_start = time.time()
    for fi, test_worlds in enumerate(folds):
        te = np.where(np.isin(worlds, test_worlds))[0]
        tr_all = np.where(~np.isin(worlds, test_worlds))[0]
        assert not (set(worlds[te].tolist()) & set(worlds[tr_all].tolist())), '世界泄漏'
        hold = sorted(set(worlds[tr_all].tolist()))[0]
        inner = tr_all[np.where(worlds[tr_all] == hold)[0]]
        tr = np.setdiff1d(tr_all, inner)
        if len(te) == 0 or len(tr) == 0 or len(inner) == 0:
            raise SystemExit('折 %d 为空（train %d / inner %d / eval %d）'
                             % (fi, len(tr), len(inner), len(te)))

        mu, sd = num[tr].mean(0), num[tr].std(0) + 1e-8
        num_std = ((num - mu) / sd).astype(np.float32)

        sub = dict(fold=fi, worlds_test=list(test_worlds), seed=int(a.seed) + fi,
                   epochs=int(a.epochs), patience=int(a.patience), batch=int(a.batch),
                   lr=float(a.lr), weight_decay=float(a.weight_decay),
                   stop_hidden=int(a.stop_hidden), stop_weight=float(a.stop_weight),
                   # ⚠️ q_dim / n_query 对 last_mlp 臂**完全惰性**（只有 vision_query 臂才建
                   # VisionQueryReadout）。保留是为了让 cfg 与 S2 的键集合一致，不要误读成
                   # 「本轮用了 4-query 读出」——权重里没有任何 vision_query 参数。
                   q_dim=256, n_query=4, use_stop=True, num_dim=int(num.shape[1]))
        r = S2.train_one('last_mlp', hidden, num_std, act, mask, cls, tr, te, inner, sub)
        model = r['model']
        m = S2.evaluate(model, hidden, num_std, act, mask, cls, te, thresh=r['stop_thresh'])
        m.pop('_logit', None)
        pred, _ = S2.predict_all(model, hidden, num_std, te)
        by_cls = by_class_mse(pred, act[te], mask[te], cls[te])
        # 与 ridge 基线**同分母同子集**的补充读数：ridge 只在 mask 全 1 的窗口上拟合，
        # 所以再报一份「测试折里 mask 全 1 的子集」的 mse12，供跨方法横比时不混口径。
        _full_te = mask[te].sum(-1) == K_STEPS
        mse12_full_mask = (float(S2.mse_masked(pred[_full_te], act[te][_full_te],
                                               mask[te][_full_te], ch=2))
                           if int(_full_te.sum()) else None)
        params_proj = int(sum(p.numel() for p in model.proj.parameters()))

        wpath = out / 'weights' / ('a_dprime_fold%d.pt' % fi)
        torch.save({'state_dict': {k: v.detach().cpu() for k, v in
                                   model.state_dict().items()},
                    'fold': fi, 'arm': ARM_KEY, 'seed': sub['seed'],
                    'worlds_test': list(test_worlds),
                    'num_mu': mu.tolist(), 'num_sd': sd.tolist(),
                    'input_schema': 'input_schema.json',
                    'note': 'stop_head 仅随权重存档用于复算诊断，不是可部署安全能力'},
                   wpath)
        weights_hashes[wpath.name] = sha256_file(wpath)

        rec = dict(
            fold=fi, arm=ARM_KEY, arm_label='A″',
            worlds_test=list(test_worlds),
            worlds_train=sorted(set(worlds[tr_all].tolist())),
            inner_holdout_world=hold,
            n_train=int(len(tr)), n_inner=int(len(inner)), n_eval=int(len(te)),
            n_train_fold_full=int(len(tr_all)),
            eval_world_dist={w: int((worlds[te] == w).sum()) for w in test_worlds},
            train_world_dist={w: int((worlds[tr] == w).sum())
                              for w in sorted(set(worlds[tr].tolist()))},
            eval_class_dist={c: int((cls[te] == c).sum())
                             for c in sorted(set(cls[te].tolist()))},
            train_class_dist={c: int((cls[tr] == c).sum())
                              for c in sorted(set(cls[tr].tolist()))},
            seed=int(sub['seed']), params=int(r['params']),
            # 逐折重复登记 hash（审计要求「每折记录数据集 hash / 视觉缓存 hash」）：
            # 全局只在 summary.json 写一次不够，逐折写才算「每折都记录了」。
            dataset_manifest_sha256=ds_sha,
            hidden_cache_hash=hid_meta.get('hash'),
            hidden_cache_aggregate_sha256=hid_meta.get('aggregate_sha256'),
            # 视觉缓存（ridge 用）的键级 hash 也逐折登记；若该文件尚未生成则留 None。
            vision_cache_keys_sha256=_vision_keys,
            vision_cache_ident=_vision_ident,
            vision_cache_note='A″ 训练只用末位 hidden 缓存；视觉 token 缓存只服务 ridge 基线，'
                              '这里登记它的 ident 与 keys_sha256 以便逐折复核',
            params_proj_mlp=params_proj,
            params_action_head=int(sum(p.numel() for p in model.head.parameters())),
            params_stop_head=int(sum(p.numel() for p in model.stop.parameters())
                                 if model.stop is not None else 0),
            best_epoch=int(r['best_epoch']), inner_best_mse12=float(r['inner_best_mse12']),
            mse12_raw=float(m['mse12_raw']), by_class=by_cls,
            n_eval_full_mask=int(_full_te.sum()),
            mse12_raw_full_mask_subset=mse12_full_mask,
            mse12_raw_3ch=float(m['mse12_raw_3ch']),
            idle_mse12_raw=m['idle_mse12_raw'],
            stop_recall_raw=m['stop_recall_raw'],
            stop_diagnostic=dict(
                note='诊断：stop_head 阈值来自训练折内留出世界，不作为可部署安全能力',
                thresh=m.get('stop_thresh'), head=m.get('stop_head'),
                exec_mse12_not_a_capability=m.get('mse12_exec'),
                precision=m.get('stop_precision'),
                false_stop_rate=m.get('false_stop_rate')),
            leak_check=dict(no_world_overlap=True, test_worlds_not_in_train=True),
            weights=wpath.name,
            elapsed_s=round(time.time() - t_start, 1),
        )
        per_fold.append(rec)
        print('[fold %d] test=%s  mse12_raw=%.4f  idle=%.4f  ep=%d params=%d  (%.0fs)'
              % (fi, ','.join(test_worlds), rec['mse12_raw'],
                 rec['idle_mse12_raw'] or float('nan'), rec['best_epoch'],
                 rec['params'], rec['elapsed_s']), flush=True)

    # ---------------- 汇总 ----------------
    def ms(vals):
        vals = [v for v in vals if v is not None]
        return (dict(mean=float(np.mean(vals)), std=float(np.std(vals)),
                     folds=[float(v) for v in vals]) if vals else None)

    v = np.array([r['mse12_raw'] for r in per_fold])
    by_cls_all = {}
    for c in ('move', 'trans', 'idle'):
        by_cls_all[c] = ms([r['by_class'].get(c) for r in per_fold])

    summary = dict(
        task=cfg['task'], arm=ARM_KEY, arm_label='A″',
        dataset=cfg['dataset'], dataset_manifest_sha256=ds_sha,
        hidden_cache=hid_meta, n_windows=int(n),
        folds=int(a.folds), seed=int(a.seed),
        folds_definition=cfg['folds_definition'],
        metric_primary=cfg['metric_primary'],
        mse12_raw=dict(mean=float(v.mean()), std=float(v.std()),
                       folds=[float(x) for x in v], n_folds=len(v)),
        by_class=by_cls_all,
        mse12_raw_3ch=ms([r['mse12_raw_3ch'] for r in per_fold]),
        mse12_raw_full_mask_subset=ms([r['mse12_raw_full_mask_subset'] for r in per_fold]),
        mse12_raw_full_mask_subset_note=(
            '与 ridge 基线同子集口径（测试折里 mask 全 1 的窗口）；main=全 23,068 窗 masked'),
        params=int(per_fold[0]['params']),
        params_breakdown=dict(
            proj_mlp_1024x256=per_fold[0]['params_proj_mlp'],
            action_head=per_fold[0]['params_action_head'],
            stop_head_diagnostic_only=per_fold[0]['params_stop_head'],
            total=per_fold[0]['params']),
        params_note='A″ 读出 1024->256+LayerNorm = 262,912；动作头 in=263 out=36 = 9,504；'
                    'stop_head(64) 诊断项 16,961。主指标只由读出+动作头决定（272,416）。',
        best_epochs=[r['best_epoch'] for r in per_fold],
        worlds_test_folds=[r['worlds_test'] for r in per_fold],
        weights_sha256=weights_hashes,
        input_schema_sha256=sha256_file(out / 'input_schema.json'),
        args_sha256=sha256_file(out / 'args.json'),
        code_sha256=sha256_file(Path(__file__)),
        leak_gate=leak,
        stop_diagnostic=dict(
            note='stop_head 只作诊断，本轮不得写成任何停止/安全能力；'
                 '未生成 stop_head.pt，未生成 deployment manifest',
            per_fold_thresh=[r['stop_diagnostic']['thresh'] for r in per_fold],
            stop_recall_raw=ms([r['stop_recall_raw'] for r in per_fold])),
        caveats=[
            '主干与视觉塔全冻结；这是读出容量基线，不是端到端 VLA 能力',
            'ridge 基线只在 mask 全 1 的窗口上拟合（22,993 窗），本脚本用 masked loss '
            '覆盖全部 23,068 窗；两者分母不同，横比时以本表 12 步口径为准',
            '10 个世界各自留出一次；不能外推到录制分布之外的新世界',
            'stop_head 是诊断项，不构成可部署安全能力；本轮不做真机闭环',
            '视觉反事实诊断是表征/动作敏感性证据，不等于「模型理解场景」',
        ],
        elapsed_s=round(time.time() - t_start, 1),
    )
    (out / 'per_fold.json').write_text(
        json.dumps(per_fold, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'weights' / 'sha256.json').write_text(
        json.dumps(weights_hashes, ensure_ascii=False, indent=1), encoding='utf-8')

    print()
    print('  A″ mse12_raw = %.4f ± %.4f  (12 步 x vx/vz)' % (v.mean(), v.std()))
    for c in ('move', 'trans', 'idle'):
        if by_cls_all[c]:
            print('    %-6s %.4f ± %.4f' % (c, by_cls_all[c]['mean'],
                                            by_cls_all[c]['std']))
    print('  params = %d  best_epochs = %s' % (per_fold[0]['params'],
                                               [r['best_epoch'] for r in per_fold]))
    print('[done] %s' % (out / 'summary.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())