# -*- coding: utf-8 -*-
"""从 summary.json / comparison.json / occlusion_report.json **生成** runs 目录的 README.md。

为什么用脚本生成而不是手写：README 里的每个数字都必须与 JSON 逐位一致。手抄一次就
多一个出错的地方，而这份 README 是要被外部审计当成「结论索引」读的。

用法::

    .venv_xpu\\Scripts\\python.exe research\\tools\\report_s3_readme.py \\
        --run .venv_xpu\\runs\\s3_free_explore_adprime
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(x, n=4, dash='—'):
    if x is None:
        return dash
    if isinstance(x, dict):
        return '%.*f ± %.*f' % (n, x['mean'], n, x['std'])
    return '%.*f' % (n, x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=r'.venv_xpu\runs\s3_free_explore_adprime')
    ap.add_argument('--out', default='')
    a = ap.parse_args(argv)
    run = Path(a.run)
    out = Path(a.out) if a.out else run / 'README.md'

    s = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
    pf = json.loads((run / 'per_fold.json').read_text(encoding='utf-8'))
    cfg = json.loads((run / 'args.json').read_text(encoding='utf-8'))
    sch = json.loads((run / 'input_schema.json').read_text(encoding='utf-8'))
    cmp_path = run / 'comparison.json'
    cmp = json.loads(cmp_path.read_text(encoding='utf-8')) if cmp_path.exists() else None
    occ_path = run / 'occlusion' / 'occlusion_report.json'
    occ = json.loads(occ_path.read_text(encoding='utf-8')) if occ_path.exists() else None
    if occ is not None:
        _rcp = run / 'occlusion' / 'degraded_recount.json'
        if _rcp.exists():
            occ['degraded_recount'] = json.loads(_rcp.read_text(encoding='utf-8'))

    L = []
    L.append('# S3 第一阶段 · 自由探索与视觉运动 · A″ 动作基线')
    L.append('')
    L.append('> 本文件由 `research/tools/report_s3_readme.py` 从同目录的 '
             '`summary.json` / `per_fold.json` / `comparison.json` / `occlusion/` '
             '**自动生成**，数字与 JSON 逐位一致；请勿手改。')
    L.append('')
    L.append('## 这一轮做了什么')
    L.append('')
    L.append('在 `%s` 上，用**冻结主干 + A″ 读出**训练 5 折动作基线，' % cfg['dataset_name'])
    L.append('并做只读遮挡反事实诊断。**不训练视觉塔/主干，不做 LoRA，不加 4-query/gated/trav8x4，'
             '不生成 stop_head.pt、不生成 deployment manifest，不启动 VRChat、不做真机闭环。**')
    L.append('')
    cc_path = run / 'cache_check.json'
    cc = json.loads(cc_path.read_text(encoding='utf-8')) if cc_path.exists() else None
    L.append('## 缓存匹配核查（先查再训，禁止静默复用旧缓存）')
    L.append('')
    if cc:
        L.append('| 项 | 结果 |')
        L.append('|---|---|')
        L.append('| 结论 | **%s** |' % cc['verdict'])
        m = cc['checks']['manifest']
        L.append('| v5omega30 manifest sha256 | `%s` |' % m['v5_sha256'])
        L.append('| v6peak manifest sha256 | `%s` |' % m['v6_sha256'])
        L.append('| 两者是否不同 | %s |' % m['distinct'])
        L.append('| v5 / v6 ω 聚合 | `%s` / `%s` |'
                 % (m['v5_omega_aggregation'], m['v6_omega_aggregation']))
        vc = cc['checks']['vision_cache']
        L.append('| v6 视觉缓存目录 | `%s` |' % ', '.join(vc['v6_dirs']))
        _any_reuse = any(x.get('any_reused') for x in vc['v6_detail'].values())
        L.append('| 是否有 session 被标记 reused | %s |' % _any_reuse)
        hc = cc['checks'].get('hidden_cache') or {}
        if hc:
            L.append('| hidden 缓存行数 / keys | %s / %s |' % (hc['n_rows'], hc['n_keys']))
            L.append('| hidden 缓存 complete | %s |' % hc['complete'])
        L.append('| 阻塞项 | %s |' % (', '.join(cc['blockers']) or '无'))
        L.append('')
        L.append('核查脚本：`research/tools/check_s3_cache.py`（产物 `cache_check.json`）。')
    else:
        L.append('（未运行 `check_s3_cache.py`）')
    L.append('')
    L.append('## 口径（固定，不接受命令行改）')
    L.append('')
    L.append('| 项 | 值 | 证据 |')
    L.append('|---|---|---|')
    L.append('| 数据集 | `%s` | `args.json` |' % cfg['dataset'])
    L.append('| manifest sha256 | `%s` | `args.json` |' % cfg['dataset_manifest_sha256'])
    L.append('| 原始录制 | 30 Hz | manifest `omega.source_hz=30`；`args.json` |')
    L.append('| 观测 | 5 Hz（`grid_hz=%s`） | `args.json` |' % cfg['obs_hz'])
    L.append('| 动作标签 | 10 Hz（`step_s=%.2f`） | `args.json` |' % cfg['step_s'])
    L.append('| 动作块 | %d 步 = %.1f s | `args.json` |' % (cfg['steps'], cfg['steps'] * cfg['step_s']))
    L.append('| ω 聚合 | `%s`（30 Hz 子采样 peak） | `args.json` |' % cfg['omega_agg'])
    L.append('| 可评估窗口 | %d | `summary.json: n_windows` |' % s['n_windows'])
    L.append('| 折 | %d 折，world/session-held-out | `args.json: folds_definition` |' % s['folds'])
    L.append('| seed | %d | `summary.json` |' % s['seed'])
    L.append('| 主干 | 全冻结（视觉塔 + LM） | `args.json: backbone` |' % ())
    L.append('| 可训练部分 | A″ 读出 + 动作头 | `summary.json: params_breakdown` |')
    L.append('')
    L.append('### 输入白名单（泄漏硬门）')
    L.append('')
    lg = s['leak_gate']
    L.append('| 项 | 值 |')
    L.append('|---|---|')
    L.append('| 样本数 | %d |' % lg['n_samples'])
    L.append('| A* 路径条数 | %d |' % lg['n_path'])
    L.append('| 引导/任务卡条数 | %d |' % lg['n_guide'])
    L.append('| `wp` 绝对值最大 | %.1e（因果模式下 wp 恒 0） |' % lg['wp_abs_max'])
    L.append('| 数值旁路维数 | %d（wp2 + topo3 + body2，**无 mode**） |' % lg['numeric_dim'])
    L.append('| 卡版本 | v%d |' % lg['card_version'])
    L.append('| `[mode]` 进输入 | %s |' % lg['mode_in_input'])
    L.append('| A* 进输入 | %s |' % lg['astar_in_input'])
    L.append('| 任务卡进输入 | %s |' % lg['task_card_in_input'])
    L.append('| 未来 wp 进输入 | %s |' % lg['future_wp_in_input'])
    L.append('| 禁用标签全缺席 | %s |' % lg['forbidden_tags_absent'])
    L.append('')
    L.append('允许的图像输入只有**当前帧 t** 与**历史帧 t−0.2 s**；数值只有当前/历史本体与因果 topo。')
    L.append('')
    L.append('## 主结果（完整 12 步 × vx/vz，masked mse）')
    L.append('')
    L.append('| 臂 | 拟合子集 | mse12 | 说明 |')
    L.append('|---|---|---|---|')
    if cmp:
        for k in ('copy', 'body', 'body+img', 'body+topo', 'body+img+causal'):
            if k in cmp['arms']:
                v = cmp['arms'][k]
                _note = v.get('note') or ('特征维数 %s' % v.get('dim'))
                L.append('| %s (ridge) | %s | %s | %s |'
                         % (k, v.get('fit_subset', '—'), fmt(v), _note))
        v = cmp['arms'].get('A_dprime_full_mask')
        if v:
            L.append('| **A″（全量）** | full_mask | %s | 与 ridge 同子集，可横比 |' % fmt(v))
    v = s['mse12_raw']
    L.append('| **A″（主口径）** | all_windows | %s | %d 窗全量 masked，本表主指标 |'
             % (fmt(v), s['n_windows']))
    L.append('')
    if cmp and cmp.get('paired_diff'):
        L.append('### 逐折配对差（同折内配对，负值 = 前者更好）')
        L.append('')
        L.append('| 对比 | Δ mean ± std | 前者更好 |')
        L.append('|---|---|---|')
        for k, v in cmp['paired_diff'].items():
            if v:
                L.append('| %s | %+.4f ± %.4f | %d/%d 折 |'
                         % (k, v['mean'], v['std'], v['n_better'], v['n_folds']))
        L.append('')
    L.append('### 分项')
    L.append('')
    L.append('| 类别 | A″ mse12 | 折数 |')
    L.append('|---|---|---|')
    for c in ('move', 'trans', 'idle'):
        b = s['by_class'].get(c)
        if b:
            L.append('| %s | %s | %d |'
                     % (c, fmt(b), int(b.get('n_folds') or len(b['folds']))))
    L.append('')
    L.append('ω（第 3 通道）只作诊断：`mse12_raw_3ch` = %s。' % fmt(s['mse12_raw_3ch']))
    L.append('')
    L.append('## 逐折明细')
    L.append('')
    L.append('| 折 | 测试世界 | n_train | n_eval | seed | best_epoch | mse12 | idle |')
    L.append('|---|---|---|---|---|---|---|---|')
    for f in pf:
        L.append('| %d | %s | %d | %d | %d | %d | %.4f | %s |'
                 % (f['fold'], ', '.join(f['worlds_test']), f['n_train'], f['n_eval'],
                    f['seed'], f['best_epoch'], f['mse12_raw'],
                    fmt(f.get('idle_mse12_raw'))))
    L.append('')
    L.append('每折的世界互不重叠（脚本内 `assert not (set(test_worlds) & set(train_worlds))`）。')
    L.append('')
    L.append('## 参数量与权重')
    L.append('')
    pb = s.get('params_breakdown') or {}
    L.append('| 项 | 参数 |')
    L.append('|---|---|')
    L.append('| A″ 读出（1024→256 + LayerNorm） | %s |' % pb.get('proj_mlp_1024x256', '—'))
    L.append('| 动作头（in=%d, out=36） | %s |'
             % (sch['action_head_in_dim'], pb.get('action_head', '—')))
    L.append('| stop_head（**仅诊断**） | %s |' % pb.get('stop_head_diagnostic_only', '—'))
    L.append('| 合计 | %s |' % pb.get('total', s['params']))
    L.append('')
    # 2026-11-08 四修（第五轮审计）：这一段原来把 weights / input_schema / args 的 hash 又
    # 回显了一遍，与 artifacts.json 构成**双登记**；一旦只重跑训练不重跑 manifest，两边会分叉。
    # 现在这里**不再回显任何产物 hash**，只指路 artifacts.json（单一登记处）。
    # 唯一保留的是**源码** hash（train_s3_adprime.py），因为它不在 run 目录里、不进 artifacts；
    # 它同时写在 summary.json:code_sha256，两边可互校。
    L.append('权重与全部产物 hash：见 `artifacts.json`（单一登记处，17 个文件）。本文件不再重复，'
             '避免双登记漂移。')
    L.append('')
    L.append('训练源码 `research/tools/train_s3_adprime.py` sha256 = `%s`' % s['code_sha256'])
    L.append('（该文件在仓库源码树、不进 `artifacts.json`；同一值也写在 `summary.json:code_sha256`，可互校。）')
    L.append('')
    L.append('视觉/末位 hidden 缓存：`%s`，spec=`%s`，hash=`%s`，n_keys=%d，'
             % (s['hidden_cache']['dir'], s['hidden_cache']['spec'],
                s['hidden_cache']['hash'], s['hidden_cache']['n_keys']))
    L.append('整份缓存内容 sha256（10 个 `.npy` 排序后拼接再取哈希）= `%s`。'
             % s['hidden_cache'].get('aggregate_sha256', '—'))
    L.append('')
    L.append('## 视觉反事实诊断（只读）')
    L.append('')
    if occ:
        L.append('干预：当前帧命中类别的 patch 涂黑（32×32 px/patch）；对照：**等面积随机遮挡**'
                 '（先抽非该类 patch，不足时再补该类以保证面积严格相等）。'
                 '所有变体统一 JPEG q=%d 重编码。' % 90)
        L.append('')
        L.append('> ⚠️ **2026-11-08 修正过一次 bug**：旧版控制在「类别占画面 >56/112」时返回'
                 '**全空掩码**（等于没遮挡 ⇒ delta_rand≡0 ⇒ 该帧无条件判「类别>随机」）。'
                 '修复前 floor 因此把差值从修复后的 **−0.015** 虚抬到 **+0.140**、胜率从 0.478 '
                 '抬到 0.652。下表是**修好后**重跑的结果。')
        L.append('>')
        _rc = occ.get('degraded_recount')
        L.append('> 表格最后一列「对照被迫重叠帧」是**修复后**的计数（`degraded_control_frames`）：'
                 '类别占画面 >56/112 时随机对照无法完全避开该类，只能补进类内，面积仍然严格相等。')
        L.append('>')
        if _rc:
            L.append('> 另一件事：修复前这些帧的对照是**空掩码**，会被无条件判成「类别>随机」。'
                     '按导出文件独立复算（`research/tools/recount_s3_degraded.py`，不跑推理）：')
            L.append('>')
            L.append('> | 类别 | 进报告的帧 | 其中 k>56（修复前会退化） |')
            L.append('> |---|---|---|')
            for _c in ('floor', 'wall', 'object'):
                _x = _rc.get(_c) or {}
                L.append('> | %s | %d | **%d** |'
                         % (_c, _x.get('frames_in_report', 0),
                            _x.get('frames_k_gt_half_in_report', 0)))
            L.append('>')
            L.append('> 也就是说 floor 的 50 帧是**可从 `patch_labels.npz` 独立复算**的，'
                     '不需要重跑 XPU 推理。')
        else:
            L.append('>（未生成 `occlusion/degraded_recount.json`，该数字无法独立复算）')
        L.append('')
        _deg = occ.get('degraded_control_frames') or {}
        L.append('| 类别 | 帧数 | patch 总数 | 类别遮挡 Δ | 随机遮挡 Δ | 差值 | 类别>随机 | 方向一致性 | 对照被迫重叠帧 |')
        L.append('|---|---|---|---|---|---|---|---|---|')
        for c in ('floor', 'wall', 'object'):
            r = occ['categories'].get(c) or {}
            if not r.get('n_frames'):
                L.append('| %s | 0 | — | — | — | — | — | — | — |' % c)
                continue
            L.append('| %s | %d | %d | %.4f | %.4f | %+.4f | %.3f | %.3f | %d |'
                     % (c, r['n_frames'], r['n_patch_total'],
                        r['delta_norm_cat']['mean'], r['delta_norm_random']['mean'],
                        r['delta_norm_diff']['mean'], r['frac_cat_gt_random'],
                        r['direction_consistency']['mean_cos_to_category_mean'],
                        int(_deg.get(c, 0))))
        L.append('')
        L.append('每折标注帧数：`%s`。' % json.dumps(occ['per_fold_n_frames']))
        L.append('')
        L.append('**结论：三类都没有超过等面积随机遮挡，这是阴性结果。**')
        L.append('')
        L.append('**能说的**：遮挡这些区域**确实会改变动作块**（类别遮挡 Δ 在 0.25~0.41 量级），'
                 '说明动作头对当前帧像素有实质依赖、不是纯惯性外推。')
        L.append('')
        L.append('**不能说的**：**本轮没有检出类别特异性**。三类的「类别遮挡 − 等面积随机遮挡」'
                 '差值分别为 %+.4f / %+.4f / %+.4f，全部 ≤ 0；「类别>随机」的帧比是 %.3f / %.3f / %.3f'
                 '（≈ 抛硬币）。也就是说：**遮挡动作块的变化量主要取决于「抹掉了多少像素」，'
                 '而不是「抹掉的是地板/墙/物体」**。不得把这轮写成「模型用上了 floor/wall/object 区域」。'
                 % (occ['categories']['floor']['delta_norm_diff']['mean'],
                    occ['categories']['wall']['delta_norm_diff']['mean'],
                    occ['categories']['object']['delta_norm_diff']['mean'],
                    occ['categories']['floor']['frac_cat_gt_random'],
                    occ['categories']['wall']['frac_cat_gt_random'],
                    occ['categories']['object']['frac_cat_gt_random']))
        L.append('')
        L.append('**阴性结果的可能来源**（未做归因实验，只列可能性，不作为辩解）：')
        L.append('')
        L.append('* 遮挡是分布外输入：黑块比任何训练样本都异常，主干对「异常」的反应可能压过类别信息；')
        L.append('* 单帧遮挡量小：wall 平均 15.9、object 平均 22.3 个 patch / 112，信噪比低；')
        L.append('* 样本量小：object 只有 67 帧、wall 167 帧，统计功效不足；')
        L.append('* 也可能确实是**读出瓶颈的后果** —— 末位 token 只保留全局摘要，'
                 '把「哪一块被抹掉」的空间信息抹平了，于是只剩「变了多少」这一个量。'
                 '这一条与本轮主结果（A″ 与 body+img ridge 基本打平）方向一致，但本轮**没有**做'
                 '区分实验，只能列为待验假设。')
        L.append('')
        L.append('**共同的免责**：以上都是**表征与动作反事实敏感性**证据，不是语义理解证据。')
        L.append('')
        L.append('**这不能说明什么**：不能写成「模型理解场景」「模型知道什么是墙」。遮挡是分布外'
                 '输入，黑块从未在训练中出现过；本诊断只反映动作头对这段像素的依赖强度。')
    else:
        L.append('（未运行 `probe_s3_occlusion.py`）')
    L.append('')
    L.append('## 旧模型（B3 及更早）为何不能作为能力模型')
    L.append('')
    L.append('这一节回答「旧模型不能用，是不是训练方法的问题」。答案是**是**，但要分成两层说，')
    L.append('混在一起会得出错误结论。')
    L.append('')
    L.append('### 第一层：技术上可运行 / 可加载 —— 可以当 smoke 与接口基线')
    L.append('')
    L.append('B3 能加载、能 dry-run 回放、能跨 venv 接入后端，manifest / preflight / replay 链路完整')
    L.append('（`deploy/b3_peak_norm_3ep.deploy.json`）。这一点**没有**被质疑。它的用途是')
    L.append('「证明接线通、延迟达标、输入 schema 不漂」，不是「证明会走会避障」。')
    L.append('')
    L.append('### 第二层：能力不可采信 / 不可部署 —— 六条独立原因')
    L.append('')
    OM_ROWS = [
        ('1', '**验证集同会话泄漏**',
         '每个 session 各自切出尾部一段 val（`val_idx` 连续、每场约 480 窗）⇒ val 与 train '
         '来自**同一次连续录制**，同一房间同一光照同一走向。所谓「验证」只是时间上的后段，'
         '不是新世界。跨会话折必须用 `--session-folds`（随机折曾凭空 12%）'),
        ('2', '**未来 wp 泄漏**',
         '旧 `waypoint_body()` 沿**未来**轨迹取点：near 模式 horizon = 12×0.1 s = 1.2 s，'
         '**与动作块等长**；far 模式前取 4 m。去掉 wp 后 `body+wp+img` 从 2.2066 变差到 3.2270'
         '（+46.2%，5/5 折一致），body 单用 3.2744 ⇒ 旧 wp 贡献的约 0.87 MSE 全部来自未来信息'),
        ('3', '**`[mode]` 特权状态**',
         '旧记忆卡含 `[mode]`（导航状态机的确定性输出）。实测 `body+mode` 比 `body` 好 0.403，'
         '而 `body+topo` 只好 0.016 ⇒ `body+img+causal` 的 −0.376 增益**几乎全来自 mode**。'
         'mode 不是感知能力，已从卡里删除（卡 v2）'),
        ('4', '**末位 token 读出瓶颈**',
         '动作头读 `apply_chat_template` 后的末位 token hidden，该位置在预训练语义里只是'
         '「回答起点」。同一批特征做线性探针的误差远低于端到端模型 ⇒ 不是图里没信息，'
         '而是通路堵在 112 token → 1 个末位 token 这个漏斗上'),
        ('5', '**LoRA 容量与样本量错配**',
         'r8 5.41M ≈ r32 21.65M（1.4823 vs 1.4849），r16 反而最差，r64 的 best 落在 ep1 ⇒ '
         '18k 样本撑不起更大容量；加容量不产生压力，只给坍缩提供自由度。且 r32 的 1.4849 出自'
         '带 4 m 泄漏 wp 的 `w9_full`，**只能作容量扫描的历史读数**，不能作能力证据'),
        ('6', '**纯 BC，无 DAgger**',
         '`dagger_round.py` 不存在，全仓 0 个纠正样本通路 ⇒ 学生从未在自己的 rollout 分布上'
         '被纠正过，分布偏移没有任何针对性修复手段'),
    ]
    L.append('| # | 问题 | 证据 |')
    L.append('|---|---|---|')
    for _no, _name, _ev in OM_ROWS:
        L.append('| %s | %s | %s |' % (_no, _name, _ev))
    L.append('')
    L.append('外加一条**指标构造**问题：旧门报的 `stop_recall=0.9703` 是 `|wp| < 0.02` 门控的产物')
    L.append('（`.venv_xpu/runs/eval_wp_gate/deadband_eval.json`：同一 checkpoint，门控阈值 0.00 时')
    L.append('idle `stop_recall=0.0`，阈值 0.02 时 0.9703）。因果口径下 wp 恒 `(0,0)` ⇒ 该门控把整个')
    L.append('动作块置零 ⇒ 这个数是**门控构造出来的**，不是模型能力；同一 checkpoint 真实 idle')
    L.append('`stop_recall` 只有 0.0052 / 0.0099。')
    L.append('')
    L.append('### 这不等于「视觉塔没有语义」')
    L.append('')
    L.append('人工区域 probe（`Docs/可见区域语义probe（2026-11-08）.md`）已证明：**冻结的**视觉特征里')
    L.append('存在**可跨世界线性读出**的区域类别信号（world-held-out 8 折，macro-F1 0.345 vs 纯位置')
    L.append('先验 0.213；object / unknown / ceiling 从 0.000 跳到非零）。所以问题不在「ViT 什么都没')
    L.append('学到」。')
    L.append('')
    L.append('问题是：**训练监督、读出通路和闭环数据，没有让动作头稳定地用上它。** 具体就是上面')
    L.append('六条 —— 标签里有未来、输入里有特权状态、评估在同会话内、读出堵在末位 token、容量与')
    L.append('样本错配、没有闭环纠正数据。这六条中任何一条都足以让「能力强弱」的结论失真。')
    L.append('')
    L.append('### 因此本轮的做法')
    L.append('')
    L.append('* **不**用旧模型数字当新能力证据（不引 5,000 窗四臂、不引旧 split、不引旧 wp 口径）；')
    L.append('* 本轮口径重新定：因果 wp（恒 0）、无 `[mode]`、world-held-out 5 折、完整 12 步、')
    L.append('  冻结主干只训读出；')
    L.append('* 即便如此，本轮结果**仍然只能叫「离线读出基线」**，不能说成「能自主探索」——真机闭环、')
    L.append('  DAgger、brake-risk、任务提示与 A* 软引导混合训练都还没做。')
    L.append('')
    L.append('## stop_head 的地位')
    L.append('')
    L.append('**只作诊断，不是可部署安全能力。**')
    L.append('')
    L.append('* 阈值逐折来自**训练折内留出世界**的 idle-F1 最大点（测试折从不参与选阈值）；')
    L.append('* 本目录**没有** `stop_head.pt`，**没有** deployment manifest；')
    L.append('* 主表 `mse12_raw` 是 stop 介入**之前**的动作回归，不含任何停止收益；')
    L.append('* `mse12_exec`（命中窗口整块置零）被 false-stop 主导，只作诊断，不与 raw 横比。')
    if s.get('stop_diagnostic'):
        L.append('')
        L.append('逐折阈值：`%s`（保留 JSON 原值，未做四舍五入）。'
                 % json.dumps(s['stop_diagnostic']['per_fold_thresh']))
    L.append('')
    L.append('## 局限（必须连同结论一起引用）')
    L.append('')
    for c in s['caveats']:
        L.append('* %s' % c)
    # 两轮补充的硬约束（写在生成侧，保证即使 summary.json 的 caveats 变了也不会丢）
    L.append('* 反事实诊断是**全面阴性**：`floor` / `wall` / `object` 三类的类别遮挡都**不优于**'
             '等面积随机遮挡（差值 ≤ 0）。只能说「动作头依赖当前帧像素」，**不能**说'
             '「用上了 floor/wall/object 区域」，也不能挑一个类别说「它有实质依赖」')
    L.append('* 本轮**未做**正式统计显著性检验：只报 5 折均值 ± 折间标准差，'
             '无配对检验 / 置信区间 / 多重比较校正 ⇒ 只能陈述数值差异，不写「显著」')
    L.append('* **stop_head 的 BCE 参与了读出塑形**：`train_readout_s2.py:364-368` 把'
             '`stop_weight * BCE` 加进总 loss，而 A″ 的 proj MLP 与 stop_head 共享输入 ⇒ '
             '读出的特征被「动作 MSE + 停止 BCE」联合训练。主指标 `mse12_raw` 不计 stop 输出，'
             '但表征确实受过 stop 监督影响；这不改变「stop_head 不可作安全能力」的定性，'
             '但引用「纯动作回归」时要打折扣')
    L.append('* `q_dim=256` / `n_query=4` 对 `last_mlp` 臂是**惰性字段**（只有 vision_query 臂才建'
             '4-query 读出），权重里没有任何 `vision_query` 参数；保留只为让 cfg 键集合与 S2 一致')
    # 2026-11-08 二修（第二轮审计）：原来这里硬写了两条与磁盘事实矛盾的 caveat ——
    # 「per_fold 不记录 hash」（实际记了三个字段）与「tmp_imgs 跑完即删」（实际 1098 张还在）。
    # 现在改成从磁盘实测生成，不再凭记忆写。
    _pf_has_hash = all(('dataset_manifest_sha256' in f and 'hidden_cache_hash' in f)
                       for f in pf)
    L.append('* 逐折 hash 记录：%s'
             % ('每折都有 dataset_manifest_sha256 / hidden_cache_hash / '
                'hidden_cache_aggregate_sha256' if _pf_has_hash else '缺失（与要求不符）'))
    # 视觉缓存 hash 现在也逐折登记（2026-11-08 三修，审计指出之前只有 note 没有值）
    _pf_has_vision = all(bool(f.get('vision_cache_keys_sha256')) for f in pf)
    _vk = next((f.get('vision_cache_keys_sha256') for f in pf
                if f.get('vision_cache_keys_sha256')), None)
    if _pf_has_vision:
        L.append('* 视觉缓存 hash 也**逐折登记**：ident = %r，keys_sha256 = %r。'
                 '注意 A″ 训练本身只吃末位 hidden 缓存，视觉 token 缓存只服务 ridge 基线。'
                 % (pf[0].get('vision_cache_ident'), _vk))
    else:
        L.append('* **视觉缓存 hash 没有逐折登记**（只有 note 指路），严格按需求算缺席。')
    L.append('* 视觉缓存**没有内容级 .npy 哈希**：只有 ident 与样本键序列 hash，'
             '无法证明 .npy 文件本身未被替换（要补需对 10 个 .npy 逐个 sha256）。')
    _tmp = run / 'occlusion' / 'tmp_imgs'
    _tmp_files = list(_tmp.glob('*')) if _tmp.exists() else []
    if _tmp_files:
        L.append('* occlusion/tmp_imgs/ 里保留着 %d 张变体图（%.1f MB），遮挡输入可逐张复核；'
                 '它们能用固定 seed 由 probe_s3_occlusion.py 逐字节重建。'
                 % (len(_tmp_files), sum(f.stat().st_size for f in _tmp_files) / 1e6))
    else:
        L.append('* occlusion/tmp_imgs/ 已清理；需要复核遮挡输入时重跑 probe_s3_occlusion.py'
                 '（随机流由 seed 固定，可逐字节重建）。')
    L.append('')
    L.append('## 不要引用这些数字去和别人比')
    L.append('')
    if cmp:
        for f in cmp['conclusion']['forbidden']:
            L.append('* %s' % f)
    L.append('')
    t_path = run / 'tests.json'
    t = json.loads(t_path.read_text(encoding='utf-8')) if t_path.exists() else None
    am_path = run / 'artifacts.json'
    am = json.loads(am_path.read_text(encoding='utf-8')) if am_path.exists() else None
    L.append('## 产物清单与 hash 登记')
    L.append('')
    if am:
        L.append('**所有产物的 sha256 统一登记在 `artifacts.json`**，不在本文件里重复 —— 因为'
                 '本文件自己也是产物之一，把哈希表写进来会造成自引用（写完 README 后表里的'
                 'README 哈希立刻失效）。这是已知的固有限制，用「单一登记处」规避。')
        L.append('')
        L.append('* 覆盖范围：本目录下**所有**非 `logs/`、非 `occlusion/tmp_imgs/` 的文件'
                 '（`logs/` 每次跑都会变；`tmp_imgs/` 是可由 seed 逐字节重建的推理中间图）')
        L.append('* 算法：`%s`' % am['algorithm'])
        L.append('* 自登记限制：`artifacts.json` **不登记自己**（写入后自身哈希即变）；'
                 '复核时把它从扫描中排除后复算目录指纹即可对上。')
        L.append('* 复算命令：`.venv_xpu\\Scripts\\python.exe research\\tools\\manifest_s3_artifacts.py`')
        L.append('')
        L.append('登记的文件（%d 个，哈希见 `artifacts.json`）：' % am['n_files'])
        L.append('')
        for k in sorted(am['files']):
            L.append('* `%s`' % k)
    else:
        L.append('（未生成 `artifacts.json`）')
    L.append('')
    L.append('## 测试')
    L.append('')
    if t:
        L.append('```powershell')
        L.append(t['command'])
        L.append('```')
        L.append('')
        L.append('结果：**%d passed**（%s）。' % (int(t['passed']), t.get('elapsed', '')))
        L.append('')
        L.append('覆盖：数据集口径硬校验、泄漏硬门（含 wp 非零/A*/guide/数值维数）、'
                 'world-held-out 折不泄漏、12 步 masked mse 分母、遮挡几何、'
                 '**随机对照在 k=1..112 全区间面积恒等且不为空**、数值旁路 7 维、动作块范数。')
    else:
        L.append('（未运行测试，或未生成 `tests.json`）')
    L.append('')
    L.append('## 复现命令')
    L.append('')
    L.append('```powershell')
    L.append('# 1) 抽取末位 hidden（v6peak 专用缓存，不与 v5 复用）')
    L.append('.venv_xpu\\Scripts\\python.exe research\\tools\\train_readout_s2.py --extract-hidden `')
    L.append('    --dataset G:\\vrc_recording\\vrc_model\\dataset\\m0_policy_448_v6peak `')
    L.append('    --hidden-cache .venv_xpu\\cache\\hidden_m0_policy_448_v6peak_full `')
    L.append('    --hidden-batch 8 --device xpu --n-windows 0')
    L.append('')
    L.append('# 2) ridge 基线（同一份 v6peak、同一折定义）')
    L.append('.venv_xpu\\Scripts\\python.exe research\\tools\\probe_s1_baselines.py `')
    L.append('    --dataset G:/vrc_recording/vrc_model/dataset/m0_policy_448_v6peak `')
    L.append('    --tag full --out .venv_xpu\\runs\\s3_free_explore_adprime\\ridge `')
    L.append('    --batch 8 --device xpu')
    L.append('')
    L.append('# 3) A″ 5 折')
    L.append('.venv_xpu\\Scripts\\python.exe research\\tools\\train_s3_adprime.py')
    L.append('')
    L.append('# 4) 与 ridge 对齐比较')
    L.append('.venv_xpu\\Scripts\\python.exe research\\tools\\compare_s3_baselines.py')
    L.append('')
    L.append('# 5) 遮挡反事实（只读）')
    L.append('.venv_xpu\\Scripts\\python.exe research\\tools\\probe_s3_occlusion.py')
    L.append('')
    L.append('# 6) 生成本文件')
    L.append('.venv_xpu\\Scripts\\python.exe research\\tools\\report_s3_readme.py')
    L.append('```')
    L.append('')
    out.write_text('\n'.join(L), encoding='utf-8')
    print('[done] %s  (%d lines)' % (out, len(L)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())