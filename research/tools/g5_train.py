# -*- coding: utf-8 -*-
r"""G5 SFT 训练器（2026-12-10）。

复用 sft_train.py 已验证的 XPU 经验，但数据与损失走 g5_protocol（原生协议）：
  * compile_delta：DeltaNet 的 cumsum 换 ATen、BMM 强制 ATEN 后端，绕 Triton scratch 上限；
  * vision_cache：ViT 前向结果按图 hash 缓存到磁盘；
  * sparse_lm_head：只对有效监督位置算 logits（序列 2300 token、label 仅 41 token）；
  * set_per_process_memory_fraction：A770 15.56GB，0.9 给训练留够余量。

与 sft_train 的关键差异（都是为了修 G4 的坑）：
  1. 完整持久化续训：adapter + optimizer.pt(AdamW m/v) + scheduler.pt + train_state.json
     （epoch + NNG 状态）。G4 只存 adapter，每 epoch 重启进程后 AdamW 状态归零、
     lr 恒 1e-4 无 warmup，是 G2/G4 无法单变量对比的根源。
  2. 每 epoch 重排 + 重抽 dropout/mirror：靠 epoch 派生 RNG，不再出现同一批 14% 每轮都丢。
  3. 镜像增强：--mirror-prob 0.5，走 g5_protocol.mirror_sample。
  4. VQA 混训：--vqa-jsonl，纯视觉问答样本只监督自然语言，没有动作空间。

用法::

    .venv_xpu\Scripts\python.exe research\tools\g5_train.py --out .venv_xpu\runs\g5_smoke \
        --samples 4 --epochs 2
    .venv_xpu\Scripts\python.exe research\tools\g5_train.py --out .venv_xpu\runs\g5_smoke \
        --samples 4 --epochs 3 --resume
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import g5_protocol as G5                                    # noqa: E402
from gpu_accel import default_device, gpu_api               # noqa: E402

DS = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2")
DEFAULT_MODEL = r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=str(ROOT / ".venv_xpu" / "runs" / "g5"))
    ap.add_argument("--dataset", default=str(DS))
    ap.add_argument("--train-jsonl", default="",
                    help="从 build_g5_dataset.py 产出的 g5_train.jsonl 读样本；"
                         "此时忽略 --dataset/--samples，历史已在 jsonl 里")
    ap.add_argument("--sessions", default="", help="逗号分隔；空=全部")
    ap.add_argument("--samples", type=int, default=0, help=">0 时只取前 N 条（冒烟用）")
    ap.add_argument("--vqa-samples", type=int, default=0,
                    help=">0 时 VQA 也只取前 N 条（冒烟用）")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--total-epochs", type=int, default=0,
                    help="total epochs of the whole run for the LR schedule;                          default is --epochs; both resumed runs must match")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--n-history", type=int, default=5)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--mirror-prob", type=float, default=0.5)
    ap.add_argument("--zero-hist-prob", type=float, default=0.50,
                    help="按 epoch 派生哈希把动作样本改成真 0-history（只留单图），"
                         "斩断抄历史捷径，并让门 1A/2A/2B 处于训练分布内")
    ap.add_argument("--cont-zero-hist-prob", type=float, default=-1.0,
                    help="续转帧（hist[-1]与当前同向非零）的真 0-history 概率（<0 沿用 --zero-hist-prob）")
    ap.add_argument("--onset-zero-hist-prob", type=float, default=-1.0,
                    help="起转/换向帧（hist[-1]==0 或与当前异号）的真 0-history 概率（<0 沿用 --zero-hist-prob）")
    ap.add_argument("--vision-cache-dir", default="",
                    help="复用已有 ViT 特征缓存（如 g5_v1/vision_cache），省掉重算")
    ap.add_argument("--hist-whole-dropout", type=float, default=0.15)
    ap.add_argument("--hist-turn-dropout", type=float, default=0.25)
    ap.add_argument("--vqa-jsonl", default="")
    ap.add_argument("--x-weight", type=float, default=2.0)
    ap.add_argument("--x-tokens", type=int, default=1)
    ap.add_argument("--x-weight-nonzero-only", action="store_true",
                    help="仅对 X!=0 的样本加权 X 段，避免 X==0 的 '>' 前缀放大右转先验")
    ap.add_argument("--hist-len-choices", default="",
                    help="3+3 历史长度对齐采样：逗号分隔如 3,4,5（默认空=关闭，保持旧行为）")
    ap.add_argument("--think-weight", type=float, default=1.0,
                    help="<think>..</think> 区间监督 token 的 CE 权重（v7 传 0.45，防思考抢动作梯度）")
    ap.add_argument("--w-weight", type=float, default=1.0,
                    help="首个 `;` 之后 6 步按键区 token 的 CE 权重（v7 传 2.0，强化 W=0 与 1..5 占空比）")
    ap.add_argument("--corrupt-hist-mode", default="opposite",
                    choices=["opposite", "random"],
                    help="opposite=旧行为（5x 反向大转）；random=v7（每轮独立随机 X 与 W）")
    ap.add_argument("--corrupt-hist-prob", type=float, default=0.0,
                    help="在线反事实错误历史注入概率（v6 传 0.30）。仅作用于有真实历史、"
                         "非 VQA、非 keep_history、本步未走 0-history 的动作样本；"
                         "注入时把全部 hist_acts 换成相反方向大转（X==0 时按哈希 50:50）")
    ap.add_argument("--x-weight-normalize", dest="x_weight_normalize",
                    action="store_true", default=True,
                    help="X 段按字段总权重归一（正负 token 数不同也严格等权，修 v6 的 +55 右偏）")
    ap.add_argument("--no-x-weight-normalize", dest="x_weight_normalize",
                    action="store_false")
    ap.add_argument("--y-weight", type=float, default=1.0,
                    help="Mouse Y 段（首个空格/负号起 y_tokens 个 token）CE 权重，默认 1.0 不加权")
    ap.add_argument("--y-tokens", type=int, default=2)
    ap.add_argument("--y-weight-nonzero-only", action="store_true",
                    help="仅对 Y!=0 的样本加权 Y 段，避免大量 Y==0 挤占容量与放大 ' ' 前缀")
    ap.add_argument("--compile-delta", dest="compile_delta", action="store_true", default=None)
    ap.add_argument("--no-compile-delta", dest="compile_delta", action="store_false")
    ap.add_argument("--vision-cache", dest="vision_cache", action="store_true", default=True)
    ap.add_argument("--no-vision-cache", dest="vision_cache", action="store_false")
    ap.add_argument("--sparse-lm-head", dest="sparse_lm_head", action="store_true", default=True)
    ap.add_argument("--no-sparse-lm-head", dest="sparse_lm_head", action="store_false")
    ap.add_argument("--bucket", type=int, default=64,
                    help="序列长度按此粒度对齐，减少 shape 种类（0=不做）")
    ap.add_argument("--vqa-fixed-len", type=int, default=0,
                    help="VQA 样本单独用的固定长度（0=与 --fixed-len 同桶）。"
                         "VQA 只有 1 图 ~160 token，pad 到 1920 会白算 1700 token")
    ap.add_argument("--fixed-len", type=int, default=0,
                    help="把 batch 内序列 pad 到固定长度（0=按首批长度自动定）。"
                         "不加会因 shape 变化反复重编译（sft_train 实测每 shape ~200s）")
    ap.add_argument("--delta-checkpoints", type=int, default=9)
    ap.add_argument("--chunk-size", type=int, default=384)
    ap.add_argument("--compile-layers", dest="compile_layers",
                    action="store_true", default=None)
    ap.add_argument("--no-compile-layers", dest="compile_layers", action="store_false")
    ap.add_argument("--mem-frac", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--device", default=default_device())
    a = ap.parse_args(argv)
    a._gpu = gpu_api(a.device)            # torch.cuda / torch.xpu / None
    # 编译加速默认只在 CUDA 上关：那套 lowering 补丁是绕 Arc A770 的 Triton 限制写的，
    # 在 CUDA 上没有验证过，且 Windows 的 CUDA 轮子不带 Triton。想试就显式传 --compile-*。
    cuda = torch.device(a.device).type == "cuda"
    if a.compile_layers is None:
        a.compile_layers = not cuda
    if a.compile_delta is None:
        a.compile_delta = a._gpu is not None and not cuda
    return a


def read_jsonl(p):
    rows = []
    with Path(p).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_samples_from_jsonl(path, limit=0):
    """从 build_g5_dataset.py 的 g5_train.jsonl 读样本（历史已内联）。"""
    p = Path(path)
    if not p.exists():
        raise SystemExit("--train-jsonl 不存在: %s" % p)
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if limit and len(rows) > limit:
        idx = np.linspace(0, len(rows) - 1, limit).round().astype(int)
        rows = [rows[int(i)] for i in idx]
    print("[data] %d samples <- %s" % (len(rows), p.name), flush=True)
    return rows


def load_samples(a):
    """从数据集索引出样本列表。"""
    ds = Path(a.dataset)
    sessions = [s for s in a.sessions.split(",") if s] or None
    sids = [p.name for p in sorted(ds.iterdir())
            if p.is_dir() and (p / "policy_obs.jsonl").exists()]
    if sessions:
        sids = [s for s in sids if s in set(sessions)]

    out = []
    for sid in sids:
        obs = read_jsonl(ds / sid / "policy_obs.jsonl")
        lab = read_jsonl(ds / sid / "policy_labels.jsonl")
        for o, r in zip(obs, lab):
            if r.get("cls") == "none":
                continue
            act = np.asarray(r["act"], np.float64)
            mask = np.asarray(r["mask"], np.float64)
            if mask.sum() <= 0:
                continue
            img = ds / sid / o["img_L"]
            if not img.exists():
                continue
            out.append(dict(sid=sid, t=float(o["t"]), img=str(img),
                            act=act, mask=mask, i=int(o["i"])))
    if a.samples and len(out) > a.samples:
        idx = np.linspace(0, len(out) - 1, a.samples).round().astype(int)
        out = [out[int(i)] for i in idx]
    return out


def build_hist(rows_by_sid, n_history):
    """给每条样本挂前 n_history 帧的图与原生动作串。"""
    for _sid, rows in rows_by_sid.items():
        rows.sort(key=lambda r: r["t"])
        for k, r in enumerate(rows):
            prev = rows[max(0, k - n_history):k]
            r["hist_imgs"] = [p["img"] for p in prev]
            r["hist_acts"] = [G5.encode_action(p["act"], p["mask"],
                                              dpitch_rad=p.get("dpitch")) for p in prev]


def _apply_decoder_accel(model, a):
    """复用 sft_train.configure_decoder 的已验证逻辑（DeltaNet 分层检查点 + 编译）。

    那份实现依赖 argparse 里的 delta_checkpoints / chunk_size / compile_layers，
    这里按 G5 的名义参数构造一个轻量 shim，避免直接 import sft_train 拉起它的
    全局数据管线。
    """
    import types
    try:
        from torch._inductor import lowering  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print("[accel] inductor 不可用，跳过编译: %s" % str(e)[:80], flush=True)
        return
    try:
        import sft_train as _ST
    except Exception as e:  # noqa: BLE001
        print("[accel] 无法 import sft_train，跳过: %s" % str(e)[:80], flush=True)
        return
    shim = types.SimpleNamespace(
        delta_checkpoints=a.delta_checkpoints, chunk_size=a.chunk_size,
        compile_delta=a.compile_delta, compile_layers=a.compile_layers,
        sparse_lm_head=a.sparse_lm_head, vision_cache=a.vision_cache)

    class _Scope:
        """sft_train.configure_decoder 用 scope.callback 注册退出时还原。"""
        def __init__(self):
            self._cbs = []
        def callback(self, fn, *args):
            self._cbs.append((fn, args))
        def close(self):
            for fn, args in reversed(self._cbs):
                fn(*args)

    scope = _Scope()
    try:
        keep = _ST.configure_decoder(model, shim, scope)
        print("[accel] delta_checkpoints=%d/%d applied" % (keep, 18), flush=True)
    except Exception as e:  # noqa: BLE001
        print("[accel] configure_decoder 失败（不致命）: %s" % str(e)[:120], flush=True)
        scope.close()
        return
    import atexit
    atexit.register(scope.close)


def load_vqa(path):
    """读 --vqa-jsonl，只监督自然语言（无动作空间）。

    字段兼容：**同时接受 q/a 与 question/answer**。
    2026-12-11 实测踩坑：build_g5_vqa 产出用 q/a，而旧实现只认 answer，
    结果是「--vqa-jsonl 传了但静默加载 0 条」，训练日志看起来正常却完全没混 VQA。
    现在空了直接抛异常，不许静默。
    """
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        raise ValueError("--vqa-jsonl 指定了但文件不存在: %s" % p)
    out = []
    n_bad = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        q = r.get("question") or r.get("q")
        a = r.get("answer") or r.get("a")
        if r.get("img") and a:
            r["question"] = q or "Describe what you see."
            r["answer"] = a
            out.append(r)
        else:
            n_bad += 1
    print("[vqa] %d 条纯视觉问答样本 (丢弃 %d 条缺字段)" % (len(out), n_bad), flush=True)
    if not out:
        raise ValueError("--vqa-jsonl=%s 解析出 0 条；字段应为 (img, q|question, a|answer)" % p)
    return out


def bucket_len(n, bucket):
    """向上取整到 bucket 的倍数。

    为什么不手工 pad（2026-12-10 实测）：Qwen3-VL 的 get_rope_index 会先按
    attention_mask 索引**自身裁过 pad 的** mm_token_type_ids/position_ids，
    我们再手工补 pad 会让两者 shape 对不上，直接 IndexError
    （"mask [1054] does not match tensor [1052]"）。
    正确做法是让 processor 自己 pad（它内部一致），我们只把**目标长度**
    按 bucket 对齐，从而把 shape 种类从几十种压到少数几种。
    """
    if bucket <= 0:
        return n
    return ((n + bucket - 1) // bucket) * bucket


def make_labels(proc, enc, asst_marker):
    """只监督 assistant 目标区间的 label mask（照搬 sft_train.py:576-592 的已验证做法）。

    ⚠️ 不能用「序列长度 - 目标 token 数」从尾部倒推：
      1) apply_chat_template 会在目标后追加 `<|im_end|>\n`，那段换行不该被监督；
      2) 有 padding 时尾部还有 pad，倒推会让标签整体左移、吞进 prompt。
    正确做法：在有效长度 Lx 内**从后往前**找最后一个 `<|im_start|>assistant\n`，
    label 从其结束处开始，末尾只剥换行，**保留 `<|im_end|>`**（推理时遇到它就停）。
    """
    ids = enc["input_ids"]
    am = enc.get("attention_mask")
    lab = torch.full_like(ids, -100)
    n_mk = len(asst_marker)
    for b in range(ids.shape[0]):
        Lx = int(am[b].sum()) if am is not None else int(ids.shape[1])
        row = ids[b, :Lx].tolist()
        pos = -1
        for j in range(Lx - n_mk, -1, -1):
            if row[j:j + n_mk] == asst_marker:
                pos = j + n_mk
                break
        if pos < 0:
            raise AssertionError("sample %d: 找不到 assistant marker" % b)
        end = Lx
        # 末尾换行（模板在 <|im_end|> 后加的 \n）不算 label
        while end > pos and row[end - 1] in (198, 201):
            end -= 1
        lab[b, pos:end] = ids[b, pos:end]
    return lab


def pad_to_target(enc, labels, fixed_len, bucket, pad_id):
    """右填充序列维到统一目标长度（与 sft_train.pad_to_bucket 同口径）。

    同时补齐 input_ids / attention_mask / mm_token_type_ids / labels，
    保证 Qwen3.5-VL 的 get_rope_index 不报 shape 错位，且不截断超长样本。
    """
    L = int(enc["input_ids"].shape[1])
    if fixed_len > 0 and fixed_len >= L:
        target = fixed_len
    elif bucket > 0:
        target = bucket_len(L, bucket)
    else:
        target = L
    n = target - L
    if n <= 0:
        return enc, labels
    fills = {"input_ids": pad_id, "attention_mask": 0, "mm_token_type_ids": 0}
    for k, fill in fills.items():
        v = enc.get(k)
        if v is None or not torch.is_tensor(v) or v.dim() != 2:
            continue
        p = torch.full((v.shape[0], n), fill, dtype=v.dtype, device=v.device)
        enc[k] = torch.cat([v, p], dim=1)
    lp = torch.full((labels.shape[0], n), -100, dtype=labels.dtype, device=labels.device)
    labels = torch.cat([labels, lp], dim=1)
    return enc, labels


def _parse_xy_from_tail(tok, row_slice):
    """从 <|action_start| 后的 token 切片解码并解析 (x_int, y_int)，失败返回 (None, None)。"""
    import re as _re
    tail = tok.decode(row_slice, skip_special_tokens=False)
    m = _re.match(r"^\s*>\s*(-?\d+)\s+(-?\d+)", tail)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def supervised_loss(model, enc, labels, *, sparse=True,
                    x_weight=1.0, x_tokens=2, y_weight=1.0, y_tokens=2,
                    x_weight_nonzero_only=False, y_weight_nonzero_only=False,
                    think_weight=1.0, w_weight=1.0, x_weight_normalize=True,
                    tok=None):
    """精确位置监督损失 + **X / Y 段加权**。

    X 加权（2026-12-11 新增，接线 --x-weight/--x-tokens）：
    决定转向的只有 `<|action_start|>` 之后的 1~2 个 token，它们在 25 个动作 token
    里占比 <8%，均匀 CE 下梯度被稀释。这里对每个样本定位「动作起点」，
    把紧随其后的 x_tokens 个位置乘 x_weight（加权平均，不是相加）。

    Y 加权（2026-12-12 新增，接线 --y-weight/--y-tokens）：
    从动作起点往后扫描首个以空格开头且非 `;` 的 token（Qwen3.5 分词为 `' '` 或 `' -'`），
    即为 Mouse Y 的符号位与首位数字，乘以 y_weight（与 X 段严格不重叠）。

    ⚠️ 匹配必须用 ACTION_START[:-1]（到 `|` 为止，5 token），不能用完整 6 token：
    `>` 会与 X 的符号合并成 `>+` / `>-`（单 token），完整匹配永远失败
    （sft_train.py:570-572 记过同一个坑）。VQA 样本没有该前缀 -> 保持全 1.0 均匀 CE。
    """
    targets = labels[:, 1:]
    rows, positions = targets.ne(-100).nonzero(as_tuple=True)
    if rows.numel() == 0:
        raise ValueError("训练 batch 没有有效监督 token")
    inputs = {k: v for k, v in enc.items() if k != "labels"}
    if sparse:
        if targets.shape[0] == 1:
            logits = model(**inputs, logits_to_keep=positions, use_cache=False).logits[0]
        else:
            mask = torch.nn.functional.pad(targets.ne(-100), (0, 1), value=False)
            logits = model(**inputs, logits_to_keep=mask, use_cache=False).logits
    else:
        logits = model(**inputs, use_cache=False).logits[rows, positions]
    gold = targets[rows, positions]
    ce = torch.nn.functional.cross_entropy(logits.float(), gold, reduction="none")

    do_x = (x_weight is not None and float(x_weight) > 1.0 and x_tokens > 0)
    do_y = (y_weight is not None and float(y_weight) > 1.0 and y_tokens > 0)
    do_think = (think_weight is not None and abs(float(think_weight) - 1.0) > 1e-9)
    do_w = (w_weight is not None and float(w_weight) > 1.0)
    if (not do_x and not do_y and not do_think and not do_w) or tok is None:
        return ce.mean()

    # ---- 定位每条样本的动作起点（在 label 坐标系里）----
    ids = enc["input_ids"]
    as_ids = tok.encode(G5.ACTION_START[:-1], add_special_tokens=False)
    n_as = len(as_ids)
    w = torch.ones_like(ce)
    n_hit = 0
    for b in range(ids.shape[0]):
        row = ids[b].tolist()
        lab_row = labels[b].tolist()
        # 在 label 有效区间内找最后一个 action_start 前缀
        valid = [i for i, v in enumerate(lab_row) if v != -100]
        if not valid:
            continue
        lo, hi = valid[0], valid[-1]
        hit = -1
        for j in range(lo, min(hi, len(row) - n_as) + 1):
            if row[j:j + n_as] == as_ids:
                hit = j + n_as
        if hit < 0:
            continue          # VQA / 无动作样本：保持均匀
        n_hit += 1
        x_val, y_val = (None, None)
        if x_weight_nonzero_only or y_weight_nonzero_only:
            x_val, y_val = _parse_xy_from_tail(tok, row[hit:min(hit + 14, len(row))])
        apply_x = do_x and (not x_weight_nonzero_only or (x_val is not None and x_val != 0))
        apply_y = do_y and (not y_weight_nonzero_only or (y_val is not None and y_val != 0))
        x_pos_set = set()
        x_span = _x_field_span(tok, row, hit)
        if apply_x:
            # X 段真实 token 数：±265=4, ±90=3, 0=2（正负号已合并进 '>' / '>-'）。
            # x_weight_normalize=True 时把整段总权重固定为 x_weight * x_tokens
            # （如 2.5*2=5.0 -> ±90 每 token 1.667、±265 每 token 1.25），
            # 既保证严格 >1.0 强化转向，又保证 +X 与 -X 总梯度完全相等。
            span_use = x_span if x_weight_normalize else max(1, int(x_tokens))
            _per = ((float(x_weight) * float(max(1, int(x_tokens)))) / float(max(1, span_use))
                    if x_weight_normalize else float(x_weight))
            for t in range(max(int(span_use), 1)):
                p = hit + t - 1          # logits 在 p=k-1 位置预测 row[k]
                x_pos_set.add(p)
                sel = (rows == b) & (positions == p)
                if sel.any():
                    w[sel] = _per
        if apply_y:
            # 真实 token 布局（GameScaling tokenizer 实测）：
            #   hit 指向 '>' / '>-'，X 段占 [hit, hit+x_span)；
            #   Y 的起点是 X 段之后首个以空格开头的 token（' ' 或 ' -'）。
            y_hit = -1
            y_scan_start = hit + max(1, x_span)
            for k in range(y_scan_start, min(hit + 12, len(row))):
                piece = tok.decode([row[k]], skip_special_tokens=False)
                if ";" in piece:
                    break
                if piece.startswith(" "):
                    y_hit = k
                    break
            if y_hit < 0:
                for k in range(y_scan_start, min(hit + 12, len(row))):
                    piece = tok.decode([row[k]], skip_special_tokens=False).strip()
                    if ";" in piece:
                        break
                    if piece.lstrip("-").isdigit():
                        y_hit = k
                        break
            if y_hit >= 0:
                y_span = _y_field_span(tok, row, y_hit) if x_weight_normalize else max(1, int(y_tokens))
                _y_per = ((float(y_weight) * float(max(1, int(y_tokens)))) / float(max(1, y_span))
                          if x_weight_normalize else float(y_weight))
                for t in range(max(int(y_span), 1)):
                    p = y_hit + t - 1
                    if p in x_pos_set:
                        continue
                    sel = (rows == b) & (positions == p)
                    if sel.any():
                        w[sel] = _y_per

        # ---- v7：W 按键区加权（严格限于首个 `;` 之后到 `<|action_end|` 之前）----
        if do_w:
            w_lo, w_hi = _w_region_bounds(tok, row, hit, hi)
            if w_lo >= 0 and w_hi > w_lo:
                for k in range(w_lo, w_hi):
                    p = k - 1
                    if p in x_pos_set:
                        continue
                    sel = (rows == b) & (positions == p)
                    if sel.any():
                        w[sel] = float(w_weight)

        # ---- v7：think 区间降权（只查当前被监督的最终 assistant 轮 [lo, hi]）----
        if do_think:
            for p in _think_span(tok, row, lab_row, lo=lo, hi=hi):
                if p in x_pos_set:
                    continue
                sel = (rows == b) & (positions == p)
                if sel.any():
                    w[sel] = float(think_weight)
    if n_hit == 0:
        return ce.mean()
    return (ce * w).sum() / w.sum()


def _w_region_start(tok, row, hit):
    """-> 首个 `;` 之后的第一个按键 token 位置（row 坐标系）。找不到返回 -1。"""
    for k in range(hit, min(hit + 20, len(row))):
        if k < 0:
            continue
        if ";" in tok.decode([row[k]], skip_special_tokens=False):
            return k + 1
    return -1


def _w_region_bounds(tok, row, hit, hi=None):
    """-> (w_lo, w_hi) row 坐标系区间：首个 `;` 后到 `<|action_end|` 之前。

    ⚠️ 当 W 步数 < 6 时，尾部空格会与 `<` 合并成单 token `' <'`，导致直接匹配
    `encode('<|action_end|')` 漏检；按首个含 `<` 的 token 截断可同时覆盖 W=6 与 W<6。
    """
    w_lo = _w_region_start(tok, row, hit)
    if w_lo < 0:
        return -1, -1
    limit = min(len(row), (hi + 1) if hi is not None else len(row))
    w_hi = limit
    for k in range(w_lo, limit):
        if "<" in tok.decode([row[k]], skip_special_tokens=False):
            w_hi = k
            break
    return w_lo, w_hi


def _think_span(tok, row, lab_row, lo=0, hi=None):
    """-> 当前最终 assistant 轮内 think 区间被监督位置（label 坐标系：logits[p] 预测 row[p+1]）。

    ⚠️ 必须在 [lo, hi]（有效 label 区间）内查找，绝不能从 0 开始扫 —— 否则有历史轮时会命中
    历史 turn 0 的 `<think>\\n\\n</think>`（已被 -100 mask）导致返回空列表、think_weight 静默失效！
    """
    try:
        o = tok.encode(G5.THINK_OPEN, add_special_tokens=False)
        c = tok.encode(G5.THINK_CLOSE, add_special_tokens=False)
    except Exception:  # noqa: BLE001
        return []
    n_o, n_c = len(o), len(c)
    if n_o == 0 or n_c == 0:
        return []
    start = max(0, int(lo))
    end = min(len(row), int(hi) + 1) if hi is not None else len(row)
    t_lo = t_hi = -1
    for j in range(start, max(start, end - n_o + 1)):
        if row[j:j + n_o] == o:
            t_lo = j + n_o
            break
    if t_lo < 0:
        return []
    for j in range(t_lo, max(t_lo, end - n_c + 1)):
        if row[j:j + n_c] == c:
            t_hi = j
            break
    if t_hi < 0 or t_hi <= t_lo:
        return []
    # 涵盖 think 内容 [t_lo, t_hi)（不含 <think> / </think> 标签本身，保留闭合信号权重 1.0）
    return [p for p in range(t_lo - 1, t_hi - 1)
            if 0 <= p < len(lab_row) - 1 and lab_row[p + 1] != -100]


def _x_field_span(tok, row, hit):
    """从 hit（`>` 或 `>-` 那个 token）起，数出 X 字段占几个 token（含符号）。

    实测（GameScaling tokenizer）：
      -265 -> ['>-', '2', '6', '5'] = 4；265 -> ['>', '2', '6', '5'] = 4；
      -90  -> ['>-', '9', '0'] = 3；     90  -> ['>', '9', '0'] = 3；
       0   -> ['>', '0'] = 2。
    """
    n = 0
    for k in range(hit, min(hit + 8, len(row))):
        if k < 0:
            continue
        piece = tok.decode([row[k]], skip_special_tokens=False)
        if k > hit and (piece.startswith(" ") or ";" in piece):
            break
        n += 1
    return max(1, n)


def _y_field_span(tok, row, y_hit):
    """从 y_hit（' ' 或 ' -' 那个 token）起，数出 Y 字段占几个 token。"""
    n = 0
    for k in range(y_hit, min(y_hit + 8, len(row))):
        if k < 0:
            continue
        piece = tok.decode([row[k]], skip_special_tokens=False)
        if k > y_hit and (piece.startswith(" ") or ";" in piece):
            break
        n += 1
    return max(1, n)


def _action_x_sign(action_text):
    """从官方动作串首段提取 Mouse X 符号：-1 / 0 / +1。"""
    import re as _re
    m = _re.match(r"<\|action_start\|>\s*(-?\d+)", action_text or "")
    if not m:
        return 0
    v = int(m.group(1))
    return 0 if v == 0 else (1 if v > 0 else -1)


def _corrupt_hist_actions(action_txt, sid, tstamp, do_mirror, copy_id, epoch,
                          a, is_stop=False, is_blocked=False):
    """在线反事实错误历史注入（v6 --corrupt-hist-prob）。

    -> (是否注入, 新的 hist_acts 列表模板) 或 (False, None)。
    必须在 do_mirror 之后调用：基于**已生效**的 action_txt 符号，保证 L:R 绝对对称。
    目标 X!=0 -> 历史全填**相反方向**大转；目标 X==0 -> 按哈希 50:50 填 +160 / -160。
    返回的模板需由调用方按 n_history 展开。
    """
    p = float(getattr(a, "corrupt_hist_prob", 0.0) or 0.0)
    if p <= 0:
        return False, None
    u = G5._hash_u("%s|%.3f|m%d|c%d|e%d|corrupthist"
                   % (sid, tstamp, int(bool(do_mirror)), int(copy_id), int(epoch)))
    if u >= p:
        return False, None
    mode = str(getattr(a, "corrupt_hist_mode", "opposite") or "opposite")
    x = _action_x_sign(action_txt)

    if mode == "random":
        # v7：每一轮历史独立随机，彻底消灭"抄历史"和"反抄历史"两种捷径。
        # X 从当前节拍 5 档 {-265,-90,0,90,265} 独立均匀采样；W ∈ {0,2,4,6}。
        tab = getattr(G5, "V7_X5_TO_MILLE", G5.X5_TO_MILLE)
        xs = [tab[-2], tab[-1], 0, tab[1], tab[2]]
        n_hist = int(getattr(a, "n_history", 5) or 5)
        out = []
        for k in range(n_hist):
            ux = G5._hash_u("%s|%.3f|m%d|c%d|e%d|chx%d"
                            % (sid, tstamp, int(bool(do_mirror)), int(copy_id),
                               int(epoch), k))
            xv = xs[int(ux * len(xs)) % len(xs)]
            uw = G5._hash_u("%s|%.3f|m%d|c%d|e%d|chw%d"
                            % (sid, tstamp, int(bool(do_mirror)), int(copy_id),
                               int(epoch), k))
            ws = [0, 2, 4, 6][int(uw * 4) % 4]
            groups = (["W"] * ws) + ([""] * (6 - ws))
            out.append("%s%d 0 0 ; %s%s" % (G5.ACTION_START, int(xv),
                                            " ; ".join(groups), G5.ACTION_END))
        return True, out

    if x != 0:
        # 目标左转 -> 历史全填右转大转；目标右转 -> 历史全填左转大转
        adv = -160 if x > 0 else 160
    else:
        u2 = G5._hash_u("%s|%.3f|m%d|c%d|e%d|corruptdir"
                        % (sid, tstamp, int(bool(do_mirror)), int(copy_id), int(epoch)))
        adv = 160 if u2 < 0.5 else -160
    tmpl = "%s%d 0 0 ; W ; W ; W ; W ; W ; W%s" % (G5.ACTION_START, adv, G5.ACTION_END)
    return True, tmpl


def _zero_hist_prob_for(s, a):
    """差异化 0-history 丢弃概率：续转帧高丢弃斩抄袭、起转帧低丢弃逼覆盖 hist[-1]=0。"""
    if s.get("keep_history"):
        return 0.0
    base_p = float(getattr(a, "zero_hist_prob", 0.0))
    if s.get("pitch_recovery"):
        return base_p
    cont_p = float(getattr(a, "cont_zero_hist_prob", -1.0))
    onset_p = float(getattr(a, "onset_zero_hist_prob", -1.0))
    if cont_p < 0 and onset_p < 0:
        return base_p
    ha = s.get("hist_acts") or []
    if not ha:
        return base_p
    tx = _action_x_sign(s.get("action"))
    hx = _action_x_sign(ha[-1])
    if tx != 0 and hx == tx and cont_p >= 0:
        return cont_p
    if tx != 0 and hx != tx and onset_p >= 0:
        return onset_p
    return base_p


def _vision_cache_ns(model_dir, config):
    """生成模型权重相关的视觉缓存命名空间，避免跨底模串读缓存。"""
    try:
        import sft_train as _ST
        return _ST.vision_cache_namespace(model_dir, config)
    except Exception:  # noqa: BLE001
        import hashlib
        p = Path(model_dir)
        h = hashlib.sha256(str(p.resolve()).encode("utf-8"))
        h.update(config.to_json_string().encode("utf-8"))
        return h.hexdigest()[:24]


def cached_image_outputs(enc, visual, cache_dir, device, counters):
    """按单图缓存冻结 ViT+merger 输出（BF16 无损存盘，原子写入）。

    单图粒度让 5 帧滑窗共享帧在 ep0 内就大量命中缓存，既省掉 ViT 前向显存与算力，
    也把磁盘占用压到单图集规模（约 1~3 GB）。
    """
    import hashlib
    from uuid import uuid4
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    grids = enc["image_grid_thw"]
    pixels = enc.pop("pixel_values")
    n_imgs = int(grids.shape[0])
    merge2 = visual.spatial_merge_size ** 2
    token_counts = (grids.prod(-1) // merge2).tolist()
    pixel_counts = [int(g.prod()) for g in grids]
    pixel_slices = list(pixels.split(pixel_counts))

    features = [None] * n_imgs
    # 同 batch 内若有多张完全相同的图未命中，去重只算一次
    miss_by_key = {}
    miss_order = []
    for idx in range(n_imgs):
        g = grids[idx:idx + 1].contiguous()
        p = pixel_slices[idx].contiguous()
        digest = hashlib.sha256(g.numpy().tobytes())
        digest.update(p.numpy())
        key = digest.hexdigest()
        f = cache_dir / (key + ".npy")
        try:
            packed = np.load(f, allow_pickle=False)
        except FileNotFoundError:
            if key not in miss_by_key:
                miss_by_key[key] = (g, p, f, token_counts[idx], [idx])
                miss_order.append(key)
            else:
                miss_by_key[key][4].append(idx)
        else:
            features[idx] = torch.from_numpy(packed).view(torch.bfloat16).to(device)
            counters["hit"] += 1

    if miss_order:
        cat_g = torch.cat([miss_by_key[k][0] for k in miss_order], dim=0).to(device)
        cat_p = torch.cat([miss_by_key[k][1] for k in miss_order], dim=0).to(device, dtype=visual.dtype)
        miss_toks = [miss_by_key[k][3] for k in miss_order]
        with torch.no_grad():
            out = visual(cat_p, grid_thw=cat_g).pooler_output
        for k, feat in zip(miss_order, out.split(miss_toks)):
            f = miss_by_key[k][2]
            idxs = miss_by_key[k][4]
            packed = feat.detach().contiguous().view(torch.int16).cpu().numpy()
            tmp = f.with_suffix(f".{uuid4().hex}.npy")
            try:
                np.save(tmp, packed, allow_pickle=False)
                tmp.replace(f)
            finally:
                tmp.unlink(missing_ok=True)
            f_det = feat.detach()
            for idx in idxs:
                features[idx] = f_det
                counters["miss"] += 1

    return {"image": BaseModelOutputWithPooling(pooler_output=tuple(features))}


def sparse_tail(labels):
    """sparse_lm_head：-> (keep_tail, labels_sliced)。

    被监督的 label 永远是**序列尾部的一段连续区间**，所以只保留尾部 K 个位置即可，
    再数 token 从 ~800 降到 ~40。
    ⚠️ 不能传掩码张量给 logits_to_keep（transformers 只按掩码挑位置，
    会把 batch 维压成 1），必须传**整数 K** 再自己切 labels。
    """
    keep = 1
    for b in range(labels.shape[0]):
        idx = (labels[b] != -100).nonzero(as_tuple=False)
        if idx.numel():
            keep = max(keep, labels.shape[1] - int(idx.min()))
    return keep, labels[:, -keep:].contiguous()


def build_prompts(proc, samples, epoch, a, stats=None):
    """-> (prompt_texts, images, targets)。逐条组 prompt，含镜像与 dropout。

    stats: 可选 dict，累计 n_corrupt / n_think_dropped（v6 统计用）。
    """
    from PIL import Image
    texts, images, targets = [], [], []
    if stats is not None:
        stats.setdefault("n_corrupt", 0)
        stats.setdefault("n_think_dropped", 0)
    for s in samples:
        if s.get("vqa"):
            # 纯视觉问答：没有动作、没有任务板，只监督自然语言回答；支持 force_mirror 1:1 对比配对
            vimg = Image.open(s["img"]).convert("RGB")
            # q/a 与 question/answer 都要认（load_vqa 已归一，这里兜底）
            q = s.get("question") or s.get("q") or "Describe what you see."
            ans = s.get("answer") or s["a"]
            if s.get("force_mirror"):
                vimg = G5._flip_img(vimg, "（VQA）")
                q = G5.swap_left_right(q)
                ans = G5.swap_left_right(ans)
            msgs = [{"role": "user", "content": [
                {"type": "text", "text": q},
                {"type": "image", "image": vimg}]}]
            m2 = list(msgs) + [{"role": "assistant", "content": ans}]
            texts.append(proc.apply_chat_template(
                m2, tokenize=False, add_generation_prompt=False))
            images.append([vimg])
            targets.append(ans)
            continue
        # ⚠️ 必须**先打开图像**再镜像。
        # 旧实现的顺序是「先 mirror_sample(路径) 再 Image.open」：
        # mirror_sample 遇到 str 会原样返回（不翻转），随后打开的仍是原图，
        # 于是 50% 的镜像样本变成「动作/文字已取反、画面没翻转」的反向毒标签。
        # 现在 g5_protocol 会直接对路径抛 TypeError，这里保证顺序正确。
        cur_img = Image.open(s["img"]).convert("RGB")
        hist_imgs = [Image.open(p).convert("RGB") for p in s.get("hist_imgs", [])]
        hist_acts = list(s.get("hist_acts", []))
        task = G5.Task(skill=s.get("skill", "GOTO"),
                       landmark=(s.get("landmark") or "landmark"),
                       side=s.get("side", ""),
                       rem_dist=s.get("rem_dist"))
        think = s.get("think") or ""
        # ⚠️ 2026-12-11 修：g5_train_v1.jsonl 只有 fi 没有 t，旧写法 `s.get("t") or 0.0`
        # 让整场所有帧的 tstamp 恒为 0.0 -> 同一 session 内所有帧命中**同一个**
        # mirror/dropout 哈希，等于整场要么全镜像要么全不镜像，dropout 也失去随机性。
        # 用 fi 兜底，保证每帧一个独立哈希。
        tstamp = float(s["t"]) if s.get("t") is not None else float(s.get("fi", 0))

        # 镜像：支持数据集中显式 1:1 对比配对（force_mirror=False/True），
        # 否则退回按 epoch 哈希的 --mirror-prob 随机镜像。
        copy_id = int(s.get("copy_id", 0))
        if "force_mirror" in s and s["force_mirror"] is not None:
            do_mirror = bool(s["force_mirror"])
        elif a.mirror_prob > 0:
            u = G5._hash_u("%s|%.3f|c%d|e%d|mirror" % (s["sid"], tstamp, copy_id, epoch))
            do_mirror = u < a.mirror_prob
        else:
            do_mirror = False

        if do_mirror:
            cur_img = G5._flip_img(cur_img, "（当前帧）")
            hist_imgs = [G5._flip_img(h, "（历史帧）") for h in hist_imgs]
            hist_acts = [G5.mirror_action_text(x) for x in hist_acts]
            action_txt = G5.mirror_action_text(s["action"])
            task = G5.mirror_task(task)
            think = G5.swap_left_right(think)
        else:
            action_txt = s["action"]

        # ---- 真 0-history（支持续转/起转差异化丢弃）----
        # 哈希包含 force_mirror 与 copy_id，避免对比配对或副本命中同一丢弃掩码。
        zh_p = _zero_hist_prob_for(s, a)
        zh = False
        if zh_p > 0 and not s.get("vqa"):
            u_zh = G5._hash_u("%s|%.3f|m%d|c%d|e%d|zerohist"
                              % (s["sid"], tstamp, int(do_mirror), copy_id, epoch))
            zh = u_zh < zh_p

        # ---- v6：think_on_zerohist_only ----
        # 这类思考只在"0-history 首帧"渲染；带历史续走时自动静默（5 Hz 低延迟）。
        if s.get("think_on_zerohist_only") and not zh and (think or "").strip():
            think = ""
            if stats is not None:
                stats["n_think_dropped"] += 1

        # ---- v6：在线反事实错误历史注入（--corrupt-hist-prob）----
        # 必须在 do_mirror 之后（用已生效的 action_txt 符号），且仅在有真实历史、
        # 非 VQA、非 keep_history、本步未走 0-history 时生效。
        corrupt_hit = False
        if (not s.get("vqa")) and (not zh) and (not s.get("keep_history")) \
                and hist_acts and float(getattr(a, "corrupt_hist_prob", 0.0) or 0.0) > 0:
            corrupt_hit, _tmpl = _corrupt_hist_actions(
                action_txt, s["sid"], tstamp, do_mirror, copy_id, epoch, a,
                is_stop=(s.get("skill") == "STOP"),
                is_blocked=bool(s.get("blocked_turn")))
            if corrupt_hit and _tmpl:
                if isinstance(_tmpl, (list, tuple)):
                    # random 模式：每轮独立历史，按需截断/补齐到 n_hist
                    n = len(hist_acts)
                    seq = list(_tmpl)[:n]
                    while len(seq) < n:
                        seq.append(seq[-1] if seq else G5.NATIVE_NOOP)
                    hist_acts = seq
                else:
                    hist_acts = [_tmpl] * len(hist_acts)
                if stats is not None:
                    stats["n_corrupt"] += 1

        smp = G5.Sample(
            sid="%s_m%dc%d" % (s["sid"], int(do_mirror), copy_id),
            t=tstamp, img=cur_img,
            act=np.zeros((12, 3)), mask=np.ones(12),
            task=task, think=think,
            hist_imgs=([] if zh else hist_imgs),
            hist_acts=([] if zh else hist_acts),
            dpitch=s.get("dpitch"),
        )
        # ---- v7/v6：节拍与目标文本 ----
        _cad = int(s.get("cadence_ms") or 200)
        # G6：样本级自定义自然语言目标优先（镜像时同样要 swap）
        _custom = s.get("objective_text")
        if _custom:
            _ov = G5.swap_left_right(_custom) if do_mirror else _custom
            _cad = _cad or 400
        elif _cad == 400:
            _ov = G5.objective_text_v7(task, int(s.get("objective_variant") or 0))
        else:
            _ov = None

        # ---- G6：3+3 历史长度对齐采样（--hist-len-choices 3,4,5）----
        _nh = (0 if zh else a.n_history)
        _hlc = getattr(a, "hist_len_choices", "") or ""
        if (not zh) and _hlc and not s.get("keep_history") and not s.get("vqa"):
            try:
                _choices = [int(x) for x in str(_hlc).split(",") if str(x).strip()]
            except ValueError:
                _choices = []
            if _choices:
                _u = G5._hash_u("%s|%.3f|m%d|c%d|e%d|histlen"
                                % (s["sid"], tstamp, int(do_mirror), copy_id, epoch))
                _k = _choices[int(_u * len(_choices)) % len(_choices)]
                _nh = min(int(_k), len(hist_imgs), int(a.n_history))

        msgs, _ignored = G5.build_messages(
            smp, n_history=_nh, epoch=epoch,
            whole_dropout=(0.0 if (s.get("keep_history") or corrupt_hit)
                           else a.hist_whole_dropout),
            turn_dropout=(0.0 if (s.get("keep_history") or corrupt_hit)
                          else a.hist_turn_dropout),
            cadence_ms=_cad, objective_override=_ov)
        # 目标用 jsonl 里预编码好的 action 串（镜像时已取反），不重新编码
        target = action_txt
        assistant = G5.build_assistant_target(smp, target)
        m2 = list(msgs) + [{"role": "assistant", "content": assistant}]
        txt = proc.apply_chat_template(m2, tokenize=False, add_generation_prompt=False)
        texts.append(txt)
        imgs = []
        for mm in msgs:
            c = mm.get("content")
            if isinstance(c, list):
                for it in c:
                    if isinstance(it, dict) and it.get("type") == "image":
                        imgs.append(it["image"])
        images.append(imgs)
        targets.append(assistant)
    return texts, images, targets


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model, PeftModel

    print("[cfg] epochs=%d resume=%s lr=%g wd=%g warmup=%.2f accum=%d mir=%.2f "
          "think_w=%.2f w_w=%.2f x_norm=%s corrupt=%.2f(%s)"
          % (a.epochs, a.resume, a.lr, a.weight_decay,
             a.warmup_ratio, a.grad_accum, a.mirror_prob,
             a.think_weight, a.w_weight, a.x_weight_normalize,
             a.corrupt_hist_prob, a.corrupt_hist_mode), flush=True)

    by = {}
    if a.train_jsonl:
        rows = load_samples_from_jsonl(a.train_jsonl, a.samples)
    else:
        rows = load_samples(a)
        for r in rows:
            by.setdefault(r["sid"], []).append(r)
        build_hist(by, a.n_history)

    # VQA 混训：只监督自然语言（无动作空间）。混进同一份 rows，
    # 由 vqa 标记驱动 build_prompts 走另一条 prompt 分支。
    vqa_rows = load_vqa(a.vqa_jsonl)
    if a.vqa_samples and len(vqa_rows) > a.vqa_samples:
        vqa_rows = vqa_rows[: int(a.vqa_samples)]
        print("[vqa] 冒烟模式只取前 %d 条" % len(vqa_rows), flush=True)
    for k, v in enumerate(vqa_rows):
        rows.append(dict(sid="__vqa__", t=float(k), img=v["img"],
                         act=None, mask=None, i=-1, vqa=True,
                         question=v.get("question", ""), answer=v["answer"],
                         force_mirror=bool(v.get("force_mirror", False)),
                         effective_open_side=v.get("effective_open_side")))
    print("[data] %d samples from %d sessions (+%d vqa)"
          % (len(rows), len(by), len(vqa_rows)), flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    tok_asst_marker = proc.tokenizer.encode("<|im_start|>assistant\n",
                                             add_special_tokens=False)
    # GPU 关键保护（最初为 XPU 加的）：限制分配器预留量（不加会涨到物理上限以上，长跑后
    # 报 UR_RESULT_ERROR_UNKNOWN。sft_train 实测 0.9 时 reserved 稳定 9.36 GB）
    if a._gpu:
        try:
            a._gpu.set_per_process_memory_fraction(a.mem_frac)
            print("[gpu] memory_fraction=%.2f -> %.2f GB 上限"
                  % (a.mem_frac, a.mem_frac * a._gpu.mem_get_info()[1] / 1e9),
                  flush=True)
        except Exception as _e:  # noqa: BLE001
            print("[gpu] set_per_process_memory_fraction 不可用: %s" % str(_e)[:80],
                  flush=True)
        a._gpu.empty_cache()
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="eager")
    ck = out / "lora"
    has_ck = (ck / "adapter_model.safetensors").exists()
    if a.resume and has_ck:
        # ⚠️ 续训必须**从 base 直接套 PeftModel**。
        # 先 get_peft_model 再 PeftModel.from_pretrained 会把 adapter 套两层:
        # peft 实测报 "Already found a peft_config" + "Found missing adapter keys"，
        # 结果是**训练好的权重其实没加载**（历史 epoch 白练）。
        model = PeftModel.from_pretrained(model, str(ck), is_trainable=True)
        print("[resume] adapter <- %s (single wrap from base)" % ck, flush=True)
    else:
        # DeltaNet 三件套必须补上，否则 18 层线性注意力的 LoRA 完全没训。
        # 参考 sft_train.py:644：**不含 in_proj_a/b**（它们的 weight 是 (16,1024)，
        # r=16 时 lora_B 退化成 (16,16)，跑满一个 epoch 后触发 UR_RESULT_ERROR_UNKNOWN）。
        tgt_mods = ["in_proj_qkv", "in_proj_z", "out_proj",
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]
        lora_cfg = LoraConfig(
            r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
            bias="none", target_modules=tgt_mods, task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_cfg)
    model.to(a.device)
    if a._gpu:
        a._gpu.reset_peak_memory_stats()
    # 梯度检查点 + 让冻结输入的梯度可回传（sft_train 已验证 7.72 GB 的配置）
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # 冻结 ViT 特征盘缓存（复用 sft_train 的已验证路径）
    base_model = model.get_base_model()
    visual = base_model.model.visual
    visual_cache_dir = None
    vcache_counts = {"hit": 0, "miss": 0}
    if a.vision_cache:
        if any(p.requires_grad for p in visual.parameters()):
            raise ValueError("视觉特征缓存要求 ViT 和 merger 全冻结")
        # --vision-cache-dir 允许直接复用上一次训练的缓存（如 g5_v1/vision_cache），
        # 省掉 ep0 重算上万张图 ViT 特征的时间（v1 实测命中率 94.1%）。
        ns = _vision_cache_ns(a.model, base_model.config)
        if a.vision_cache_dir:
            base_vc = Path(a.vision_cache_dir)
            visual_cache_dir = (base_vc / ns) if (base_vc / ns).is_dir() else base_vc
        else:
            visual_cache_dir = out / "vision_cache" / ns
        visual_cache_dir.mkdir(parents=True, exist_ok=True)
        print("[vcache] dir=%s (reuse=%s)"
              % (visual_cache_dir, bool(a.vision_cache_dir)), flush=True)

    # 复用 sft_train 已验证的 DeltaNet 编译路径（cumsum 换 ATen、BMM 强制 ATEN 后端，
    # 绕开 A770 的 Triton scratch 上限）。实测 1283 -> 839 ms/step。
    if a.compile_delta or a.delta_checkpoints > 0:
        _apply_decoder_accel(model, a)

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in params)
    print("[model] LoRA r=%d  trainable=%.2fM  gckpt=%s"
          % (a.lora_r, n_tr / 1e6, model.is_gradient_checkpointing), flush=True)
    # Intel XPU 上 LoRA r>=16 时 _foreach_addcmul_ 会触发 Level-Zero bad allocation，
    # 改为 foreach=False（10M 参数单步仅 ~2ms，零显存峰值与兼容性问题）。
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, foreach=False)

    # ⚠️ LambdaLR 要的是**无量纲倍率**，不是绝对学习率。
    # 旧实现返回 a.lr * (...) ，于是实际 lr = 1.5e-5 x 1.5e-5 = 2.25e-10
    # （冒烟日志里那个 lr=2.25e-10 就是它）。这里只返回 [LR_FLOOR, 1] 的倍率。
    LR_FLOOR = 0.05
    accum = max(1, a.grad_accum)
    bs = max(1, a.batch)
    # 「优化器更新步数」= micro-batch 数 / 累积数，不是 micro-step 数
    steps_per_epoch = math.ceil(len(rows) / float(bs * accum)) if rows else 1
    # ⚠️ cosine 的总步数必须按 **整个训练** 的 epoch 数算，不能按本进程的 --epochs。
    # 否则「进程1 --epochs 1 跑 ep0」时 cosine 已经在 ep0 走完，ep1 全程贴 floor。
    _total_ep = int(a.total_epochs) if int(a.total_epochs) > 0 else int(a.epochs)
    total_steps = max(1, steps_per_epoch * _total_ep)
    warm = max(1, int(total_steps * a.warmup_ratio))

    def lr_at(step):
        """-> 倍率（1.0 = 基准 lr）。"""
        if step < warm:
            return max(LR_FLOOR, (step + 1) / float(warm))
        prog = (step - warm) / float(max(1, total_steps - warm))
        return max(LR_FLOOR, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    start_epoch = 0
    state_path = out / "train_state.json"
    if a.resume and (out / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(str(out / "optimizer.pt"), map_location="cpu"))
        print("[resume] optimizer.pt loaded (AdamW m/v restored)", flush=True)
    if a.resume and (out / "scheduler.pt").exists():
        sched.load_state_dict(torch.load(str(out / "scheduler.pt"), map_location="cpu"))
        print("[resume] scheduler.pt loaded", flush=True)
    # ⚠️ gstep 必须从 train_state 恢复。
    # 旧实现在 resume 时重置 gstep = 0，导致 LR 调度从 warmup 重新开始，
    # 续训的 lr 曲线与不中断训练完全对不上（实测续训 lr 直接掉到地板）。
    gstep = 0
    fixed_len = int(a.fixed_len or 0)
    if a.resume and state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        start_epoch = int(st.get("epoch", 0))
        gstep = int(st.get("steps", 0))
        print("[resume] epoch=%d gstep=%d" % (start_epoch, gstep), flush=True)
    pad_id = proc.tokenizer.pad_token_id if proc.tokenizer.pad_token_id is not None else 0
    for ep in range(a.epochs):
        epoch = start_epoch + ep
        t_ep = time.time()
        rng = np.random.default_rng(a.seed + epoch * 1000003 + 1)
        order = rng.permutation(len(rows))
        ep_loss, nb = 0.0, 0
        opt_steps_ep = 0
        n_zerohist, n_mb_act = 0, 0
        ep_stats = {"n_corrupt": 0, "n_think_dropped": 0}
        print("[ep%d] start  n=%d  fixed_len=%d  bucket=%d  corrupt=%.2f"
              % (epoch, len(rows), fixed_len, a.bucket,
                 float(getattr(a, "corrupt_hist_prob", 0.0) or 0.0)), flush=True)
        opt.zero_grad(set_to_none=True)
        for si in range(0, len(rows), max(1, a.batch)):
            idx = [int(i) for i in order[si:si + max(1, a.batch)]]
            batch = [rows[i] for i in idx]
            texts, imgs_list, targets = build_prompts(proc, batch, epoch, a, stats=ep_stats)
            # 统计 0-history 与 X 加权是否真的生效（每 batch 累计，epoch 末打印）
            n_zerohist += sum(1 for im in imgs_list if len(im) == 1)
            n_mb_act += sum(1 for im in imgs_list if len(im) > 1)
            flat = [im for sub in imgs_list for im in sub]
            # 先让 processor 做不截断编码，保证 mm_token_type_ids/pixel_values 精确对应
            enc = proc(text=texts, images=flat if flat else None,
                       return_tensors="pt", padding=True)
            if a.vision_cache and visual_cache_dir is not None and "pixel_values" in enc:
                enc["mm_encoder_outputs"] = cached_image_outputs(
                    enc, visual, visual_cache_dir, a.device, vcache_counts)
            labels = make_labels(proc, enc, tok_asst_marker)
            if fixed_len <= 0:
                fixed_len = bucket_len(int(enc["input_ids"].shape[1]), a.bucket)
                print("[len] 首个 shape=%d (bucket=%d)"
                      % (fixed_len, a.bucket), flush=True)
            enc, labels = pad_to_target(enc, labels, fixed_len, a.bucket, pad_id)
            enc = {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            labels = labels.to(a.device)
            raw_loss = supervised_loss(
                model, enc, labels, sparse=a.sparse_lm_head,
                x_weight=a.x_weight, x_tokens=a.x_tokens,
                y_weight=a.y_weight, y_tokens=a.y_tokens,
                x_weight_nonzero_only=a.x_weight_nonzero_only,
                y_weight_nonzero_only=a.y_weight_nonzero_only,
                think_weight=a.think_weight, w_weight=a.w_weight,
                x_weight_normalize=a.x_weight_normalize,
                tok=proc.tokenizer)
            loss = raw_loss / max(1, a.grad_accum)
            loss.backward()
            lv = float(raw_loss.detach())
            del enc, labels, raw_loss, loss
            ep_loss += lv
            nb += 1
            if (nb % max(1, a.grad_accum)) == 0:
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                opt_steps_ep += 1
                if (opt_steps_ep == 1 or (opt_steps_ep % max(1, a.log_every)) == 0
                        or nb >= len(rows)):
                    el = time.time() - t_ep
                    eta = el / max(1, nb) * max(0, len(rows) - nb)
                    pk = (a._gpu.max_memory_allocated() / 1e9) if a._gpu else 0.0
                    al = (a._gpu.memory_allocated() / 1e9) if a._gpu else 0.0
                    print("  ep%d step%d (mb=%d/%d) loss=%.4f gn=%.3f lr=%.2e "
                          "%.2fs/mb alloc=%.2f peak=%.2fGB vcache=%d/%d el=%.0fs eta=%.0fs"
                          % (epoch, gstep, nb, len(rows), ep_loss / max(1, nb), gn,
                             sched.get_last_lr()[0], el / max(1, nb), al, pk,
                             vcache_counts["hit"], vcache_counts["miss"], el, eta),
                          flush=True)
        if nb % max(1, a.grad_accum) != 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            gstep += 1

        dt = time.time() - t_ep
        if a._gpu:
            a._gpu.synchronize()
            _al = a._gpu.memory_allocated() / 1e9
            _rs = a._gpu.memory_reserved() / 1e9
            _pk = a._gpu.max_memory_allocated() / 1e9
        else:
            _al = _rs = _pk = 0.0
        # ⚠️ 不在 epoch 边界调用 torch.xpu.empty_cache()（会触发 0xC0000005 原生崩溃）
        d = out / ("lora_ep%d" % epoch)
        model.save_pretrained(str(d))
        model.save_pretrained(str(out / "lora"))
        torch.save(opt.state_dict(), str(out / "optimizer.pt"))
        torch.save(sched.state_dict(), str(out / "scheduler.pt"))
        state_path.write_text(json.dumps(dict(epoch=epoch + 1, steps=gstep,
                                            loss=ep_loss / max(1, nb),
                                            peak_gb=round(_pk, 3)), ensure_ascii=False),
                               encoding="utf-8")
        print("[ep%d] loss=%.4f  %d mb  %.0fs (%.2fs/mb)  alloc=%.2f reserved=%.2f peak=%.2fGB "
              "zero_hist=%d/%d  corrupt=%d  think_drop=%d  vcache=%d/%d -> %s"
              % (epoch, ep_loss / max(1, nb), nb, dt, dt / max(1, nb),
                 _al, _rs, _pk, n_zerohist, len(rows),
                 ep_stats["n_corrupt"], ep_stats["n_think_dropped"],
                 vcache_counts["hit"], vcache_counts["miss"], d),
              flush=True)

    meta = dict(model=a.model, dataset=a.dataset, n_samples=len(rows),
                n_sessions=len(by), epochs=a.epochs, start_epoch=start_epoch,
                batch=a.batch, grad_accum=a.grad_accum, lr=a.lr,
                weight_decay=a.weight_decay, warmup_ratio=a.warmup_ratio,
                n_history=a.n_history, lora_r=a.lora_r, lora_alpha=a.lora_alpha,
                lora_dropout=a.lora_dropout, mirror_prob=a.mirror_prob,
                hist_whole_dropout=a.hist_whole_dropout,
                hist_turn_dropout=a.hist_turn_dropout,
                vqa_jsonl=a.vqa_jsonl, n_vqa=len(vqa_rows), lr_floor=0.05,
                steps_per_epoch=steps_per_epoch, total_steps=total_steps,
                total_epochs=_total_ep,
                fixed_len=fixed_len, bucket=a.bucket,
                delta_checkpoints=a.delta_checkpoints, chunk_size=a.chunk_size,
                compile_layers=a.compile_layers,
                zero_hist_prob=a.zero_hist_prob,
                cont_zero_hist_prob=a.cont_zero_hist_prob,
                onset_zero_hist_prob=a.onset_zero_hist_prob,
                corrupt_hist_prob=float(getattr(a, "corrupt_hist_prob", 0.0) or 0.0),
                corrupt_hist_mode=str(getattr(a, "corrupt_hist_mode", "opposite")),
                think_weight=float(getattr(a, "think_weight", 1.0)),
                w_weight=float(getattr(a, "w_weight", 1.0)),
                x_weight=a.x_weight,
                x_tokens=a.x_tokens,
                x_weight_nonzero_only=bool(a.x_weight_nonzero_only),
                x_weight_normalize=bool(a.x_weight_normalize),
                y_weight=a.y_weight,
                y_tokens=a.y_tokens,
                y_weight_nonzero_only=bool(a.y_weight_nonzero_only),
                vision_cache_dir=a.vision_cache_dir,
                compile_delta=a.compile_delta, vision_cache=a.vision_cache,
                vision_cache_counts=vcache_counts,
                sparse_lm_head=a.sparse_lm_head, mem_frac=a.mem_frac, seed=a.seed,
                steps=gstep,
                protocol="g5_protocol native 6-section / 200ms|400ms / no telemetry")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print("[done] %.1fs steps=%d" % (time.time() - t_start, gstep), flush=True)


if __name__ == "__main__":
    main()
