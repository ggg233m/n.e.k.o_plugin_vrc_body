# -*- coding: utf-8 -*-
"""精简版 SFT 训练脚本（2026-11-22）。

为什么重写：旧 train_sft_native.py 在同样输入下 forward 峰值 13.6~15 GB，
而一份逐行复刻的独立脚本只有 4.4 GB（peak 7.7 GB）。差异查了很久没定位，
这里按**已验证的 7.7 GB 配置**重写，去掉所有遗留调试代码。

默认使用 20 轮历史文本和最近 3 张历史图，开启冻结视觉特征缓存和选择性词表投影。
XPU 默认单独编译 Delta Rule 和周边 decoder，保留 9 层 DeltaNet 及全部全注意力层的梯度检查点。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\sft_train.py \\
        --dataset G:/.../m0_policy_448_v11rpos_v2 --n-train 50 --epochs 30
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import functools
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_text as AT
from gpu_accel import default_device, gpu_api
from sft_corpus import attach_history, build_messages

THINK_CLOSE = "\n\n</think>\n\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v11rpos_v2")
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--out", default=r".venv_xpu\runs\sft_clean")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--numeric-dropout", type=float, default=0.0,
                    help="当前帧卡片里 vz/omega/last_x 同时写成 `?` 的概率（intent/pitch 保留）。"
                         "用来堵「抄历史数值、不看画面」的 causal-confusion 捷径；建议 0.5")
    ap.add_argument("--start-lastx-dropout", type=float, default=0.0,
                    help="转弯起始样本（last_x==0 且 intent 非 STRAIGHT）专用的 last_x dropout。"
                         "设为 0.5 可逼模型去看 intent，而不是只靠惯性")
    ap.add_argument("--start-sym-weight", type=float, default=1.0,
                    help="转弯起始样本的**符号 token**（label[1]）额外权重。1=不加权")
    ap.add_argument("--mem-frac", type=float, default=0.90,
                    help="set_per_process_memory_fraction。batch=2 时 0.9 会 OOM，试 0.95")
    ap.add_argument("--grad-clip", type=float, default=1.0,
                    help="梯度裁剪阈值（裁剪前会打印 grad norm）")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=384,
                    help="chunk_gated_delta_rule 的 chunk 大小。实测 384 比默认 64 快 2.01x"
                         "（序列 1673），显存不变。<=0 表示用库默认")
    ap.add_argument("--bucket", type=int, default=128,
                    help="序列长度 pad 到该值的整数倍（0 = 不 pad）。"
                         "torch.compile 需要固定形状：不 pad 的话每个新长度都会完整重编译"
                         "（实测 2 层 224 s），并很快撞上 recompile_limit 静默退回 eager")
    ap.add_argument("--vision-cache", action=argparse.BooleanOptionalAction, default=True,
                    help="缓存冻结视觉编码器的特征，首次遇到样本时写盘")
    ap.add_argument("--sparse-lm-head", action=argparse.BooleanOptionalAction, default=True,
                    help="只在有效监督位置做词表投影")
    ap.add_argument("--split-npz", default="",
                    help="读固定划分的 npz（含 train/eval 键），保证各组用同一批样本")
    ap.add_argument("--stratify", action="store_true",
                    help="分层抽样：把「转弯起始」样本（last_x=0 且 intent 非 STRAIGHT）多抽一些。"
                         "这类样本只占 9.5%%，但 intent 只在这里起作用")
    ap.add_argument("--start-ratio", type=float, default=0.35,
                    help="分层抽样时转弯起始样本的目标占比")
    ap.add_argument("--use-intent", action="store_true",
                    help="在卡片里加 intent 字段（LEFT/STRAIGHT/RIGHT，从未来轨迹 hindsight 算）。"
                         "实测在转弯起始子集上把 X 的 R2 从 0.049 提到 0.380")
    ap.add_argument("--intent-horizon", type=int, default=5,
                    help="intent 的回看窗口（帧数，5 帧=1 秒）")
    ap.add_argument("--intent-thr", type=float, default=8.0,
                    help="intent 的方向阈值（度）")
    ap.add_argument("--lastx-dropout", type=float, default=0.0,
                    help="把卡片里的 last_x 置为 ? 的概率。运行时 last_x 是模型自己的上一步输出，"
                         "训练时做 dropout 可避免误差累积")
    ap.add_argument("--x-weight", type=float, default=1.0,
                    help="X 段 loss 权重（1=不加权）。实测 X 只占总 label token 的 4.6%%，"
                         "不加权时 X 的梯度被稀释 21 倍（loss 降一半但 X 完全不学）")
    # 2026-11-26：32 档下 X 可能是 3 token（`+15`/`-16`），所以 `>` + X(3) + Y(2) = 6。
    # 16 档时代是 4~5；改成 6 会把 Y 的第 2 位也纳入加权，略扩大 X/Y 段权重。
    # 2026-11-27：X 改 5 档后恒为 2 token（`+0`/`-2`），所以 `>` + X(2) + Y(2) = 5。
    ap.add_argument("--x-tokens", type=int, default=5,
                    help="label 起点起算的 X+Y 段 token 数。5 档下 X=2、Y=2，故默认 5")
    # 2026-11-26：20 轮历史时只用最后 K 轮留图，其余退化成纯文本（卡片+动作仍保留）。
    # 实测：20 轮全留图 = 4224 token，OOM；而 3 图与 6 图动作 100% 一致，
    # 说明历史图超过 3 张没有额外信息量，随轮数增值的是动作文本（惯性序列）。
    # -1 = 全部留图（旧行为）。
    ap.add_argument("--hist-img", type=int, default=3,
                    help="只给最后 K 轮历史留图，更早的轮次只用文本。-1=全留")
    # 2026-12-01：历史 action dropout（切断「照抄上一步」的捷径）。
    # 依据：历史 action 全替 0 -> 保持转 95.0% -> 5.8%；不给历史 -> 起转 1.9% -> 80.2%。
    # 两种方式混合：whole = 整段历史全丢；turn = 逐轮随机丢。
    ap.add_argument("--hist-action-dropout", type=float, default=0.0,
                    help="逐轮丢历史动作的概率（每轮独立）")
    ap.add_argument("--hist-whole-dropout", type=float, default=0.0,
                    help="整段历史动作全丢的概率（优先于逐轮）")
    # 2026-11-27：GOTO 子句标注（goal 进卡片 + 子句进 thinking）
    ap.add_argument("--goto-pack", type=str, default="",
                    help="answer_key_merged.json 路径；给了就挂 goal/think")
    # 2026-11-27：explore 现在是**默认行为**（未被 GOTO 覆盖的帧一律 goal=explore），
    # 由 _split_goto.npz 的采样比例控制数量，不再用概率开关。
    ap.add_argument("--explore-ratio", type=float, default=-1.0,
                    help="[已废弃] 保留仅为兼容旧命令行；explore 由划分控制")
    ap.add_argument("--fixed-len", type=int, default=2368,
                    help="首个桶的最小长度，超出后按 --bucket 向上取整，0 表示不设最小长度")
    ap.add_argument("--compile-layers", action=argparse.BooleanOptionalAction, default=None,
                    help="编译 decoder 周边计算，XPU 默认开启")
    ap.add_argument("--compile-delta", action=argparse.BooleanOptionalAction, default=None,
                    help="单独编译 XPU Delta Rule，cumsum 和矩阵乘交给 ATen，XPU 默认开启")
    ap.add_argument("--delta-checkpoints", type=int, default=9,
                    help="保留梯度检查点的 DeltaNet 层数，3 是快档，-1 表示全开")
    ap.add_argument("--n-history", type=int, default=20)
    ap.add_argument("--card-dropout", type=float, default=0.0)
    ap.add_argument("--balance", action="store_true", default=True)
    ap.add_argument("--no-balance", dest="balance", action="store_false")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=1, help="每 N 个 epoch 存一次")
    ap.add_argument("--stop-loss", type=float, default=-1.0,
                    help="epoch 平均 loss 低于此值时提前结束（<0 表示不启用）。"
                         "过拟合测试用 0.02 判断「已背下」")
    ap.add_argument("--resume", action="store_true",
                    help="从 <out>/lora 续训（只跑 --epochs 指定的轮数）")
    ap.add_argument("--start-epoch", type=int, default=0,
                    help="打印用的起始 epoch 编号（只影响日志）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    xpu = torch.device(args.device).type == "xpu"
    if args.compile_layers is None:
        args.compile_layers = xpu
    if args.compile_delta is None:
        args.compile_delta = xpu
    if args.compile_delta and not xpu:
        ap.error("--compile-delta 只支持 XPU")
    if args.delta_checkpoints < -1:
        ap.error("--delta-checkpoints 必须为 -1 或非负整数")
    return args


def pad_to_bucket(enc, bucket, pad_id, fixed_len=0):
    """把 batch 的序列维 pad 到 bucket 的整数倍。

    为什么需要：`torch.compile(dynamic=False)` 会把序列长度当作静态形状，
    每遇到一个新长度就完整重编译（实测 2 层 224 s）。数据集长度在 1200~1900 之间，
    会反复重编并很快撞上 dynamo 的 recompile_limit，之后**静默退回 eager**。
    分桶后只有 ~6 个不同形状，每桶编译一次即可命中 FX graph cache。

    只 pad 序列维（dim=1）的张量；pixel_values / image_grid_thw 不参与。
    """
    L = enc["input_ids"].shape[1]
    target = fixed_len if fixed_len >= L else ((L + bucket - 1) // bucket) * bucket
    n = target - L
    if n <= 0:
        return enc
    fills = {"input_ids": pad_id, "attention_mask": 0, "labels": -100,
             "mm_token_type_ids": 0}
    for k, fill in fills.items():
        v = enc.get(k)
        if v is None or not torch.is_tensor(v) or v.dim() != 2:
            continue
        p = torch.full((v.shape[0], n), fill, dtype=v.dtype, device=v.device)
        enc[k] = torch.cat([v, p], dim=1)
    return enc


def pick_train_stratified(samples, n, seed, start_ratio=0.35):
    """分层抽样：把「转弯起始」样本（last_x≈0 但 intent 非 STRAIGHT）多抽一些。

    为什么：这类样本只占全量 9.5%，但它们正是 intent 唯一起作用的地方
    （实测该子集上 仅历史 R2=0.049 -> 历史+intent R2=0.380）。
    若按自然比例抽，5000 条里只有约 475 条，信号太弱。

    start_ratio: 目标占比。0.35 表示让转弯起始样本占抽样的 35%。
    """
    rng = np.random.default_rng(seed)
    start_idx, other_idx = [], []
    for i, s in enumerate(samples):
        h = s.get("hist") or []
        lx = 0
        if h:
            t = (h[-1] or {}).get("act_text") or ""
            v = t.replace("<|action_start|>", "").strip().split(" ")[0]
            try:
                lx = int(v)
            except Exception:
                lx = 0
        if abs(lx) == 0 and s.get("intent") in ("LEFT", "RIGHT"):
            start_idx.append(i)
        else:
            other_idx.append(i)
    n_start_target = int(round(n * start_ratio))
    n_start = min(n_start_target, len(start_idx))
    n_other = min(n - n_start, len(other_idx))
    idx = np.concatenate([
        rng.choice(start_idx, size=n_start, replace=False),
        rng.choice(other_idx, size=n_other, replace=False)])
    rng.shuffle(idx)
    print("[strat] 转弯起始 %d/%d (%.1f%%)  pool=%d  其他 %d  pool=%d"
          % (n_start, len(idx), 100 * n_start / max(len(idx), 1),
             len(start_idx), n_other, len(other_idx)), flush=True)
    return idx


def pick_train(samples, n, balance, seed):
    """平衡采样：空动作 / 非空动作各占一半。"""
    rng = np.random.default_rng(seed)
    if not balance:
        idx = rng.choice(len(samples), size=min(n, len(samples)), replace=False)
        return np.sort(idx)
    empt, nonempt = [], []
    for i, s in enumerate(samples):
        aa = np.asarray(s["act"], np.float64)[:2]
        (empt if np.all(np.abs(aa) < 0.1) else nonempt).append(i)
    half = min(n // 2, len(empt), len(nonempt))
    idx = np.concatenate([rng.choice(empt, size=half, replace=False),
                          rng.choice(nonempt, size=half, replace=False)])
    rng.shuffle(idx)
    print("[balance] empty=%d nonempty=%d -> pick %d each"
          % (len(empt), len(nonempt), half), flush=True)
    return idx


def supervised_loss(model, enc, x_offsets, turn_starts, *, sparse, x_weight, x_tokens, symbol_weight):
    """沿用现有监督位置和加权分母，t 位置的 logits 预测 t+1 的标签。"""
    targets = enc["labels"][:, 1:]
    rows, positions = targets.ne(-100).nonzero(as_tuple=True)
    if rows.numel() == 0:
        raise ValueError("训练 batch 没有有效监督 token")
    inputs = {key: value for key, value in enc.items() if key != "labels"}
    if sparse:
        if targets.shape[0] == 1:
            logits = model(**inputs, logits_to_keep=positions, use_cache=False).logits[0]
        else:
            mask = torch.nn.functional.pad(targets.ne(-100), (0, 1), value=False)
            logits = model(**inputs, logits_to_keep=mask, use_cache=False).logits
    else:
        logits = model(**inputs, use_cache=False).logits[rows, positions]
    labels = targets[rows, positions]
    if x_weight <= 1.0:
        return torch.nn.functional.cross_entropy(logits.float(), labels), None

    # 转为 FP32 后再做加权求和，CE 本身保持原加权路径的 logits 精度。
    ce = torch.nn.functional.cross_entropy(logits, labels, reduction="none").float()
    weights = torch.ones_like(ce)
    x_mask = torch.zeros_like(ce, dtype=torch.bool)
    for row, offset in enumerate(x_offsets.tolist()):
        selected = (rows == row).nonzero(as_tuple=True)[0][offset:offset + x_tokens]
        weights[selected] = x_weight
        x_mask[selected] = True
        if turn_starts is not None and turn_starts[row]:
            weights[selected[:1]] *= symbol_weight
    loss = (ce * weights).sum() / weights.sum()
    return loss, ce[x_mask].mean() if bool(x_mask.any()) else None


def configure_decoder(model, args, scope):
    """在本次训练期间套用检查点策略和 XPU 编译路径。"""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    layers = model.get_base_model().model.language_model.layers
    delta_layers = [layer for layer in layers if hasattr(layer, "linear_attn")]
    keep = len(delta_layers) if args.delta_checkpoints == -1 else min(args.delta_checkpoints, len(delta_layers))
    positions = {i * len(delta_layers) // keep for i in range(keep)}
    for i, layer in enumerate(delta_layers):
        layer.gradient_checkpointing = i in positions

    original = mq.torch_chunk_gated_delta_rule
    scope.callback(setattr, mq, "torch_chunk_gated_delta_rule", original)
    core = inspect.unwrap(original) if args.compile_delta else original
    if args.chunk_size > 0:
        core = functools.partial(core, chunk_size=args.chunk_size)
    if args.compile_delta:
        from torch._inductor import lowering

        op = torch.ops.aten.cumsum.default
        old_lowering = lowering.lowerings[op]
        scope.callback(lowering.lowerings.__setitem__, op, old_lowering)

        def native_cumsum(x, axis=None, dtype=None, **kwargs):
            if x.get_device().type != "xpu":
                return old_lowering(x, axis, dtype, **kwargs)
            dim = kwargs.pop("dim", axis)
            return lowering.fallback_cumsum(x, dim=dim, dtype=dtype, **kwargs)

        # ATen 负责 cumsum 和 BMM，避开本机的 SplitScan 和 Triton BMM 编译错误。
        lowering.lowerings[op] = native_cumsum
        core = torch.compile(core, fullgraph=True, dynamic=False,
                             options={"max_autotune_gemm_backends": "ATEN"})

    if args.compile_layers:
        # 在 decoder 图之外调用 Delta Rule，保留核心自己的编译选项。
        @torch.compiler.disable
        def call_delta(*args, **kwargs):
            return core(*args, **kwargs)

        mq.torch_chunk_gated_delta_rule = call_delta
        for layer in layers:
            # 只替换 forward，PEFT 的参数名和存档结构保持原样。
            layer.forward = torch.compile(layer.forward, fullgraph=False, dynamic=False)
    else:
        mq.torch_chunk_gated_delta_rule = core
    print(f"[accel] compile_layers={args.compile_layers} compile_delta={args.compile_delta} "
          f"delta_checkpoints={keep}/{len(delta_layers)} sparse_lm_head={args.sparse_lm_head} "
          f"vision_cache={args.vision_cache}", flush=True)
    return keep


def vision_cache_namespace(model_dir, config):
    """区分发生过替换的模型权重，避免续训读取旧视觉特征。"""
    path = Path(model_dir)
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8"))
    digest.update(config.to_json_string().encode("utf-8"))
    if path.is_dir():
        for file in sorted(path.iterdir()):
            if file.is_file() and file.suffix in {".safetensors", ".bin", ".json"}:
                info = file.stat()
                digest.update(f"{file.name}:{info.st_size}:{info.st_mtime_ns}\n".encode("utf-8"))
    else:
        digest.update((getattr(config, "_commit_hash", None) or uuid4().hex).encode("utf-8"))
    return digest.hexdigest()[:24]


def cached_image_outputs(enc, image_counts, visual, cache_dir, device, counters):
    """按样本缓存，键包含实际预处理结果和图片顺序。"""
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    merged = []
    grids = enc["image_grid_thw"]
    pixels = enc.pop("pixel_values")
    token_counts = (grids.prod(-1) // visual.spatial_merge_size**2).tolist()
    pixel_counts = [int(grid.prod(-1).sum()) for grid in grids.split(image_counts)]
    for grid, pixel in zip(grids.split(image_counts), pixels.split(pixel_counts)):
        digest = hashlib.sha256(grid.contiguous().numpy().tobytes())
        digest.update(pixel.contiguous().numpy())
        file = cache_dir / (digest.hexdigest() + ".npy")
        try:
            packed = np.load(file, allow_pickle=False)
        except FileNotFoundError:
            with torch.no_grad():
                feature = visual(pixel.to(device, dtype=visual.dtype), grid_thw=grid.to(device)).pooler_output
            # BF16 原始位模式可以无损存盘。原子替换避免读到半写文件。
            packed = feature.detach().contiguous().view(torch.int16).cpu().numpy()
            temporary = file.with_suffix(f".{uuid4().hex}.npy")
            try:
                np.save(temporary, packed, allow_pickle=False)
                temporary.replace(file)
            finally:
                temporary.unlink(missing_ok=True)
            counters["miss"] += 1
        else:
            feature = torch.from_numpy(packed).view(torch.bfloat16).to(device)
            counters["hit"] += 1
        merged.append(feature)
    return {"image": BaseModelOutputWithPooling(
        pooler_output=torch.cat(merged).split(token_counts))}


def main(argv=None):
    args = parse_args(argv)
    with ExitStack() as scope:
        return train(args, scope)


def train(a, scope):
    import train_policy_lora as T
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model

    ds = Path(a.dataset)
    t0 = time.time()
    samples = T.build_index(ds, None)
    print("[data] %d windows  (%.1fs)" % (len(samples), time.time() - t0), flush=True)

    # Y（上下视角）：从 pitch_now 的**未来**差值算（act 里没有 pitch 列）。
    # 必须在 attach_history 之前，因为历史帧的 act_text 也要带 Y。
    t0 = time.time()
    from sft_corpus import attach_pitch_delta
    pst = attach_pitch_delta(samples)
    print("[pitch] %s  (%.1fs)" % (pst, time.time() - t0), flush=True)

    if a.n_history > 0:
        t0 = time.time()
        st = attach_history(samples, a.n_history)
        print("[hist] n=%d  %s  (%.1fs)" % (a.n_history, st, time.time() - t0), flush=True)

    # intent（2026-11-23）：从未来 1 秒轨迹 hindsight 算方向命令。
    # 实测价值集中在「转弯起始」子集：仅历史 R2=0.049 -> 历史+intent R2=0.380。
    if a.use_intent:
        t0 = time.time()
        from sft_corpus import attach_intent
        ist = attach_intent(samples, horizon=a.intent_horizon, thr_deg=a.intent_thr)
        print("[intent] horizon=%d thr=%.0fdeg  %s  (%.1fs)"
              % (a.intent_horizon, a.intent_thr, ist["dist"], time.time() - t0),
              flush=True)

    # GOTO（2026-11-27）：goal/think 的挂载在 build_cache() 里做（每 epoch 重抽变体），
    # 这里只做一次「包是否可用」的预检，早失败早报错。
    if a.goto_pack:
        from sft_goto import load_pack
        _pk = load_pack(a.goto_pack)
        print("[goto] pack loaded: %d unique frames" % len(_pk), flush=True)

    if a.split_npz:
        # 2026-11-23：读固定划分（保证 2x2 各组用同一批样本，可比）
        _sp = np.load(a.split_npz)
        tr_sel = _sp["train"][:a.n_train] if a.n_train > 0 else _sp["train"]
        print("[split] %s -> train=%d" % (a.split_npz, len(tr_sel)), flush=True)
    elif a.stratify:
        tr_sel = pick_train_stratified(samples, a.n_train, a.seed, a.start_ratio)
    else:
        tr_sel = pick_train(samples, a.n_train, a.balance, a.seed)
    print("[train] %d samples" % len(tr_sel), flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    IM_END = tok.encode("<|im_end|>", add_special_tokens=False)

    # ---- 1) 预处理：文本 + PIL 图（纯 CPU，不动 XPU）----
    def _is_turn_start(s):
        """转弯起始：上一帧 last_x==0 且 intent 非 STRAIGHT。"""
        h = s.get("hist") or []
        if not h:
            return False
        t = (h[-1] or {}).get("act_text") or ""
        v = t.replace("<|action_start|>", "").strip().split(" ")[0]
        return (AT.parse_x_token(v) == 0
                and s.get("intent") in ("LEFT", "RIGHT"))

    def prepare(i):
        s = samples[int(i)]
        # M1（2026-11-25）：转弯起始样本用**更高**的 lastx_dropout，
        # 逼模型不能只靠 last_x 的惯性、必须去看 intent。
        _lx_drop = (a.start_lastx_dropout
                    if (a.start_lastx_dropout > 0 and _is_turn_start(s))
                    else a.lastx_dropout)
        msgs, tgt = build_messages(s, n_history=a.n_history,
                                   card_dropout=a.card_dropout,
                                   lastx_dropout=_lx_drop,
                                   numeric_dropout=a.numeric_dropout,
                                   hist_img=a.hist_img,
                                   hist_action_dropout=a.hist_action_dropout,
                                   hist_whole_dropout=a.hist_whole_dropout)
        # 2026-11-26：**用完整模板渲染，让 chat template 自己注入 <think></think>**。
        #
        # 旧做法是 `continue_final_message=True` + 手工拼 THINK_CLOSE + ACTION_HEAD，
        # 把 think 块**硬编码成空**、prompt 停在 `<|action_start|` 的 `|` 上。
        # 后果（llama.cpp 实测暴露）：模型只学会「给定 `<|action_start|` 就输出 `>+0...`」，
        # **从未学会生成 `<think></think><|action_start|>` 这一段**。
        # 于是任何标准推理栈（llama.cpp / vLLM，模板只给到 `assistant\n`）都走不通，
        # 必须手工预填 think+action_start 才能出动作。
        #
        # GameScaling 模板的设计意图（见 chat_template.jinja 注释）：
        #   assistant 轮若不含 think => 自动注入空块 `<think>\n\n</think>\n\n`（只保结构）；
        #   `add_generation_prompt` **故意不注入**，留给推理时自由生成思考内容。
        # 所以正确做法是：把目标整段交给模板，label 覆盖「assistant 段全部」，
        # 模型就会学会「`assistant\n` 之后先输出 think 块、再输出 `<|action_start|>`」。
        # 2026-11-27：**thinking 填子句文本**。
        # 模板逻辑（chat_template.jinja L85）：assistant content 里若已含 `<think>`，
        # 模板**原样保留不再注入**；否则注入空块。所以这里把 think 前置即可。
        # 注意 `tgt` 本身保持纯动作串不变 —— 下游评测按 `tgt[len(ACTION_START):]` 解析。
        _think = (s.get("think") or "").strip()
        _tgt_full = ("<think>%s</think>\n\n%s" % (_think, tgt)) if _think else tgt
        full_msgs = msgs[:-1] + [{"role": "assistant", "content": _tgt_full}]
        full_text = proc.apply_chat_template(full_msgs, tokenize=False,
                                             add_generation_prompt=False)
        images = []
        for m in msgs:
            if m["role"] != "user":
                continue
            c = m["content"]
            # 2026-11-26：`--hist-img` 让较早的历史轮退化成**纯字符串** content，
            # 这里必须跳过 str，否则 `part.get` 会抛 AttributeError。
            if isinstance(c, str):
                continue
            for part in c:
                if part.get("type") == "image":
                    images.append(Image.open(part["image"]).convert("RGB"))
        # label 不再单独返回 —— 由 make_batch 从渲染后的 token 序列里
        # 「最后一个 `<|im_start|>assistant\n` 之后」切出来。
        return full_text, images, tgt

    # 2026-11-27：CACHE 构建包成函数，**每 epoch 重建一次**。
    # 原因：GOTO 的 goal 变体按 (goto_seg, epoch) 选，重建才能让模型每个 epoch
    # 见到同一段的不同说法。实测重建 6152 条约 5.4 分钟，相对 2.5 小时/epoch 是 3.6%。
    def build_cache(epoch: int = 0):
        if a.goto_pack:
            from sft_goto import attach_goto
            attach_goto(samples, a.goto_pack, epoch=epoch, verbose=False)
        return [prepare(i) for i in tr_sel]

    t0 = time.time()
    CACHE = build_cache(0)
    print("[prep] %d samples  (%.1fs)" % (len(CACHE), time.time() - t0), flush=True)

    # ---- 2) labels：从序列末尾倒推答案段 ----
    def label_positions(n_total, body_text):
        """只在「动作体 + <|im_end|>」上算 loss。

        ⚠️ 2026-11-22 关键修复：**不能把 `<|im_end|>` 剥掉**。
        旧逻辑 `while ans[-1] in (198, 201, IM_END[0]): ans.pop()` 会把 im_end 一起剥掉，
        导致模型**从未学过「输出 im_end 停止」** —— 实测自由生成时它会把
        `"0 0 0 ;  ;  ;  ; ..."` 一路续写到 max_new，loss 0.39 却在推理端完全崩。
        现在只剥尾部的换行/空格，保留 im_end，让模型学会「答案体结束就该收尾」。
        """
        # 2026-11-24：label 必须以 `>`（`<|action_start|>` 的最后一个 token）**开头**。
        # 因为 make_batch 是把 `[`>`] + body_ids` 手工拼到 prompt 后面的，
        # prompt 结束于 `'|'`，模型要生成的第一个 token 就是 `'>'`。
        # 若 label 从 body 开始（不含 `'>'`），模型永远学不到输出它，
        # 推理时会从 `'|'` 直接跳到数字 —— 这正是之前符号准确率 0.7% 的成因。
        body_ids = [LAST_ID_G] + tok.encode(body_text, add_special_tokens=False)
        ans = list(body_ids)
        while ans and ans[-1] in (198, 201):      # 只剥换行/空格，**保留 im_end**
            ans.pop()
        n_tail = len(body_ids) - len(ans)
        start = n_total - n_tail - len(ans)
        lab = [-100] * n_total
        if start >= 0 and start + len(ans) <= n_total:
            lab[start:start + len(ans)] = ans
        return lab

    out_dir = Path(a.out)

    vision_cache_counts = {"hit": 0, "miss": 0}

    # 2026-11-26：不再手工拼 `[`>`] + body_ids`。整条（含目标 assistant 轮）由
    # chat template 一次渲染，label 从「最后一个 `<|im_start|>assistant\n` 之后」切出。
    # 这样模型学会生成 `<think></think><|action_start|>...`，标准推理栈可直接用。
    _ASST_MARKER = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    LAST_ID_G = tok.encode(AT.ACTION_START[-1], add_special_tokens=False)[0]  # 仅供旧代码引用
    # make_batch 把「X 在 label 内的偏移」写进这里，训练循环读它来加权 X 段。
    # （不能塞进 enc：`model(**enc)` 会把它当未知 kwarg。）
    BATCH_META = {}

    def make_batch(pos_list):
        # 注：转弯起始标记在训练循环里算（见 START_FLAG），此处不再重复。
        texts, imgs, tails = [], [], []
        for p in pos_list:
            full_text, images, bodytail = CACHE[int(p)]
            texts.append(full_text)
            imgs.append(images)
            tails.append(bodytail)
        # ① 整条（含目标）一次进 processor —— 图片占位符与目标段同源，不会错位。
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        if a.vision_cache and not a.dry_run and "pixel_values" in enc:
            enc["mm_encoder_outputs"] = cached_image_outputs(
                enc, [len(images) for images in imgs], visual, visual_cache_dir,
                a.device, vision_cache_counts)
        ids, am = enc["input_ids"], enc["attention_mask"]
        lab = torch.full_like(ids, -100)
        _mk = _ASST_MARKER
        _n_mk = len(_mk)
        # 2026-11-26：**X 段在 label 里的偏移**（从 label 起点算起）。
        # label 现在是 `<think>\n\n</think>\n\n<|action_start|>X Y Z ; ...`，
        # X 不在 label 开头！旧代码用 `_idx[:x_tokens]` 取前 N 个 token 加权，
        # 结果加在 think 块上（恒定文本，CE≈0），实测 X_loss=0.0001、总 loss=0.09。
        # 正确做法：找到 `<|action_start|>` 在 label 内的结束位置，X 从那里开始。
        # ⚠️ 必须用 `ACTION_START[:-1]`（到 `|` 为止，5 token）匹配，不能用完整 6 token：
        # `>` 会与 X 的符号合并成 `>+` / `>-`（单个 token），完整 6 token 永远匹配不上。
        # 这正是 2026-11-24 修 label 边界时踩过的同一个坑。
        _AS_IDS = tok.encode(AT.ACTION_START[:-1], add_special_tokens=False)
        _n_as = len(_AS_IDS)
        X_OFF = torch.zeros(ids.shape[0], dtype=torch.long)
        for b in range(ids.shape[0]):
            Lx = int(am[b].sum())
            row = ids[b, :Lx].tolist()
            # 从后往前找最后一个 `<|im_start|>assistant\n`，label 从其后开始
            _pos = -1
            for j in range(Lx - _n_mk, -1, -1):
                if row[j:j + _n_mk] == _mk:
                    _pos = j + _n_mk
                    break
            if _pos < 0:
                raise AssertionError("sample %d: 找不到 assistant marker" % b)
            _end = Lx
            # 末尾的换行（模板在 `<|im_end|>` 后加的 `\n`）不算 label ——
            # 推理时遇到 `<|im_end|>` 就停，这个换行永远不会被生成。
            while _end > _pos and row[_end - 1] in (198, 201):
                _end -= 1
            lab[b, _pos:_end] = ids[b, _pos:_end]
            # 在 label 区间内找 `<|action_start|>`，X 紧随其后
            _off = -1
            for j in range(_pos, _end - _n_as + 1):
                if row[j:j + _n_as] == _AS_IDS:
                    _off = (j + _n_as) - _pos
                    break
            if _off < 0:
                raise AssertionError(
                    "sample %d: label 内找不到 <|action_start| 前缀（label=%r）"
                    % (b, tok.decode(row[_pos:_end])[:80]))
            X_OFF[b] = _off
        enc["labels"] = lab
        BATCH_META["x_off"] = X_OFF
        if a.bucket and a.bucket > 0:
            enc = pad_to_bucket(enc, a.bucket, tok.pad_token_id or 0,
                                fixed_len=a.fixed_len)
        return {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in enc.items()}

    if a.dry_run:
        enc = make_batch([0])
        print("[dry-run] L=%d keys=%s" % (enc["input_ids"].shape[1], sorted(enc.keys())), flush=True)
        return

    # ---- 3) 模型 + LoRA + 梯度检查点（已验证 7.72 GB 的配置）----
    # 2026-11-23：**限制分配器预留量**。
    # 不加这一行时，实测 reserved 会涨到 24.99 GB（物理只有 16.71 GB），
    # 超出部分溢出到共享系统内存，然后 driver 在长跑后报
    # `UR_RESULT_ERROR_UNKNOWN`（多次复现：ep1~ep11 随机崩）。
    # 设 fraction=0.9 后 reserved 稳定在 9.36 GB、free 6.40 GB，60 步零增长、不崩。
    # 2026-11-25：改成可配置（默认 0.9）。batch=2 时 0.9 只给 14.00 GB 上限，
    # 实测 OOM（已分配 10.27 + 申请 3.32 = 13.6 GB，余量仅 0.4）。
    # 提到 0.95 可把上限升到 14.78 GB。注意别设 1.0：留一点给驱动/系统。
    gpu = gpu_api(a.device)
    if gpu is None:
        raise SystemExit("--device %s 不可用：训练需要 CUDA 或 XPU" % a.device)
    try:
        gpu.set_per_process_memory_fraction(a.mem_frac)
        print("[gpu] memory_fraction=%.2f -> %.2f GB 上限"
              % (a.mem_frac, a.mem_frac * gpu.mem_get_info()[1] / 1e9), flush=True)
    except Exception as _e:
        print("[gpu] set_per_process_memory_fraction 不可用: %s" % str(_e)[:80], flush=True)
    gpu.empty_cache()
    gpu.reset_peak_memory_stats()
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.gradient_checkpointing_enable()
    model.requires_grad_(False)
    # 2026-11-22：**去掉 in_proj_a / in_proj_b**。
    # 实测它们的 weight 是 (16, 1024)——输出只有 16 维；用 r=16 做 LoRA 等于
    # 让 lora_B 变成 (16,16)，rank 等于输出维度，属于退化情形。
    # 跑满第 1 个 epoch 后在第 2 个 epoch 触发
    # `UR_RESULT_ERROR_UNKNOWN`（level_zero backend failed）。
    # 它们只是 gating 的 scale/bias（16 通道），去掉对表达力影响极小。
    tgt_mods = ["in_proj_qkv", "in_proj_z", "out_proj",
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]
    # 2026-11-22：**每 epoch 重启一次进程**。实测同一进程跑到第 2 个 epoch 的
    # backward 时，Level-Zero 驱动会报 `UR_RESULT_ERROR_UNKNOWN`（第 1 个 epoch 完整跑完、
    # 显存稳定在 8.03 GB，所以不是泄漏，是驱动的长时运行缺陷）。
    # 用 --resume 从 <out>/lora 续训即可绕开。
    _ck = out_dir / "lora"
    if a.resume and (_ck / "adapter_model.safetensors").exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(_ck), is_trainable=True)
        print("[resume] %s" % _ck, flush=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=a.lora_r, lora_alpha=a.lora_r * 2, lora_dropout=0.05, bias="none",
            target_modules=tgt_mods, task_type="CAUSAL_LM"))
    model.enable_input_require_grads()
    model.train()
    params = [param for param in model.parameters() if param.requires_grad]
    n_tr = sum(param.numel() for param in params)
    print("[model] LoRA r=%d  trainable=%.2fM  ckpt=%s  alloc=%.2f GB"
          % (a.lora_r, n_tr / 1e6, model.is_gradient_checkpointing,
             gpu.memory_allocated() / 1e9), flush=True)

    base_model = model.get_base_model()
    visual = base_model.model.visual
    if a.vision_cache:
        if any(param.requires_grad for param in visual.parameters()):
            raise ValueError("视觉特征缓存要求 ViT 和 merger 全冻结")
        visual_cache_dir = out_dir / "vision_cache" / vision_cache_namespace(a.model, base_model.config)
        visual_cache_dir.mkdir(parents=True, exist_ok=True)
    delta_checkpoints = configure_decoder(model, a, scope)

    # 实测（compile + 视觉缓存之上）：892 -> 874 ms（+2.0%）。
    # 不能用 fused=True：`_fused_adam` 调用的 `torch._fused_adamw_` 是 CUDA 专用原生算子，
    # XPU 上不存在，会 fallback 到一条要求 fp64 的路径，而 A770 不支持 fp64
    # （fp32/bf16/fp16 三种参数 dtype 全都报 "Required aspect fp64 is not supported"）。
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, foreach=True)
    rng = np.random.default_rng(a.seed)

    for ep in range(a.epochs):
        # 每个 epoch 重抽 goal 变体（段内一致），然后重建 CACHE。
        if a.goto_pack and ep > 0:
            _t_re = time.time()
            CACHE = build_cache(ep)
            print("[cache] ep%d rebuilt in %.0fs" % (ep, time.time() - _t_re), flush=True)
        order = rng.permutation(len(CACHE))
        # 2026-12-02：标量累加器改为 GPU 张量，避免每步 GPU->CPU 同步。
        acc_t = torch.zeros((), dtype=torch.float32, device=a.device)
        x_acc_t = torch.zeros((), dtype=torch.float32, device=a.device)
        gn_acc_t = torch.zeros((), dtype=torch.float32, device=a.device)
        gn_max_t = torch.zeros((), dtype=torch.float32, device=a.device)
        nb = 0
        x_nb = 0    # X 段未加权 ce 的累加（单独观察 X 是否在学）
        t_ep = time.time()
        for s0 in range(0, len(order), a.batch):
            pos = order[s0:s0 + a.batch]
            # M2：本 batch 每个位置是否属于「转弯起始」（供符号 token 加权）
            START_FLAG = ([_is_turn_start(samples[int(tr_sel[int(p)])]) for p in pos]
                          if a.start_sym_weight > 1.0 else None)
            enc = make_batch(pos)
            loss, x_loss = supervised_loss(
                model, enc, BATCH_META["x_off"], START_FLAG,
                sparse=a.sparse_lm_head, x_weight=a.x_weight,
                x_tokens=a.x_tokens, symbol_weight=a.start_sym_weight)
            # 2026-12-02：**不在每步做 GPU->CPU 同步**。
            # 旧代码每步 3 次 float(...)：loss / x_loss / grad_norm，每次都要求
            # GPU 排空，实测 3 次约 60-120 ms。改成把标量留在 GPU 上累加，
            # 每 25 步（打印时）才同步一次。
            if x_loss is not None:
                x_acc_t = x_acc_t + x_loss.detach()
                x_nb += 1
            lv_t = loss.detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # 2026-11-25：**记录裁剪前的 grad norm**。K 组 loss 从 ep1 的 0.364
            # 一路涨到 ep3 的 0.647，是训练发散（不是过拟合）。要判断是梯度爆炸
            # 还是 lr 太大，必须看 grad norm 的量级与趋势。
            _gn_t = torch.nn.utils.clip_grad_norm_(params, a.grad_clip)
            gn_acc_t = gn_acc_t + _gn_t.detach()
            gn_max_t = torch.maximum(gn_max_t, _gn_t.detach())
            opt.step()
            del enc, loss, x_loss
            acc_t = acc_t + lv_t
            nb += 1
            if nb % 25 == 0:
                # 这里才同步（每 25 步一次，而不是每步三次）
                _acc = float(acc_t) / nb
                _xacc = float(x_acc_t) / max(x_nb, 1)
                _gn = float(gn_acc_t) / nb
                _el = time.time() - t_ep
                _eta = _el / nb * (len(order) / a.batch - nb)
                print("  ep%d step%d  loss=%.4f  X_loss=%.4f  gnorm=%.3f  %.1f s/step  elapsed=%.0fs  eta=%.0fs"
                      % (ep + a.start_epoch, nb, _acc, _xacc, _gn, _el / nb, _el, _eta), flush=True)
        dt = time.time() - t_ep
        gpu.synchronize()
        _al = gpu.memory_allocated() / 1e9
        _rs = gpu.memory_reserved() / 1e9
        _pk = gpu.max_memory_allocated() / 1e9
        _fr = gpu.mem_get_info()[0] / 1e9
        # 2026-11-23：**不要在这里 empty_cache()**。实测 epoch 边界调用后，
        # 下一个 epoch 第一次 backward 就原生崩溃 0xC0000005。
        # 移除后 6 epoch 连跑零崩溃（过拟合测试 8/8 全对）。
        _rs2 = gpu.memory_reserved() / 1e9
        _fr2 = gpu.mem_get_info()[0] / 1e9
        # 2026-12-02：累加器是 GPU 张量，这里统一取回一次
        _acc_ep = float(acc_t) / max(nb, 1)
        _xacc_ep = float(x_acc_t) / max(x_nb, 1)
        _gn_ep = float(gn_acc_t) / max(nb, 1)
        _gnmax_ep = float(gn_max_t)
        print("[ep%d] loss=%.4f  X_loss=%.4f  gnorm(mean/max)=%.3f/%.3f  %d steps  %.0fs  (%.1f s/step)  "
              "alloc=%.2f reserved=%.2f->%.2f peak=%.2f free=%.2f->%.2f GB"
              % (ep + a.start_epoch, _acc_ep, _xacc_ep,
                 _gn_ep, _gnmax_ep, nb, dt, dt / max(nb, 1),
                 _al, _rs, _rs2, _pk, _fr, _fr2), flush=True)
        if a.ckpt_every > 0 and (ep + 1) % a.ckpt_every == 0:
            # 2026-11-25：**逐 epoch 存到独立目录**。K 组只存一个 `lora/` 目录，
            # ep2 退化后 ep1 的权重已被覆盖，无法回滚。
            d = out_dir / ("lora_ep%d" % (ep + a.start_epoch))
            d.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(d))
            print("  [ckpt] %s" % d, flush=True)
        if a.stop_loss > 0 and _acc_ep < a.stop_loss:
            print("[early-stop] loss %.4f < %.4f at ep%d"
                  % (_acc_ep, a.stop_loss, ep), flush=True)
            break

    if a.vision_cache:
        print(f"[vision-cache] {vision_cache_counts}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "lora"))
    (out_dir / "meta.json").write_text(json.dumps(dict(
        dataset=str(a.dataset), n_train=int(len(CACHE)), epochs=a.epochs,
        batch=a.batch, lr=a.lr, lora_r=a.lora_r, n_history=a.n_history,
        card_dropout=a.card_dropout, balance=bool(a.balance), hist_img=a.hist_img,
        vision_cache=a.vision_cache, sparse_lm_head=a.sparse_lm_head,
        compile_layers=a.compile_layers, compile_delta=a.compile_delta,
        delta_checkpoints=delta_checkpoints, chunk_size=a.chunk_size,
        bucket=a.bucket, fixed_len=a.fixed_len, vision_cache_counts=vision_cache_counts),
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] %s" % (out_dir / "lora"), flush=True)


if __name__ == "__main__":
    main()
