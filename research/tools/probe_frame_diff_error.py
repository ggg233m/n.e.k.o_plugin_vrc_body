# -*- coding: utf-8 -*-
"""帧间信息对误差的贡献（2026-11-19 重做）：(prev,cur) vs (cur,cur) 的分通道 R²。

为什么重做：早先版本拿 pred_diff/hidden_diff 当「传递比」，但那两个量纲不同
（12x3 动作空间 vs 112x1024 token 空间），相除没有意义。
且 [cur,cur] 是训练分布外的输入，预测变化不能证明「用上了运动信息」。

正确判据：**同一批窗口，两种输入各算一遍分通道 R²**。
  - (cur,cur) 误差明显变大 => 帧间信息对预测有实质贡献
  - (cur,cur) 误差几乎不变 => 帧间信息没帮上忙

只报 vx / vz 两通道；omega 不报（vq 基准里 omega 头未训练，值无意义）。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\probe_frame_diff_error.py ^
        --dataset ...v6peak --weights fix_vq_raw\\dump\\vision_query_fold0.pt --n 256
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default=r"G:\vrc_recording\vrc_model\weights\GameScaling-0.8B-S3")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\frame_diff_err")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    import train_readout_s2 as S2
    from probe_s1_baselines import load_world_map, make_folds, numeric7
    from torch.utils.data import DataLoader
    from transformers import AutoProcessor, AutoModelForImageTextToText

    samples = T.build_index(Path(a.dataset), None)
    samples = [s for s in samples if int(np.asarray(s["mask"]).sum()) > 0]
    worlds = np.array([load_world_map(Path(a.dataset)).get(s["sid"], s["sid"]) for s in samples])
    folds = make_folds(worlds, 5, 0)
    te_worlds = set(list(folds[a.fold]))
    test_idx = [i for i, w in enumerate(worlds) if w in te_worlds]
    print("[data] test windows = %d (fold %d worlds=%s)"
          % (len(test_idx), a.fold, sorted(te_worlds)), flush=True)

    rng = np.random.default_rng(0)
    pick = rng.choice(len(test_idx), size=min(a.n, len(test_idx)), replace=False)
    recs = [samples[test_idx[i]] for i in sorted(pick)]

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()
    inner = getattr(model, "model", model)

    pt = torch.load(a.weights, weights_only=False)
    readout = S2.ArmModel("vision_query", num_dim=7, q_dim=256, n_query=4,
                          stop_hidden=64, use_stop=True)
    readout.load_state_dict(pt["state_dict"])
    readout.eval()

    # 训练折的数值旁路统计量（与 train_readout_s2 的 num_std 同口径）
    tr_idx = [i for i, w in enumerate(worlds) if w not in te_worlds]
    _hold = sorted(set(worlds[tr_idx].tolist()))[0]
    _inner = [i for i in tr_idx if worlds[i] == _hold]
    _tr = [i for i in tr_idx if worlds[i] != _hold]
    _num = np.stack([np.asarray(numeric7(samples[i]), np.float32) for i in _tr])
    NUM_MU = _num.mean(0)
    NUM_SD = _num.std(0) + 1e-8
    print("[num] train n=%d  mu=%s  sd=%s"
          % (len(_tr), np.round(NUM_MU, 3).tolist(), np.round(NUM_SD, 3).tolist()), flush=True)

    vtok = {}

    def _hook(mod, args, kwargs, out):
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            t = out.pooler_output
        elif hasattr(out, "last_hidden_state"):
            t = out.last_hidden_state
        else:
            t = out[0] if isinstance(out, (tuple, list)) else out
        vtok["feat"] = t.detach().float().cpu().numpy()

    inner.visual.register_forward_hook(_hook, with_kwargs=True)

    # ⚠️ 训练时数值旁路是**按训练折标准化**过的（num_std = (num - mu) / sd）。
    # 上面已算好 NUM_MU / NUM_SD（第 79-80 行），这里**不能重新赋值成 None**。
    def numvec(s):
        v = np.asarray(numeric7(s), np.float32)
        return (v - NUM_MU) / NUM_SD

    def run_one(s2):
        ds = T.PolicyDataset([s2], proc, 448 * 256, 448 * 256, training=False)
        dl = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=T.make_collate(proc, 448 * 256, 448 * 256),
                        num_workers=0)
        with torch.no_grad():
            for batch in dl:
                inner(**{k: v.to(a.device) for k, v in batch["inputs"].items()}, use_cache=False)
                f = vtok["feat"]
                arr = f if f.ndim == 3 else f[None, :, :]
                nv = torch.from_numpy(numvec(s2))[None, :]
                return readout(torch.from_numpy(arr), nv)[0].numpy()[0]

    P_base, P_same, A = [], [], []
    for i, r in enumerate(recs):
        s_same = dict(r)
        s_same["prev_img"] = r["img"]      # prev 换成 cur
        P_base.append(run_one(dict(r)))
        P_same.append(run_one(s_same))
        A.append(np.asarray(r["act"], np.float32)[:, :2])   # 只要 vx/vz
        if i % 32 == 0:
            print("  %d/%d" % (i, len(recs)), flush=True)

    Pb = np.asarray(P_base, np.float32)      # (n,12,3)
    Ps = np.asarray(P_same, np.float32)
    Aa = np.asarray(A, np.float32)           # (n,12,2)

    out = {}
    for ci, name in enumerate(["vx", "vz"]):
        a_true = Aa[:, :, ci]
        for tag, P in (("base", Pb), ("same", Ps)):
            p = P[:, :, ci]
            sse = float(((p - a_true) ** 2).sum())
            base_mean = float(a_true.mean())
            sst = float(((a_true - base_mean) ** 2).sum())
            out.setdefault(name, {})[tag] = dict(
                mse=float(((p - a_true) ** 2).mean()),
                r2=1.0 - sse / sst if sst > 0 else None)

    print()
    print("%-6s %12s %12s %10s" % ("chan", "R2(prev,cur)", "R2(cur,cur)", "delta"))
    for name in ("vx", "vz"):
        b = out[name]["base"]; s = out[name]["same"]
        print("%-6s %12.4f %12.4f %+10.4f"
              % (name, b["r2"], s["r2"], s["r2"] - b["r2"]))

    res = dict(n=len(recs), fold=a.fold, per_channel=out,
               note=("R2 基线 = 本批窗口自身均值（同一批窗口两种条件共用，",
                     "故 SST 相同，R2 差等价于 SSE 差）。omega 不报：vq 基准 omega 头未训练。"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "frame_diff_err.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[done] %s" % (Path(a.out) / "frame_diff_err.json"))


if __name__ == "__main__":
    main()