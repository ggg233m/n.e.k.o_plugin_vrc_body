# -*- coding: utf-8 -*-
"""帧间信息诊断：[cur, cur] vs [prev, cur]（2026-11-19）。

问：训好的读出到底有没有用上帧间差异？

做法：只对少量窗口重跑 ViT 前向，得到两组 token：
  A. 真实 (prev, cur)   -> pred_base
  B. 把 prev 换成 cur   -> pred_same  （帧间差异归零）
若 pred_same ≈ pred_base，说明模型没用帧间差异。

为什么必须重跑 ViT：缓存是 vision_tokens_fp16_v1:112x1024:video2frames，
两帧已由 Conv3d(temporal_patch_size=2) 合成一组 token，token 层无法分离单帧。

成本：默认 256 窗 x 2 组 = 512 次前向，约 512 x 0.12 s ≈ 1 分钟。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_frame_diff_usage.py ^
        --dataset G:\\...\\m0_policy_448_v6peak --n 256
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
    ap.add_argument("--weights", required=True, help="vision_query_foldN.pt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--out", default=r".venv_xpu\runs\frame_diff")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    import train_readout_s2 as S2
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    samples = T.build_index(Path(a.dataset), None)
    samples = [s for s in samples if int(np.asarray(s["mask"]).sum()) > 0]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(samples), size=min(a.n, len(samples)), replace=False)
    recs = [samples[i] for i in pick]
    print("[data] %d windows" % len(recs), flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager")
    model.to(a.device)
    model.eval()
    inner = getattr(model, "model", model)

    # 读出
    pt = torch.load(a.weights, weights_only=False)
    readout = S2.ArmModel("vision_query", num_dim=7, q_dim=256, n_query=4,
                          stop_hidden=64, use_stop=True)
    readout.load_state_dict(pt["state_dict"])
    readout.eval()
    an = pt.get("act_norm")

    # vision_query 读的是**视觉 token (112,1024)**，不是末位 hidden。
    # 用 forward hook 抓视觉塔输出（与抽取缓存的路径一致）。
    vtok = {}

    def _hook(mod, args, kwargs, out):
        # 视觉塔返回 BaseModelOutputWithPooling，不是 tensor
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            t = out.pooler_output
        elif hasattr(out, "last_hidden_state"):
            t = out.last_hidden_state
        elif isinstance(out, (tuple, list)):
            t = out[0] if hasattr(out[0], "detach") else out[0].last_hidden_state
        else:
            t = out
        vtok["feat"] = t.detach().float().cpu().numpy()

    _vc = inner.visual
    _h = _vc.register_forward_hook(_hook, with_kwargs=True)

    def encode(s2):
        """单窗口 -> 视觉 token (112,1024)"""
        ds = T.PolicyDataset([s2], proc, 448 * 256, 448 * 256, training=False)
        from torch.utils.data import DataLoader
        dl = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=T.make_collate(proc, 448 * 256, 448 * 256),
                        num_workers=0)
        with torch.no_grad():
            for batch in dl:
                inner(**{k: v.to(a.device) for k, v in batch["inputs"].items()},
                       use_cache=False)
                f = vtok["feat"]
                return f[0] if f.ndim == 3 else f

    num_dim = 7

    def numvec(s):
        """与训练一致的 7 维数值旁路：wp2 + topo3 + body2（无 mode）。"""
        wp = s.get("wp") or (0.0, 0.0)
        topo = s.get("topo") or (0.0, 0.0, 0.0)
        body = s.get("body") or (0.0, 0.0)
        v = [float(wp[0]), float(wp[1])] + [float(x) for x in list(topo)[:3]] + \
            [float(body[0]), float(body[1])]
        return np.asarray(v, np.float32)

    def predict_from_hidden(h):
        """h 现在是视觉 token (112,1024)。"""
        arr = np.asarray(h, np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        hv = torch.from_numpy(arr)
        with torch.no_grad():
            return readout(hv, nv_t)[0].numpy()[0]

    h_diffs, p_diffs, base_preds = [], [], []
    for i, r in enumerate(recs):
        s_base = dict(r)
        s_same = dict(r)
        s_same["prev_img"] = r["img"]          # 关键：prev 换成 cur
        hb = encode(s_base)
        hs = encode(s_same)
        nv = numvec(r)
        nv_t = torch.from_numpy(nv)[None, :]
        pb = predict_from_hidden(hb)
        ps = predict_from_hidden(hs)
        h_diffs.append(float(np.abs(hb - hs).max()))
        p_diffs.append(float(np.abs(pb - ps).max()))
        base_preds.append(float(np.abs(pb[:, :2]).mean()))
        if i % 32 == 0:
            print("  %d/%d  max|h_diff|=%.3f  max|pred_diff|=%.4f"
                  % (i, len(recs), h_diffs[-1], p_diffs[-1]), flush=True)

    hd = np.asarray(h_diffs)
    pd = np.asarray(p_diffs)
    bp = np.asarray(base_preds)
    out = dict(
        n=len(recs),
        hidden_abs_diff=dict(mean=float(hd.mean()), p50=float(np.percentile(hd, 50)),
                             p95=float(np.percentile(hd, 95)), max=float(hd.max())),
        pred_abs_diff=dict(mean=float(pd.mean()), p50=float(np.percentile(pd, 50)),
                           p95=float(np.percentile(pd, 95)), max=float(pd.max())),
        pred_scale=dict(mean=float(bp.mean())),
        ratio_pred_over_pred_scale=float(pd.mean() / (bp.mean() + 1e-8)),
        ratio_pred_over_hidden=float(pd.mean() / (hd.mean() + 1e-8)),
        note=("[cur,cur] 把帧间差异归零。hidden 差大=ViT 敏感；pred 差大=读出也受其影响。",
              "pred_scale 是 |pred vx/vz| 的均值，作为动作块本身的量级参考。"))
    print()
    print("[result] hidden max|diff| mean=%.4f p50=%.4f p95=%.4f"
          % (hd.mean(), np.percentile(hd, 50), np.percentile(hd, 95)))
    print("[result] pred   max|diff| mean=%.4f p50=%.4f p95=%.4f"
          % (pd.mean(), np.percentile(pd, 50), np.percentile(pd, 95)))
    print("[result] pred_scale mean=%.4f   pred_diff/pred_scale=%.3f   pred_diff/hidden_diff=%.4f"
          % (bp.mean(), out["ratio_pred_over_pred_scale"], out["ratio_pred_over_hidden"]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "frame_diff.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    print("[done] %s" % (Path(a.out) / "frame_diff.json"))


if __name__ == "__main__":
    main()