# -*- coding: utf-8 -*-
"""ω 符号实测核验（2026-11-20）。

配置里写「ω 正 = 右转」，但字段说明里又有「service 内部反号」，
所以必须用**实际的转向**核验一次。

做法：从录制里找一段持续转向的片段，同时取两个独立量：
  1. HMD 偏航角（hmd_frames.jsonl 的 rotation_xyzw 或 hmd.jsonl 的 R）
     -> 偏航角变化率，这是**独立于 AngularY 的物理真值**
  2. AngularY 原始值
  3. 数据集里算出来的 ω 标签

判据：若「偏航角减小（向左转）」时 ω 为正，则符号反了；
     若「偏航角增大（向右转）」时 ω 为正，则符号对。

注意坐标系：Y-up 偏航角 atan2(x, z) 增大 = 向右转。

用法::
    .venv_xpu\\Scripts\\python.exe research\\tools\\probe_omega_sign_check.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def yaw_of(q):
    """四元数 (x,y,z,w) -> Y-up 偏航角 atan2(x, z)。"""
    x, y, z, w = q
    # 把前向向量 (0,0,-1) 施加旋转，取 x,z 分量
    fx = 2.0 * (x * z + w * y)
    fz = 1.0 - 2.0 * (x * x + y * y)
    return np.arctan2(fx, -fz)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=r"G:\vrc_recording\vrc_model\dataset\m0_policy_448_v6peak")
    ap.add_argument("--root", default=r"G:\vrc_recording")
    ap.add_argument("--out", default=r".venv_xpu\runs\omega_sign")
    a = ap.parse_args(argv)

    import train_policy_lora as T
    from probe_s1_baselines import load_world_map

    K = -0.008953
    ds = Path(a.dataset)
    sess_ds = sorted(p for p in ds.iterdir() if p.is_dir())[0]
    # 数据集目录只有 policy_obs/labels；hmd_frames / avatar_params 在**原始录制**目录
    sess = Path(a.root) / sess_ds.name
    if not sess.exists():
        raise SystemExit("原始录制目录不存在: %s" % sess)
    print("[sess] dataset=%s  raw=%s" % (sess_ds.name, sess), flush=True)

    # 1) HMD 偏航角序列
    hmd_p = sess / "hmd_frames.jsonl"
    if not hmd_p.exists():
        raise SystemExit("没有 hmd_frames.jsonl")
    ts, yaws = [], []
    with hmd_p.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            q = d["hmd"]["rotation_xyzw"]
            if q == [0.0, 0.0, 0.0, 1.0]:      # 占位值，跳过
                continue
            ts.append(float(d["t"]))
            yaws.append(yaw_of(q))
    ts = np.asarray(ts)
    yaws = np.unwrap(np.asarray(yaws))
    print("[hmd] n=%d  span=%.1fs  yaw_range=%.1f deg"
          % (len(ts), ts[-1] - ts[0], np.degrees(yaws.max() - yaws.min())), flush=True)

    # 2) AngularY 原始序列
    ang_p = sess / "avatar_params.jsonl"
    ats, av = [], []
    with ang_p.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("name") == "AngularY":
                ats.append(float(d["t"]))
                av.append(float(d["value"]))
    ats = np.asarray(ats)
    av = np.asarray(av)
    print("[ang] n=%d  mean=%+.2f  abs_p90=%.1f" % (len(av), av.mean(), np.percentile(np.abs(av), 90)), flush=True)

    # 3) 对齐：对每个 AngularY 采样，算 HMD 偏航角速率（±0.1 s 中心差分）
    rows = []
    for t, v in zip(ats, av):
        if abs(v) < 50:            # 明显转向才看
            continue
        i = np.searchsorted(ts, t)
        if i < 5 or i >= len(ts) - 5:
            continue
        dt = ts[i + 5] - ts[i - 5]
        if dt <= 0:
            continue
        yaw_rate = np.degrees((yaws[i + 5] - yaws[i - 5]) / dt)   # deg/s，正=右转
        omega_cfg = -K * v                                        # 按配置换算
        rows.append((t, v, yaw_rate, omega_cfg))
    print("[pairs] n=%d（|AngularY|>=50）" % len(rows), flush=True)
    if not rows:
        raise SystemExit("没有足够的显著转向样本")

    arr = np.asarray([r[1:] for r in rows])
    ay, yaw_rate, om = arr[:, 0], arr[:, 1], arr[:, 2]
    print()
    print("=== 相关性（独立真值 = HMD 偏航角速率，正 = 右转）===")
    print("  corr(AngularY, yaw_rate) = %+.4f" % np.corrcoef(ay, yaw_rate)[0, 1])
    print("  corr(omega_cfg, yaw_rate) = %+.4f   <- 应显著为正" % np.corrcoef(om, yaw_rate)[0, 1])
    print()
    print("=== 方向一致率 ===")
    same = np.sign(om) == np.sign(yaw_rate)
    print("  omega 与 yaw_rate 同号: %.1f%%  (%d/%d)" % (100 * same.mean(), same.sum(), len(same)))
    print()
    print("=== 样例（前 5 个）===")
    for t, v, yr, o in rows[:5]:
        print("  t=%.2f  AngularY=%+7.1f  HMD_yaw_rate=%+7.2f deg/s  omega=%+.4f rad/s"
              % (t, v, yr, o))

    res = dict(session=sess.name, n_pairs=len(rows), K_used=K,
               corr_angularY_yawrate=float(np.corrcoef(ay, yaw_rate)[0, 1]),
               corr_omega_yawrate=float(np.corrcoef(om, yaw_rate)[0, 1]),
               sign_agreement=float(same.mean()),
               verdict=("SIGN_OK: omega>0 对应右转" if np.corrcoef(om, yaw_rate)[0, 1] > 0.5
                        else "SIGN_SUSPECT: 相关不足，符号或换算有误"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "omega_sign.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    print()
    print("[verdict] %s" % res["verdict"])


if __name__ == "__main__":
    main()