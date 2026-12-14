# -*- coding: utf-8 -*-
"""闭环 bridge 实时版（2026-12-02）。

全部复用训练侧实现，不重写：
  * 图像：原始左目 1080x606 -> to_policy_rgb(rgb, 448, 256)
  * 朝向：build_policy_dataset.yaw_from_quat
  * omega：build_policy_dataset.omega_now_causal
  * 卡片 / prompt：sft_corpus.build_messages
  * 转向：send_turn(correction_deg)，单位度（service._navigator_send_turn 同款）

两种用法：
  --check-image N   验证图像管线：从 L.mp4 解码第 i 帧 -> to_policy_rgb
                    -> 与训练用的 images/<i>_L.jpg 对比。这是「坑 3」的离线自检。
  --live            实时闭环（需要注入 frame_source / send_turn / send_axes）
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "tools"))

import numpy as np

import action_text as AT
from build_policy_dataset import to_policy_rgb, policy_geometry, POLICY_SIZE  # 复用


def make_card(vz: float, omega: float, last_x: str, pitch: str, goal: str) -> str:
    """与 sft_card.build_card 字段顺序完全一致（不参与 dropout）。"""
    def f2(v):
        v = float(v or 0.0)
        return 0.0 if abs(v) < 5e-3 else v
    parts = ["vz=%.2f" % f2(vz), "omega=%.2f" % f2(omega), "last_x=%s" % last_x]
    if goal:
        parts.append("goal=%s" % goal)
    parts.append("pitch=%s" % pitch)
    return "[self] " + " ".join(parts)


class HistoryBuffer:
    """20 轮滚动历史，元素结构与 sft_corpus.attach_history 产物一致。"""

    def __init__(self, n: int = 20):
        self.n = n
        self.buf = deque(maxlen=n)

    def push(self, img_policy: np.ndarray, act_text: str, card: str):
        self.buf.append(dict(img=img_policy, act_text=act_text, card=card))

    def last_x(self) -> str:
        if not self.buf:
            return "?"
        s = (self.buf[-1] or {}).get("act_text") or ""
        s = s.replace("<|action_start|>", "").strip()
        if not s:
            return "?"
        v = AT.parse_x_token(s.split(" ")[0])
        return "?" if v is None else AT.format_x(v)

    def padded(self) -> list:
        cur = list(self.buf)
        if not cur:
            return []
        if len(cur) >= self.n:
            return cur[-self.n:]
        return [cur[0]] * (self.n - len(cur)) + cur


def x_to_deg(x: int, step_deg: float = 5.0) -> float:
    """X 档位 -> 累计偏航角（度）。1 档 = 5 度，与 action_text.X_STEP_RAD 一致。"""
    return float(x) * step_deg


def check_image_pipeline(sid: str, n_frames: int, video: str = "L.mp4"):
    """从原始 mp4 解码 -> to_policy_rgb -> 与训练用的 img_L.jpg 对比。

    为什么这条能证明等价：训练图像是 ffmpeg 用 crop+scale+pad 生成的，
    to_policy_rgb 是 Python 侧同一套几何。若两者一致，说明实时链路只差解码源。
    """
    import cv2

    raw = Path(r"G:/vrc_recording") / sid
    ds = Path(r"G:/vrc_recording/vrc_model/dataset/m0_policy_448_v11rpos_v2") / sid
    vp = raw / video
    if not vp.exists():
        print("RESULT 找不到 %s" % vp)
        return
    obs = [__import__("json").loads(l) for l in (ds / "policy_obs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        print("RESULT cv2 打不开 %s" % vp)
        return
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("RESULT 视频 %s 共 %d 帧" % (video, n_total))
    print("RESULT 采样 %d 帧做对比" % n_frames)

    # 均匀采样（2026-12-02：原写法 obs[::step][:N] 只取到前 N 段，
    # 因为 step 是按总数算的，实际取的是前 n_frames*step 条范围内的等间隔）
    if len(obs) <= n_frames:
        picked = obs
    else:
        idxs = np.linspace(0, len(obs) - 1, n_frames).round().astype(int)
        picked = [obs[k] for k in idxs]
    diffs = []
    sizes = []
    for o in picked:
        fn = int(Path(o["img_L"]).stem.split("_")[0])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn - 1)
        ok, bgr = cap.read()
        if not ok:
            print("RESULT   frame %d 解码失败" % fn)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pol = to_policy_rgb(rgb, POLICY_SIZE)
        # policy_obs.img_L 是相对 session 目录的路径（"images/xxx_L.jpg"）
        # ⚠️ cv2.imread 返回 BGR，to_policy_rgb 输出 RGB，必须先转，否则红蓝对调，
        # 平均绝对差会虚高到 ~26（实测：不转 26.05，转后 2.9）。
        ref_bgr = cv2.imread(str(ds / o["img_L"]))
        if ref_bgr is None:
            continue
        ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
        sizes.append((pol.shape, ref.shape))
        if pol.shape != ref.shape:
            print("RESULT   frame %d 尺寸不同 %s vs %s" % (fn, pol.shape, ref.shape))
            continue
        d = float(np.mean(np.abs(pol.astype(np.float32) - ref.astype(np.float32))))
        diffs.append(d)
    cap.release()
    if not diffs:
        print("RESULT 无可比帧")
        return
    print()
    print("RESULT === 图像管线对比（%d 帧）===" % len(diffs))
    print("RESULT   平均绝对像素差: 中位 %.2f  均值 %.2f  max %.2f" % (
        float(np.median(diffs)), float(np.mean(diffs)), float(np.max(diffs))))
    print("RESULT   尺寸一致: %s" % all(x == y for x, y in sizes))
    # 阈值依据（2026-12-02 实测）：正确的帧号 offset 中位 2.9；
    # 相邻帧 5.9-9.8；差两帧以上 >10。所以 <5 判定等价，>8 判定错帧。
    med = float(np.median(diffs))
    if med < 5.0:
        print("RESULT   ✅ 差异 %.2f 在重编码噪声量级，管线等价" % med)
    elif med < 8.0:
        print("RESULT   ⚠️ 差异 %.2f 偏大，可能是帧号 off-by-one" % med)
    else:
        print("RESULT   ❌ 差异 %.2f 过大，裁剪/缩放几何或帧号不对" % med)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-image", type=int, default=0)
    ap.add_argument("--sid", default="20261031_020757")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    if a.check_image:
        check_image_pipeline(a.sid, a.check_image)
    else:
        print("用法: --check-image N  (图像管线自检)")
        print("      --live          (实时闭环，需注入 service 组件)")


if __name__ == "__main__":
    main()