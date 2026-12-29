# -*- coding: utf-8 -*-
"""在线导航的会话录制、异步写盘和收尾。"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


class SessionRecorder:
    """默认不开。把一次在线会话的原始输入落盘，离线能按同样顺序重放建图/回环（长时间场景复现）。

    目录内容：``meta.json``（配置、传感器）、``hmd.jsonl``（每个位姿周期的 HMD 旋转，base 系）、
    ``osc.jsonl``（新到的 OSC 速度样本）、``vert.jsonl``（OSC VelocityY / Grounded）、
    ``params.jsonl``（内置运动/缩放参数逐条原始值 ``{"t","n","v"}``，含 Upright / AngularY / VelocityMagnitude /
    ScaleFactor / /avatar/eyeheight 等；开录时的缓存值另在 meta.json ``avatar``）、
    ``devices.jsonl``（关键帧拍上全部已连接 OpenVR 设备 ``{"t","d":[{"i","c","r","v","T"(3×4 追踪站立系),
    "serial"/"model"/"sys"/"ctype"}]}``，``t`` 与 events 里该关键帧的 ``t`` 相同；自身身体/手进点云的离线标注用）、
    ``events.jsonl``（关键帧/trail/回环，按建图线程处理顺序）、
    ``astar_guidance.jsonl``（与策略图像同一 tick 的 A* 局部路径、置信度和失效原因）、
    ``kf/<id>.npz``（点云 + 航位推算位姿 + 入图位姿 + ORB 特征）、``final_poses.npz``（停止时的回环位姿）；
    ``images=True`` 时另有 ``kf_img/<id>_{L,R}.png``（关键帧左右原图，采集分辨率；彩色按 OpenCV 惯例
    RGB→BGR 后写，PNG 颜色是对的，``cv2.imread`` 读回 BGR；只有灰度就存灰度。
    ⚠️ 2026-10-25 修之前的彩色录制（如 20261025_202630）没转，PNG 红蓝互换：``imread`` 的数组直接当 RGB 用）。

    感知线程只往内存缓冲里追加（``line``），所有磁盘写都在建图线程（``flush`` / ``keyframe``）里做。
    写失败或超出上限就停录并留痕，不影响导航。
    """

    def __init__(self, root: Path, max_bytes: float, meta: dict[str, Any], images: bool = False) -> None:
        self.dir = Path(root)
        # 关键帧左右原图另存 ``kf_img/<id>_{L,R}.png``（720 / 视差 64 档下每帧两图约 0.26 MB；
        # 彩色是同尺寸的 3 倍，约 0.78 MB，见 navmesh.html 的提示）。
        # 用途：离线重算视差 / 稠密重定位 / 跨经过对齐 / 给点云上色 —— kf/*.npz 只有体素点和稀疏 ORB。
        self.images = bool(images)
        (self.dir / "kf").mkdir(parents=True, exist_ok=True)
        self.max_bytes = float(max_bytes)
        self.bytes = 0
        self.keyframes = 0
        self.dropped = 0     # 护栏触发后丢弃的帧数（写了不落盘的量）
        self.stopped: str | None = None
        self._lock = threading.Lock()
        self._buf: list[tuple[str, str]] = []
        self._files: dict[str, Any] = {}

        # 🔴 2026-10-29 落盘移出建图线程（饱和文档 §七·④）：keyframe() 只把载荷排进本队列
        # 就返回，np.savez + 2×PNG（实测 146 ms/帧 = 建图线程服务时间的 25%）由**专职写线程**做。
        # 顺序保证：单写线程按 FIFO 写；events.jsonl（同步写、很便宜）与 kf 文件的先后不影响
        # 任何读侧逻辑 —— 离线工具按 events 的 k 找文件，不按 mtime/文件先后。
        # 停止语义：close() 时 join 写线程；写失败照旧走 _halt（录制停、导航照常）。
        # kf_img 降宽（§七·③）：meta['record_img_max_w']>0 时 PNG 缩到该宽度再写（K/npz 不动，
        # 逐帧实际宽度记进 events 的 kf 行，取色侧按宽度回算 u,v）。默认 0 = 原生分辨率。
        self.img_max_w = int(meta.get("record_img_max_w") or 0)
        self._q: "queue.Queue[tuple[int, dict[str, np.ndarray], list[np.ndarray] | None] | None]" = queue.Queue()
        self._writer = threading.Thread(target=self._writer_loop, name="navmesh-recorder-writer", daemon=True)
        self._writer.start()

        self._write("meta.json", json.dumps(meta, ensure_ascii=False, indent=1, default=_json_default))

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"dir": str(self.dir), "keyframes": self.keyframes, "mb": round(self.bytes / 1e6, 1),
                    "stopped": self.stopped, "images": self.images,
                    "dropped": self.dropped}

    def line(self, name: str, obj: dict[str, Any]) -> None:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=_json_default)
        with self._lock:
            if self.stopped is None:
                self._buf.append((name, text))

    def flush(self) -> None:
        with self._lock:
            buf, self._buf = self._buf, []
            if self.stopped is not None:
                return
            try:
                for name, text in buf:
                    f = self._files.get(name)
                    if f is None:
                        f = self._files[name] = open(self.dir / f"{name}.jsonl", "a", encoding="utf-8")
                    f.write(text + "\n")
                    self.bytes += len(text) + 1
                for f in self._files.values():
                    f.flush()
            except OSError as exc:
                self._halt_locked(f"write_failed: {exc}")
            self._check_size_locked()

    def keyframe(self, k: int, pts: np.ndarray, T_dr: np.ndarray, T_map: np.ndarray, dist_m: float,
                 feat: Any, images: tuple[np.ndarray, np.ndarray] | None = None,
                 *, copy_images: bool = True) -> None:
        """排队落盘（2026-10-29 起异步）：本函数在**建图线程**里被调，只做拷贝+入队，
        np.savez/2×PNG 的 146 ms 全部移交专职写线程（见 __init__ 注释）。
        停止后仍可安全调用（直接丢弃）——与旧同步行为一致。
        失败语义：写线程里 OSError → _halt（录制停、导航照常），与旧路径相同。
        关键帧**计数**（keyframes）在入队时加：size_limit 检查移到写线程，
        极端情况下会多排几帧才停 —— 上限本就是 MB 级护栏，误差可忽略。
        """
        arrays: dict[str, np.ndarray] = {"pts": np.asarray(pts, np.float32), "T_dr": np.asarray(T_dr, float),
                                         "T_map": np.asarray(T_map, float), "dist_m": np.array(float(dist_m))}
        if feat is not None:
            arrays.update(uv=feat.uv, des=feat.des, xyz=feat.xyz, des3d=feat.des3d, K=feat.K,
                          size=np.array(feat.size), eye_y=np.array(feat.eye_y))
        imgs = None
        if images is not None and self.images:
            # 外部调用默认拷贝防复用；若调用方（如 _commit_keyframe）已独占拷贝则直接转交。
            imgs = [np.array(img, copy=True) for img in images] if copy_images else list(images)
        with self._lock:
            if self.stopped is not None:
                return
            self.keyframes += 1
        self._q.put((int(k), arrays, imgs))

    def _writer_loop(self) -> None:
        """专职写线程：FIFO 消费 keyframe 队列；None = 收工（close 发）。"""
        while True:
            job = self._q.get()
            if job is None:
                return
            k, arrays, imgs = job
            with self._lock:
                if self.stopped is not None:
                    # 护栏（size_limit / 写失败）已触发：丢弃余下队列（旧同步语义）。
                    # 计数上报 —— 20261029_024332 实测有 531 帧「已采集、已入图、没落盘」，
                    # 是这次 size_limit 会话丢数据的真实规模，下次必须能一眼看到。
                    self.dropped += 1
                    continue
                    continue          # 护栏（size_limit / 写失败）已触发：丢弃余下队列（旧同步语义）
            try:
                self._write_keyframe(k, arrays, imgs)
            except OSError as exc:
                with self._lock:
                    if self.stopped is None:
                        self._halt_locked(f"write_failed: {exc}")
                return

    def _write_keyframe(self, k: int, arrays: dict[str, np.ndarray],
                        imgs: list[np.ndarray] | None) -> None:
        path = self.dir / "kf" / f"{k:06d}.npz"
        np.savez(path, **arrays)   # 不压缩：点云压不了多少（现在是写线程在占，不占建图线程）
        with self._lock:
            self.bytes += path.stat().st_size
            self._check_size_locked()
        if imgs is not None and self.images:
            # PNG 无损（视差要亚像素，JPEG 的块效应会直接变成深度偏置）；压缩级 1 求快。
            # 感知线程传来的是 RGB（OpenVR 镜像纹理格式，`openvr_mirror.py::read_stereo_rgb`），
            # 但 ``cv2.imwrite`` 把数组当成 BGR 写 PNG，所以这里**必须转 BGR**——否则落盘红蓝反。
            # 下游研究脚本 ``imread`` 读回来又是 BGR（OpenCV 惯例），颜色就对得上。灰度图不受影响。
            (self.dir / "kf_img").mkdir(exist_ok=True)
            for eye, img in zip("LR", imgs):
                out = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                if self.img_max_w and out.shape[1] > self.img_max_w:
                    # §七·③：只降 PNG 宽度（等比），K/npz 不动；实际宽度由调用方记进 events。
                    h2 = max(1, int(round(out.shape[0] * self.img_max_w / out.shape[1])))
                    out = cv2.resize(out, (self.img_max_w, h2), interpolation=cv2.INTER_AREA)
                ip = self.dir / "kf_img" / f"{k:06d}_{eye}.png"
                if not cv2.imwrite(str(ip), out, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"imwrite failed: {ip.name}")
                with self._lock:
                    self.bytes += ip.stat().st_size

    def drain(self, timeout_s: float = 30.0) -> None:
        """等写线程把手头队列清空（测试与「停录前确认落盘」用）。不停录。"""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not self._q.empty():
            time.sleep(0.01)
        # 队列空 ≠ 当前帧写完：再给写线程一个队头确认窗口。
        time.sleep(0.05)

    def close(self, final_poses: dict[int, np.ndarray] | None) -> None:
        self.flush()
        # 先排哨兵再 join：写线程把手头队列写**完**才退出（FIFO）⇒ close 返回后
        # kf/*.npz 与 final_poses.npz 都已落盘，离线工具可以立即整目录使用。
        # join 超时（30 s > 单帧 146 ms × 任何合理积压）只能发生在磁盘故障时：
        # 此时写线程多半已经 _halt，录制停、导航照常，与旧失败语义一致。
        self._q.put(None)
        self._writer.join(timeout=30.0)
        with self._lock:
            # 2026-10-29 修：原来 `and self.stopped is None` 会让 **size_limit 停录的会话完全没有
            # final_poses.npz**（20261029_024332 实测：772 帧、405 m 的录制一条位姿都没有，
            # 导出只能临时从 kf/*.npz 的 T_map 拼表）。位姿表 ~100 KB，比一帧的 1/26，
            # 停录时照写 —— 它记录的是「停录时刻的位姿图状态」，与是否继续录无关。
            # 仅在写失败时才跳过（_halt 已经把 stopped 设成 write_failed）。
            if final_poses and self.stopped in (None, "size_limit"):
                ids = sorted(final_poses)
                try:
                    np.savez_compressed(self.dir / "final_poses.npz", ids=np.array(ids),
                                        T=np.stack([np.asarray(final_poses[k], float) for k in ids]))
                except OSError as exc:
                    self._halt_locked(f"write_failed: {exc}")
            if self.stopped is None:
                self.stopped = "closed"
            self._close_files_locked()

    def write_meta_tail(self, obj: dict[str, Any]) -> None:
        """停止时把终态统计并进 meta.json（§六·1：stereo_drops 此前从不落盘）。
        与 meta 主体分开写：读侧拿 meta.get("final") 判有没有，旧录制天然没有。
        """
        try:
            mp = self.dir / "meta.json"
            meta: dict[str, Any] = {}
            if mp.exists():
                meta = json.loads(mp.read_text(encoding="utf-8"))
            meta["final"] = obj
            mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=_json_default),
                          encoding="utf-8")
        except (OSError, json.JSONDecodeError) as exc:
            with self._lock:
                if self.stopped is None:
                    self._halt_locked(f"meta_tail_failed: {exc}")

    def _write(self, name: str, text: str) -> None:
        (self.dir / name).write_text(text, encoding="utf-8")
        self.bytes += len(text.encode("utf-8"))

    def _check_size_locked(self) -> None:
        if self.stopped is None and self.bytes >= self.max_bytes:
            self._halt_locked("size_limit")

    def _halt_locked(self, reason: str) -> None:
        self.stopped = reason
        self._buf = []
        self._close_files_locked()

    def _close_files_locked(self) -> None:
        for f in self._files.values():
            try:
                f.close()
            except OSError:
                pass
        self._files = {}
