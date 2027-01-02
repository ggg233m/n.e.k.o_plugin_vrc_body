# -*- coding: utf-8 -*-
"""navmesh 持久记忆：按世界分区存关键帧的位姿 + 地图侧 ORB 特征 + 彩色缩略图，并提供管理（列/删/钉/清理）。

目录（``root`` = ``<state_dir>/navmesh_memory``）::

    <world_dir>/world.json                       世界身份（原样 world_key，目录名只是它的安全编码）
    <world_dir>/sessions/<sid>/session.json      会话元数据：状态、传感器、计数、字节、pinned/label
    <world_dir>/sessions/<sid>/poses.npz         位姿整表（ids, T_map, T_dr, dist_m, t_s, has_feat）
    <world_dir>/sessions/<sid>/kf/<k>.npz        地图侧特征：xyz(f16, 头部 base 系追踪米) + des3d + K/size/eye_y
    <world_dir>/sessions/<sid>/thumb/<k>.jpg     左目彩色缩略图

约定（见 memory spatial-memory-base-feasibility）：
* 点云不进持久记忆（约 219 KB/帧），只存 PnP 重定位要用的地图侧特征（约 17 KB/帧）；
* 回环会整体改位姿，逐帧写的 T_map 会过期，所以位姿只整表写：周期性 + 会话结束；
* 原地补帧（refresh）同一视角，替换上一帧的特征/缩略图（与 mapper.drop_points 同口径），位姿行保留；
* 位姿系 = **该会话自己的地图系**（原点 = 会话起点，追踪米）；跨会话对齐是后续步骤，这里不假设共享原点；
* world_key 未知时不写：绝不把记忆记到猜的世界里。

写盘全在每个会话自己的后台线程里做；队列满了丢帧计数，不阻塞建图线程。IO 出错只让记忆停写，导航照常。
"""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
import zipfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

try:
    from .world_model import sanitize_world_key
except ImportError:                                          # pragma: no cover - 离线脚本单文件加载
    from world_model import sanitize_world_key               # type: ignore[no-redef]

SCHEMA = 1
_SID_RE = re.compile(r"^[0-9A-Za-z_-]{1,64}$")
_LABEL_MAX = 80
# numpy.load 读取损坏 npz 时，zipfile.BadZipFile / zlib.error / EOFError 均直接继承 Exception，
# 必须与 OSError / KeyError / ValueError 一并捕获，防止损坏产物破坏回退路径。
_NPZ_LOAD_ERRORS = (OSError, KeyError, ValueError, zipfile.BadZipFile, zlib.error, EOFError)
_TMP_SEQ = itertools.count(1)


@dataclass
class MemoryConfig:
    enabled: bool = True
    max_total_mb: float = 4096.0         # 全部世界合计；超了从最旧的未钉会话删起
    max_world_mb: float = 1024.0
    max_sessions_per_world: int = 30
    max_session_mb: float = 512.0        # 单会话上限：超了停写特征/缩略图，位姿照写
    min_session_keyframes: int = 20      # 结束时关键帧少于它的会话直接丢（误启动、没走动）
    pose_flush_s: float = 30.0           # 位姿整表周期写入间隔（有变更才写；停机强制落盘）
    thumb_width: int = 640               # 1080×606 / 720×405 → 640×360，q75 约 25–35 KB
    thumb_quality: int = 75
    thumb_min_dist_m: float = 0.8        # 缩略图位移抽稀阈值（世界米；与转角阈值任一满足即存，均<=0关闭）
    thumb_min_yaw_deg: float = 25.0      # 缩略图转角抽稀阈值（度）
    queue_max: int = 64


def world_dir_name(world_key: str) -> str:
    """安全目录名 + 原 key 的短哈希：不同 key 规整后撞名也分得开。"""
    digest = hashlib.sha1(world_key.encode("utf-8")).hexdigest()[:8]
    return f"{sanitize_world_key(world_key)[:80]}-{digest}"


def _unique_tmp_path(path: Path) -> Path:
    """生成同目录唯一临时文件名，避免多线程/多进程并发写盘互相覆盖。"""
    return path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{next(_TMP_SEQ):x}_{uuid.uuid4().hex[:8]}")


def _replace_with_retry(src: Path, dst: Path, *, attempts: int = 5) -> None:
    """原子替换 ``src -> dst``，带 Windows ``PermissionError``（WinError 5）短重试。"""
    last: OSError | None = None
    n_att = max(1, int(attempts))
    for attempt in range(n_att):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:          # WinError 5：目标被占用
            last = exc
            if attempt + 1 < n_att:
                time.sleep(0.01 * (attempt + 1))    # 10/20/30/40 ms
    assert last is not None
    raise last


@contextlib.contextmanager
def _atomic_open(path: Path | str, *, fsync: bool = True) -> Iterator[Any]:
    """打开同目录唯一临时二进制文件：退出时 flush（默认含 fsync）并原子改名，任何失败均清理临时文件。"""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(dst)
    try:
        with open(tmp, "wb") as f:
            yield f
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        _replace_with_retry(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _write_atomic(path: Path | str, data: bytes, *, fsync: bool = True) -> None:
    """写唯一临时文件、flush（可选 fsync）后再原子改名。

    ⚠️ Windows 上 ``os.replace`` 会**偶发** ``PermissionError: [WinError 5]``：
    目标文件正被另一个进程短暂打开（杀毒实时扫描 / 索引器 / 阅读器）时，
    改名要 ``DELETE`` 权限，拿不到就抛。2026-10-21 实测在
    ``session.json.tmp -> session.json`` 上命中，概率约 **1/10**，
    表现为会话 ``status='error'``（``SessionWriter._run`` 把异常吞进 ``_meta["error"]``）。

    这是**真实的写盘缺陷**，不是测试问题：线上同样会在同样的时机丢会话状态。
    重试几次即可——竞争窗口是毫秒级。超过预算仍然抛出，**不静默吞掉**。
    """
    with _atomic_open(path, fsync=fsync) as f:
        f.write(data)


def _write_json(path: Path | str, obj: Any) -> None:
    _write_atomic(path, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"))


def _write_npz_atomic(path: Path | str, *, compressed: bool = True, **arrays: Any) -> None:
    """原子写 ``.npz``：必须传已打开的二进制文件对象，避免 numpy 对非 ``.npz`` 临时名自动追加后缀。"""
    saver = np.savez_compressed if compressed else np.savez
    with _atomic_open(path) as f:
        saver(f, **arrays)


def _parse_xsession_name(name: str, prefix: str, suffix: str) -> tuple[str | None, str | None]:
    """解析 ``<prefix><owner>_into_<target><suffix>`` 或 ``<prefix><owner><suffix>``。"""
    if not (name.startswith(prefix) and name.endswith(suffix)):
        return None, None
    body = name[len(prefix):-len(suffix)]
    if not body:
        return None, None
    if "_into_" in body:
        owner, target = body.split("_into_", 1)
        return (owner or None), (target or None)
    return body, None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _dir_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


#: 世界目录体积的缓存 TTL（秒）。为什么需要它：`_dir_bytes` 是**递归 stat 每个文件**
#: （现役 10957 个文件 / 126 MB，实测单趟 2 s+），而 `list_worlds` 每次请求都对每个世界算一遍 ——
#: 管理页刷新一次就是好几秒；再加上正在写关键帧的导航会话，很容易把**调用方**的超时打爆
#:（2026-10-06 实况：栅格页读世界列表 8 s 超时，提示报 abort）。体积是纯展示用的近似值，
#: 允许陈旧几十秒。
_SIZE_TTL_S = 60.0


def _cached_dir_bytes(path: Path, cache: dict[str, tuple[float, int]]) -> int:
    key = str(path)
    hit = cache.get(key)
    now = time.monotonic()
    if hit is not None and now - hit[0] <= _SIZE_TTL_S:
        return hit[1]
    n = _dir_bytes(path)
    cache[key] = (now, n)
    return n


def encode_features(feat: Any) -> bytes:
    import io

    buf = io.BytesIO()
    np.savez_compressed(buf, xyz=np.asarray(feat.xyz, np.float16), des3d=np.asarray(feat.des3d, np.uint8),
                        K=np.asarray(feat.K, np.float32), size=np.asarray(feat.size, np.int32),
                        eye_y=np.float32(feat.eye_y), n_kp=np.int32(len(feat.uv)))
    return buf.getvalue()


def load_features(path: str | Path) -> dict[str, Any]:
    """读回一帧地图侧特征（xyz 转回 float32）。"""
    with np.load(path) as z:
        return {"xyz": z["xyz"].astype(np.float32), "des3d": z["des3d"], "K": z["K"].astype(np.float64),
                "size": (int(z["size"][0]), int(z["size"][1])), "eye_y": float(z["eye_y"]),
                "n_kp": int(z["n_kp"])}


def make_thumbnail(image: np.ndarray, width: int) -> np.ndarray:
    """在感知线程里做：只缩放（~0.2 ms），JPEG 编码留给写盘线程。输入 RGB 或灰度。"""
    h, w = image.shape[:2]
    if w <= width:
        return image.copy()
    return cv2.resize(image, (int(width), max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
class SessionWriter:
    """一次导航会话的记忆写入器。所有公开方法非阻塞、不抛异常（出错记进 status）。"""

    def __init__(self, session_dir: Path, meta: dict[str, Any], cfg: MemoryConfig) -> None:
        self.dir = Path(session_dir)
        self.cfg = cfg
        self._lock = threading.Lock()
        self._meta = {"schema": SCHEMA, "status": "recording", "keyframes": 0, "features": 0, "thumbs": 0,
                      "bytes": 0, "dropped": 0, "size_limited": False, "pinned": False, "label": "",
                      "frame": "session_map_track_m", "error": None, **meta}
        self._feat_ids: set[int] = set()
        self._thumb_ids: set[int] = set()
        self._q: queue.Queue = queue.Queue(maxsize=cfg.queue_max)
        self._closed = False
        (self.dir / "kf").mkdir(parents=True, exist_ok=True)
        (self.dir / "thumb").mkdir(exist_ok=True)
        # 写线程独占此目录。兼容已有会话，启动时只枚举一次。
        self._thumb_ids.update(int(p.stem) for p in (self.dir / "thumb").glob("*.jpg")
                               if p.stem.isdecimal())
        self._meta["thumbs"] = len(self._thumb_ids)
        self._save_meta()
        self._thread = threading.Thread(target=self._run, name="navmesh-memory", daemon=True)
        self._thread.start()

    @property
    def session_id(self) -> str:
        return str(self._meta["session_id"])

    def thumb_ids(self) -> frozenset[int]:
        """当前会话磁盘上**实际存在**的缩略图关键帧号集合（已反映 refresh 替换与写盘完成态）。"""
        with self._lock:
            return frozenset(self._thumb_ids)

    def status(self) -> dict[str, Any]:
        with self._lock:
            m = self._meta
            world_id = self.dir.parent.parent.name if self.dir.parent.name == "sessions" else self.dir.parent.name
            return {k: m.get(k) for k in ("session_id", "world_key", "status", "keyframes", "features", "thumbs",
                                          "dropped", "size_limited", "error")} | {
                "world_id": world_id,
                "mb": round(m["bytes"] / 1e6, 2),
            }

    def annotate(self, **fields: Any) -> None:
        """补充会话元数据（传感器、基线等启动后才知道的字段）；下次整表写位姿时落盘。"""
        with self._lock:
            self._meta.update(fields)

    # ---- 生产者（建图线程）----
    def keyframe(self, k: int, feat: Any, thumb: np.ndarray | None, refresh: bool) -> None:
        self._put(("kf", int(k), feat, thumb, bool(refresh)))

    def poses(self, table: dict[str, np.ndarray]) -> None:
        self._put(("poses", table))

    def close(self, table: dict[str, np.ndarray] | None, status: str = "complete",
              timeout_s: float = 5.0, *, grid: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            do_close = not self._closed
            if do_close:
                self._closed = True
        if do_close:
            self._q.put(("close", table, status, grid))     # 阻塞放入：收尾那一条不能丢
        self._thread.join(timeout=timeout_s)
        return self.status()

    def _put(self, item: tuple) -> None:
        if self._closed:
            return
        try:
            self._q.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._meta["dropped"] += 1

    # ---- 写盘线程 ----
    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item[0] == "kf":
                    self._write_kf(*item[1:])
                elif item[0] == "poses":
                    self._write_poses(item[1])
                else:
                    _, table, status, grid = item
                    if table is not None:
                        self._write_poses(table)
                    if grid is not None:
                        with self._lock:
                            enough_kf = self._meta["keyframes"] >= self.cfg.min_session_keyframes
                        if enough_kf:
                            self._write_grid(grid)
                    self._finish(status)
                    return
            except Exception as exc:  # noqa: BLE001 - 记忆坏了不能拖垮导航
                with self._lock:
                    self._meta["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    self._meta["status"] = "error"
                if item[0] == "close":
                    self._save_meta_safe()
                    return

    def _add_bytes(self, n: int) -> None:
        with self._lock:
            self._meta["bytes"] += int(n)
            if self._meta["bytes"] > self.cfg.max_session_mb * 1e6:
                self._meta["size_limited"] = True

    def _write_kf(self, k: int, feat: Any, thumb: np.ndarray | None, refresh: bool) -> None:
        with self._lock:
            limited = self._meta["size_limited"] or self._meta["status"] == "error"
        has_new = not limited and feat is not None and len(feat.des3d) > 0
        if refresh and has_new and (k - 1) in self._feat_ids:
            # 原地补帧：同一视角只留最新一份（与 mapper.drop_points 同口径）。
            self._feat_ids.discard(k - 1)
            for p in (self.dir / "kf" / f"{k - 1:06d}.npz", self.dir / "thumb" / f"{k - 1:06d}.jpg"):
                try:
                    size = p.stat().st_size
                    p.unlink()
                    self._add_bytes(-size)
                except FileNotFoundError:
                    pass
                except OSError:
                    # 删除失败的照片仍在磁盘，保留其编号。
                    continue
                if p.suffix == ".jpg":
                    with self._lock:
                        self._thumb_ids.discard(k - 1)
                        self._meta["thumbs"] = len(self._thumb_ids)
        if limited:
            return
        if has_new:
            data = encode_features(feat)
            # kf/*.npz 与 thumb/*.jpg 均为按编号新建的一次性文件，不逐帧触发 os.fsync 全盘写屏障，
            # 避免机械硬盘在探索期每秒数次硬件刷盘；真正提交点 poses.npz / session.json 保留 fsync。
            _write_atomic(self.dir / "kf" / f"{k:06d}.npz", data, fsync=False)
            self._feat_ids.add(k)
            self._add_bytes(len(data))
        if thumb is not None:
            img = thumb if thumb.ndim == 2 else cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.thumb_quality)])
            if ok:
                _write_atomic(self.dir / "thumb" / f"{k:06d}.jpg", buf.tobytes(), fsync=False)
                self._add_bytes(len(buf))
                with self._lock:
                    self._thumb_ids.add(k)
        with self._lock:
            self._meta["features"] = len(self._feat_ids)
            self._meta["thumbs"] = len(self._thumb_ids)

    def _write_poses(self, table: dict[str, np.ndarray]) -> None:
        import io
        # ⚠️ 这里的位姿表与 `kf/*.npz` 承载**同一批**关键帧 —— 整表重写就等于覆盖同目录的
        # 关键帧文件。实测 16 场录制里 13 场中招（045615 的 3014 个 npz 全由录制器写、
        # 时间戳同序；会话侧那批被自己的位姿表反复覆盖后只剩一份）。
        # 🔴 **不能在这里加"有 kf 就跳过"的护栏**：`nav_memory` 的会话索引与 `store.session()`
        # 依赖位姿表，拦掉会让它们找不到会话（实测 4 个用例回归）。
        # 真正的修法在写入侧 —— `OnlineNavigator._mapping_loop` 在有录制器时跳过这个周期转存
        # （录制器的 `kf/` 是权威副本，会话内部的消费方读的是内存里的 `_mem_rows`）。
        ids = np.asarray(table["ids"], np.int32)
        buf = io.BytesIO()
        np.savez_compressed(buf, ids=ids, T_map=np.asarray(table["T_map"], np.float32),
                            T_dr=np.asarray(table["T_dr"], np.float32),
                            dist_m=np.asarray(table["dist_m"], np.float32), t_s=np.asarray(table["t_s"], np.float32),
                            has_feat=np.array([int(k) in self._feat_ids for k in ids], bool))
        path = self.dir / "poses.npz"
        old = path.stat().st_size if path.exists() else 0
        _write_atomic(path, buf.getvalue())
        self._add_bytes(buf.tell() - old)
        with self._lock:
            self._meta["keyframes"] = int(len(ids))
            self._meta["poses_written_wall"] = time.time()
        self._save_meta()

    def _write_grid(self, grid: dict[str, Any]) -> None:
        """会话末原子落盘纯 live 2D 三态栅格（``grid.npz``，Y-up 0/1/2，约 5–20 KB）供跨会话先验自动融合。"""
        import io
        try:
            lab = np.asarray(grid["labels"], np.uint8)
            origin = np.asarray(grid["origin_xy"], np.float64).reshape(2)
            res = float(grid["res_m"])
            ws = float(grid["world_scale"])
        except (KeyError, TypeError, ValueError):
            return
        if lab.ndim != 2 or lab.size == 0 or not np.isfinite(origin).all() or not (res > 0.0) or not (ws > 0.0):
            return
        if int((lab != 0).sum()) == 0:
            return
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            labels=lab,
            origin_xy=origin,
            res_m=np.float64(res),
            world_scale=np.float64(ws),
            schema=np.int32(1),
        )
        path = self.dir / "grid.npz"
        old = path.stat().st_size if path.exists() else 0
        _write_atomic(path, buf.getvalue())
        self._add_bytes(buf.tell() - old)
        with self._lock:
            self._meta["grid_cells"] = {
                "free": int((lab == 1).sum()),
                "occ": int((lab == 2).sum()),
            }

    def _finish(self, status: str) -> None:
        with self._lock:
            if self._meta["status"] != "error":
                self._meta["status"] = status
            self._meta["ended_wall"] = time.time()
            too_short = self._meta["keyframes"] < self.cfg.min_session_keyframes
        if too_short:
            # 误启动 / 没怎么走：不留垃圾会话。
            shutil.rmtree(self.dir, ignore_errors=True)
            with self._lock:
                self._meta["status"] = "discarded"
            return
        self._save_meta()

    def _save_meta(self) -> None:
        with self._lock:
            meta = dict(self._meta)
        _write_json(self.dir / "session.json", meta)

    def _save_meta_safe(self) -> None:
        try:
            self._save_meta()
        except OSError:
            pass
class NavMemoryStore:
    """记忆根目录的管理面：开会话、列世界/会话、改标签/钉住、删除、配额清理、中断恢复。

    正在写的会话（``active``）不许改、不许删：它的 session.json 归写盘线程所有。
    线程安全：管理操作全在 ``_lock`` 下，``begin``/``end`` 也是。
    """

    def __init__(self, root: Path, cfg: MemoryConfig | None = None) -> None:
        self.root = Path(root)
        self.cfg = cfg or MemoryConfig()
        self._lock = threading.RLock()
        self._active: SessionWriter | None = None
        self._active_world: Path | None = None
        self._ending = False
        self._recovered = 0
        self._last_prune: dict[str, Any] | None = None
        self._size_cache: dict[str, tuple[float, int]] = {}
        self._session_size_cache: dict[str, tuple[float, int]] = {}
        self._label_cache: dict[tuple[str, str | None], tuple[float, list[str]]] = {}

    # ---- 生命周期 ----
    def recover(self) -> int:
        """进程启动时调用：上次没正常结束（崩溃/杀进程）的会话标成 interrupted。位姿以最后一次周期写入为准。"""
        with self._lock:
            n = 0
            for wdir in self._world_dirs():
                for sdir in self._session_dirs(wdir):
                    meta = _read_json(sdir / "session.json")
                    if meta is not None and meta.get("status") == "recording" and self._active_dir() != sdir:
                        meta["status"] = "interrupted" if (sdir / "poses.npz").exists() else "empty"
                        _write_json(sdir / "session.json", meta)
                        n += 1
            self._recovered += n
            return n

    def begin(self, identity: dict[str, Any], meta: dict[str, Any]) -> tuple[SessionWriter | None, str | None]:
        """开一个会话。返回 (writer, None) 或 (None, 不写的原因)。"""
        if not self.cfg.enabled:
            return None, "memory_disabled"
        key = identity.get("world_key")
        if not key:
            return None, "world_unknown"
        with self._lock:
            if self._active is not None:
                return None, "session_already_active"
            wdir = self.root / world_dir_name(str(key))
            wdir.mkdir(parents=True, exist_ok=True)
            winfo = _read_json(wdir / "world.json") or {"world_key": key, "created_wall": time.time()}
            winfo.update({"world_key": key, "world_name": identity.get("world_name"),
                          "world_source": identity.get("world_source"), "last_used_wall": time.time()})
            _write_json(wdir / "world.json", winfo)
            sid = time.strftime("%Y%m%d_%H%M%S")
            n = 1
            while (wdir / "sessions" / sid).exists():
                n += 1
                sid = f"{time.strftime('%Y%m%d_%H%M%S')}_{n}"
            writer = SessionWriter(wdir / "sessions" / sid, {
                "session_id": sid, "world_key": key, "world_name": identity.get("world_name"),
                "world_source": identity.get("world_source"), "started_wall": time.time(), **meta}, self.cfg)
            self._active, self._active_world = writer, wdir
            return writer, None

    def end(self, table: dict[str, np.ndarray] | None, status: str = "complete",
            *, grid: dict[str, Any] | None = None) -> dict[str, Any] | None:
        with self._lock:
            writer = self._active
            if writer is None or self._ending:
                return None
            # 保持 _active / _active_world 直到 writer.close() 刷盘结束，
            # 防止 HTTP 线程或并发 begin/prune 在收尾期间删改正在落盘的会话。
            self._ending = True
        try:
            if grid is None:
                result = writer.close(table, status)
            else:
                try:
                    result = writer.close(table, status, grid=grid)
                except TypeError:
                    result = writer.close(table, status)
        finally:
            with self._lock:
                if self._active is writer:
                    self._active = None
                    self._active_world = None
                self._ending = False
        self.prune()
        return result

    def active_status(self) -> dict[str, Any] | None:
        with self._lock:
            return None if self._active is None else self._active.status()

    # ---- 查询 ----
    def summary(self, *, sizes: bool = True) -> dict[str, Any]:
        with self._lock:
            worlds = self.list_worlds(sizes=sizes)
            mbs = [w["mb"] for w in worlds if w.get("mb") is not None]
            return {"root": str(self.root), "enabled": self.cfg.enabled, "worlds": len(worlds),
                    "sessions": sum(w["sessions"] for w in worlds),
                    "mb": round(sum(mbs), 2) if mbs else None, "max_total_mb": self.cfg.max_total_mb,
                    "active": self.active_status(), "recovered": self._recovered, "last_prune": self._last_prune}

    def list_worlds(self, *, sizes: bool = True) -> list[dict[str, Any]]:
        """列世界分区。``sizes=False`` 时**不扫目录算体积**（``mb`` 给上一次缓存的、没有就给 None）。

        体积是纯展示（管理页那一列），但要递归 stat 上万个文件 —— 只想要"有哪些世界 / 各几场会话"
        的调用方（栅格页、主页面下拉）必须能躲开它，否则会把它们的请求超时打爆。见 ``_SIZE_TTL_S``。
        """
        with self._lock:
            out = []
            for wdir in self._world_dirs():
                info = _read_json(wdir / "world.json") or {}
                sessions = self._session_dirs(wdir)
                hit = self._size_cache.get(str(wdir))
                if sizes:
                    mb = round(_cached_dir_bytes(wdir, self._size_cache) / 1e6, 2)
                else:
                    mb = round(hit[1] / 1e6, 2) if hit is not None else None
                out.append({"world_id": wdir.name, "world_key": info.get("world_key"),
                            "world_name": info.get("world_name"), "world_source": info.get("world_source"),
                            "last_used_wall": info.get("last_used_wall"), "sessions": len(sessions),
                            "mb": mb, "active": self._active_world == wdir})
            return sorted(out, key=lambda w: -(w["last_used_wall"] or 0))

    def list_sessions(self, world_id: str) -> list[dict[str, Any]]:
        with self._lock:
            wdir = self._world(world_id)
            return [self._session_info(s) for s in reversed(self._session_dirs(wdir))]

    def session(self, world_id: str, session_id: str) -> dict[str, Any]:
        with self._lock:
            sdir = self._session(world_id, session_id)
            info = self._session_info(sdir)
            info["thumbnails"] = sorted(int(p.stem) for p in (sdir / "thumb").glob("*.jpg"))
            return info

    def thumbnail(self, world_id: str, session_id: str, k: int) -> bytes:
        with self._lock:
            path = self._session(world_id, session_id) / "thumb" / f"{int(k):06d}.jpg"
        try:
            return path.read_bytes()
        except OSError:
            raise KeyError("thumbnail_not_found") from None

    def world_label_summary(
        self,
        world_id: str,
        *,
        exclude_session: str | None = None,
        limit: int = 16,
        max_sessions: int = 10,
        cache_ttl_s: float = 60.0,
    ) -> list[str]:
        """返回指定世界最近若干场历史 ``semantic_obbs.json`` 的去重高频地标标签（带 TTL 缓存，防每次扫 HDD）。"""
        lim = max(1, min(64, int(limit)))
        key = (str(world_id), exclude_session)
        now = time.monotonic()
        with self._lock:
            cached = self._label_cache.get(key)
            if cached is not None and (now - cached[0]) < float(cache_ttl_s):
                return list(cached[1][:lim])
            try:
                wdir = self._world(world_id)
                sdirs = list(reversed(self._session_dirs(wdir)))
            except (KeyError, ValueError):
                return []
        counts: dict[str, int] = {}
        scanned = 0
        for sdir in sdirs:
            if exclude_session and sdir.name == exclude_session:
                continue
            if scanned >= max(1, int(max_sessions)):
                break
            obbs_p = sdir / "semantic_obbs.json"
            if not obbs_p.is_file():
                continue
            scanned += 1
            data = _read_json(obbs_p)
            ents = data.get("entities") if isinstance(data, dict) else None
            if not isinstance(ents, list):
                continue
            seen_s: set[str] = set()
            for e in ents:
                if not isinstance(e, dict):
                    continue
                raw_l = " ".join(str(e.get("label") or "").strip().lower().split())
                lbl = "".join(ch for ch in raw_l if 32 <= ord(ch) < 127)[:32].strip()
                if lbl and lbl not in seen_s:
                    seen_s.add(lbl)
                    counts[lbl] = counts.get(lbl, 0) + 1
        ranked = [lbl for lbl, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:64]]
        with self._lock:
            self._label_cache[key] = (now, ranked)
        return ranked[:lim]

    def recall_semantic_keyframes(
        self,
        world_id: str,
        *,
        query: str | None = None,
        entity_id: str | None = None,
        exclude_session: str | None = None,
        limit: int = 3,
        max_sessions: int = 20,
    ) -> list[dict[str, Any]]:
        """在指定世界的历史会话 ``semantic_obbs.json`` 中按标签/实体 ID 召回有缩略图的关键帧（最新优先）。"""
        lim = max(1, min(16, int(limit)))
        eid_q = str(entity_id).strip().lower() if entity_id else ""
        txt_q = " ".join(str(query or "").strip().lower().split())
        toks = [t for t in txt_q.split(" ") if t]
        if not eid_q and not toks:
            return []
        try:
            with self._lock:
                wdir = self._world(world_id)
                sdirs = list(reversed(self._session_dirs(wdir)))
        except (KeyError, ValueError):
            return []
        hits: list[tuple[float, int, dict[str, Any]]] = []
        seen: set[tuple[str, int]] = set()
        scanned = 0
        for recency_idx, sdir in enumerate(sdirs):
            sid = sdir.name
            if exclude_session and sid == exclude_session:
                continue
            if scanned >= max(1, int(max_sessions)):
                break
            obbs_p = sdir / "semantic_obbs.json"
            if not obbs_p.is_file():
                continue
            scanned += 1
            data = _read_json(obbs_p)
            if not isinstance(data, dict):
                continue
            ents = data.get("entities")
            if not isinstance(ents, list):
                continue
            poses = data.get("poses") if isinstance(data.get("poses"), dict) else {}
            ws = float(data.get("world_scale") or 1.0)
            thumb_dir = sdir / "thumb"
            for e in ents:
                if not isinstance(e, dict):
                    continue
                eid = str(e.get("entity_id") or "")
                lbl = str(e.get("label") or "")
                fam = str(e.get("canonical_family") or "")
                cat = str(e.get("category") or "")
                sc = 0.0
                if eid_q:
                    if eid.lower() != eid_q:
                        continue
                    sc = 10.0
                else:
                    lbl_l = lbl.lower()
                    hay = f"{lbl_l} {fam.lower()} {cat.lower()}"
                    if lbl_l == txt_q:
                        sc = 6.0
                    elif txt_q in lbl_l:
                        sc = 4.5
                    elif txt_q in hay:
                        sc = 3.5
                    else:
                        matched = sum(1 for t in toks if t in hay)
                        if matched == 0:
                            continue
                        if matched == len(toks):
                            sc = 2.8
                        elif len(toks) > 1 and matched * 2 >= len(toks):
                            sc = 1.5 * (matched / len(toks))
                        else:
                            continue
                conf = float(e.get("confidence") or 0.5)
                sc += 0.4 * max(0.0, min(1.0, conf))
                cand_kfs: list[int] = []
                bk = e.get("best_kf_id")
                if bk is not None:
                    try:
                        cand_kfs.append(int(bk))
                    except (TypeError, ValueError):
                        pass
                for raw_k in reversed(e.get("kf_ids") or ()):
                    try:
                        ki = int(raw_k)
                    except (TypeError, ValueError):
                        continue
                    if ki not in cand_kfs:
                        cand_kfs.append(ki)
                for rank_i, ki in enumerate(cand_kfs[:2]):
                    if (sid, ki) in seen:
                        continue
                    if not (thumb_dir / f"{ki:06d}.jpg").is_file():
                        continue
                    seen.add((sid, ki))
                    xy_m = None
                    T = poses.get(str(ki))
                    if isinstance(T, list) and len(T) >= 2 and len(T[0]) >= 4 and len(T[1]) >= 4:
                        try:
                            xy_m = [round(float(T[0][3]) * ws, 2), round(float(T[1][3]) * ws, 2)]
                        except (TypeError, ValueError):
                            xy_m = None
                    hits.append((
                        sc - 0.15 * rank_i - 0.02 * recency_idx,
                        -recency_idx,
                        {
                            "k": ki,
                            "world_id": world_id,
                            "session_id": sid,
                            "source": "history",
                            "entity_id": eid,
                            "label": lbl,
                            "category": cat,
                            "confidence": round(conf, 2),
                            "xy_m": xy_m,
                            "has_thumb": True,
                            "match_score": round(sc, 3),
                        },
                    ))
        hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in hits[:lim]]

    def load_poses(self, world_id: str, session_id: str) -> dict[str, np.ndarray]:
        with self._lock:
            path = self._session(world_id, session_id) / "poses.npz"
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    # ---- 修改 ----
    def update_session(self, world_id: str, session_id: str, *, label: Any = None,
                       pinned: Any = None) -> dict[str, Any]:
        with self._lock:
            sdir = self._session(world_id, session_id)
            self._refuse_active(sdir)
            meta = _read_json(sdir / "session.json") or {}
            if label is not None:
                meta["label"] = str(label).strip()[:_LABEL_MAX]
            if pinned is not None:
                if not isinstance(pinned, bool):
                    raise ValueError("pinned must be a boolean")
                meta["pinned"] = pinned
            _write_json(sdir / "session.json", meta)
            return self._session_info(sdir)

    def delete_session(self, world_id: str, session_id: str) -> dict[str, Any]:
        with self._lock:
            sdir = self._session(world_id, session_id)
            self._refuse_active(sdir)
            freed = self._session_bytes(sdir)
            shutil.rmtree(sdir)
            self._session_size_cache.pop(str(sdir), None)
            self._size_cache.pop(str(sdir.parent.parent), None)
            return {"deleted": [session_id], "freed_mb": round(freed / 1e6, 2)}

    def delete_world(self, world_id: str) -> dict[str, Any]:
        with self._lock:
            wdir = self._world(world_id)
            if self._active_world == wdir:
                raise PermissionError("session_active")
            freed = _dir_bytes(wdir)
            shutil.rmtree(wdir)
            self._size_cache.pop(str(wdir), None)
            prefix = str(wdir) + os.sep
            for k in [k for k in self._session_size_cache if k.startswith(prefix)]:
                self._session_size_cache.pop(k, None)
            return {"deleted_world": world_id, "freed_mb": round(freed / 1e6, 2)}

    def prune(self) -> dict[str, Any]:
        """配额清理：每个世界超出会话数/字节就删最旧的未受保护会话，然后全局超额同样处理。

        受保护会话：进行中、已钉住、以及被 ``prior.json`` 或存活 ``xsession/merged_*.npz``
        引用的 ``base_sid`` / ``parent_sid``（根与祖先会话永不被驱逐）。
        清理后同步移除不归属任何存活会话且未被 ``prior.json`` 引用的孤儿 ``xsession/`` 产物。
        """
        with self._lock:
            deleted: list[str] = []
            freed = 0
            pruned_by_world: dict[Path, set[str]] = {}
            remaining_all: list[tuple[Path, int]] = []
            for wdir in self._world_dirs():
                sessions = [(s, self._session_bytes(s)) for s in self._session_dirs(wdir)]
                surviving = {s.name for s, _ in sessions}
                total = sum(b for _, b in sessions)
                while (len(sessions) > self.cfg.max_sessions_per_world
                       or total > self.cfg.max_world_mb * 1e6):
                    refs = self._referenced_sids(wdir, surviving)
                    progressed = False
                    for sdir, b in list(sessions):
                        if (len(sessions) <= self.cfg.max_sessions_per_world
                                and total <= self.cfg.max_world_mb * 1e6):
                            break
                        if self._protected(sdir, referenced=refs):
                            continue
                        shutil.rmtree(sdir, ignore_errors=True)
                        self._session_size_cache.pop(str(sdir), None)
                        self._size_cache.pop(str(wdir), None)
                        sessions.remove((sdir, b))
                        surviving.discard(sdir.name)
                        total -= b
                        freed += b
                        deleted.append(f"{wdir.name}/{sdir.name}")
                        pruned_by_world.setdefault(wdir, set()).add(sdir.name)
                        refs = self._referenced_sids(wdir, surviving)
                        progressed = True
                    if not progressed:
                        break
                remaining_all.extend(sessions)
            # 复用第一遍收集的存活会话体积，不再全盘二次递归 stat。
            everything = sorted(remaining_all, key=lambda x: x[0].name)
            surv_by_world: dict[Path, set[str]] = {}
            for sdir, _ in everything:
                surv_by_world.setdefault(sdir.parent.parent, set()).add(sdir.name)
            refs_by_world: dict[Path, set[str]] = {}
            total = sum(b for _, b in everything)
            while total > self.cfg.max_total_mb * 1e6:
                progressed = False
                for sdir, b in list(everything):
                    if total <= self.cfg.max_total_mb * 1e6:
                        break
                    wdir = sdir.parent.parent
                    refs = refs_by_world.get(wdir)
                    if refs is None:
                        refs = self._referenced_sids(wdir, surv_by_world.get(wdir, set()))
                        refs_by_world[wdir] = refs
                    if self._protected(sdir, referenced=refs):
                        continue
                    shutil.rmtree(sdir, ignore_errors=True)
                    self._session_size_cache.pop(str(sdir), None)
                    self._size_cache.pop(str(wdir), None)
                    everything.remove((sdir, b))
                    surv_by_world.setdefault(wdir, set()).discard(sdir.name)
                    refs_by_world.pop(wdir, None)
                    total -= b
                    freed += b
                    deleted.append(f"{wdir.name}/{sdir.name}")
                    pruned_by_world.setdefault(wdir, set()).add(sdir.name)
                    progressed = True
                if not progressed:
                    break
            for wdir in self._world_dirs():
                surviving = {s.name for s in self._session_dirs(wdir)}
                freed += self._cleanup_xsession_orphans(
                    wdir, surviving, pruned_by_world.get(wdir, set()))
            self._last_prune = {"wall": time.time(), "deleted": deleted, "freed_mb": round(freed / 1e6, 2)}
            return dict(self._last_prune)

    # ---- 内部 ----
    def _active_dir(self) -> Path | None:
        return None if self._active is None else self._active.dir

    def _refuse_active(self, sdir: Path) -> None:
        if self._active_dir() == sdir:
            raise PermissionError("session_active")

    @staticmethod
    def _prior_referenced_sids(wdir: Path) -> set[str]:
        refs: set[str] = set()
        doc = _read_json(wdir / "prior" / "prior.json")
        if doc is None:
            return refs
        for key in ("base_sid", "parent_sid"):
            val = doc.get(key)
            if isinstance(val, str) and val.strip():
                refs.add(val.strip())
        return refs

    @classmethod
    def _referenced_sids(cls, wdir: Path, surviving_sids: set[str] | None = None) -> set[str]:
        """收集被 ``prior.json`` 或存活会话的 ``merged_*.npz`` 引用的 ``base_sid`` / ``parent_sid``。"""
        if surviving_sids is None:
            surviving_sids = {p.name for p in cls._session_dirs(wdir)}
        refs = cls._prior_referenced_sids(wdir)
        keep_owners = surviving_sids | refs
        xdir = wdir / "xsession"
        if not xdir.is_dir():
            return refs
        try:
            entries = sorted(xdir.iterdir())
        except OSError:
            return refs
        for p in entries:
            if not p.is_file():
                continue
            owner, target = _parse_xsession_name(p.name, "merged_", ".npz")
            if owner is None or owner not in keep_owners:
                continue
            try:
                with np.load(p) as z:
                    files = set(z.files)
                    if "base_sid" in files:
                        base = str(z["base_sid"]).strip()
                        if base:
                            refs.add(base)
                    if "parent_sid" in files:
                        parent = str(z["parent_sid"]).strip()
                        if parent:
                            refs.add(parent)
                    elif target:
                        refs.add(target)
            except _NPZ_LOAD_ERRORS:
                continue
        return refs

    @classmethod
    def _cleanup_xsession_orphans(cls, wdir: Path, surviving_sids: set[str],
                                  pruned_sids: set[str]) -> int:
        """清理孤儿 ``merged_*.npz`` / ``align_*.json``，不删除存活会话或 ``prior.json`` 引用的产物。"""
        xdir = wdir / "xsession"
        if not xdir.is_dir():
            return 0
        prior_refs = cls._prior_referenced_sids(wdir)
        keep_sids = surviving_sids | prior_refs
        try:
            entries = sorted(xdir.iterdir())
        except OSError:
            return 0
        freed = 0
        # 先清 merged，再清 align（避免残留无对应 merged 且指向已删目标的 align）。
        for p in entries:
            if not p.is_file():
                continue
            owner, target = _parse_xsession_name(p.name, "merged_", ".npz")
            if owner is None:
                continue
            if owner not in keep_sids or (target is not None and target in pruned_sids):
                try:
                    sz = p.stat().st_size
                    p.unlink(missing_ok=True)
                    freed += sz
                except OSError:
                    pass
        for p in entries:
            if not p.is_file():
                continue
            owner, target = _parse_xsession_name(p.name, "align_", ".json")
            if owner is None:
                continue
            if owner not in keep_sids:
                remove = True
            elif target is not None and target not in keep_sids:
                paired = xdir / f"merged_{owner}_into_{target}.npz"
                remove = (target in pruned_sids) or not paired.is_file()
            else:
                remove = False
            if remove:
                try:
                    sz = p.stat().st_size
                    p.unlink(missing_ok=True)
                    freed += sz
                except OSError:
                    pass
        return freed

    def _protected(self, sdir: Path, referenced: set[str] | None = None) -> bool:
        if self._active_dir() == sdir or bool((_read_json(sdir / "session.json") or {}).get("pinned")):
            return True
        if referenced is None:
            referenced = self._referenced_sids(sdir.parent.parent)
        return sdir.name in referenced

    def _world_dirs(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(p for p in self.root.iterdir() if p.is_dir() and (p / "world.json").exists())

    @staticmethod
    def _session_dirs(wdir: Path) -> list[Path]:
        sd = wdir / "sessions"
        return sorted(p for p in sd.iterdir() if p.is_dir()) if sd.is_dir() else []

    def _world(self, world_id: str) -> Path:
        # world_id/session_id 来自 HTTP：只接受目录名本身，拒绝一切路径成分。
        if not isinstance(world_id, str) or not re.fullmatch(r"[0-9A-Za-z._-]{1,100}", world_id) \
                or world_id in {".", ".."}:
            raise ValueError("bad_world_id")
        wdir = self.root / world_id
        if not (wdir / "world.json").exists():
            raise KeyError("world_not_found")
        return wdir

    def _session(self, world_id: str, session_id: str) -> Path:
        wdir = self._world(world_id)
        if not isinstance(session_id, str) or not _SID_RE.fullmatch(session_id):
            raise ValueError("bad_session_id")
        sdir = wdir / "sessions" / session_id
        if not sdir.is_dir():
            raise KeyError("session_not_found")
        return sdir

    def _session_bytes(self, sdir: Path, meta: dict[str, Any] | None = None) -> int:
        """优先读取活跃写入器内存计数或 ``session.json["bytes"]``，避免对机械硬盘递归 stat 上万个小文件。"""
        if self._active is not None and self._active.dir == sdir:
            with self._active._lock:
                live_b = self._active._meta.get("bytes")
            if isinstance(live_b, (int, float)) and live_b >= 0:
                return int(live_b)
        info = meta if meta is not None else (_read_json(sdir / "session.json") or {})
        raw_b = info.get("bytes")
        if info.get("status") != "recording" and isinstance(raw_b, (int, float)) and raw_b > 0:
            return int(raw_b)
        return _cached_dir_bytes(sdir, self._session_size_cache)

    def _session_info(self, sdir: Path) -> dict[str, Any]:
        meta = _read_json(sdir / "session.json") or {"status": "corrupt"}
        keep = ("session_id", "status", "label", "pinned", "started_wall", "ended_wall", "keyframes", "features",
                "thumbs", "dropped", "size_limited", "error", "sensors", "baseline_m", "world_scale",
                "odometry_m", "loops", "frame")
        info = {k: meta.get(k) for k in keep}
        info["session_id"] = sdir.name
        info["mb"] = round(self._session_bytes(sdir, meta) / 1e6, 2)
        info["active"] = self._active_dir() == sdir
        return info


def config_from_plugin(mem: Any) -> MemoryConfig:
    """由 ``config.NavmeshMemoryConfig`` 构造（字段同名）。"""
    return MemoryConfig(**{k: getattr(mem, k) for k in asdict(MemoryConfig()) if hasattr(mem, k)})
