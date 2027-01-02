# -*- coding: utf-8 -*-
"""跨会话地点检索（P0 接线）—— 让新会话认出**以前来过的地方**。

与会话内 BoW（``nav_loop._bow_candidates``）的分工：那里找回的是**本会话内**的长程重访；
这里把**历史会话**持久化成检索索引，新会话的每个关键帧都去历史里查"这是不是我来过的地方"，
验证通过就记一条**跨会话约束**（写到世界目录的 jsonl），供固化档/位姿合并离线消费。

设计（对着已验证的实验定死，见 ``Docs/archive/跨会话地点检索实验（2026-10-02）.md``）：

* **索引两侧统一用 des3d**（有深度 ≤8 m 的描述子子集）。原因：持久会话只存 des3d+xyz
  （``nav_memory.encode_features``），全量 des 不落盘；des3d 对称（双方都是"看得见又测得到
  深度"的点）且查询侧 transform 便宜 60%。与实验（全量 des）的差异由回放验证兜底。
* **验证**照抄 ``nav_loop.relative_pose`` 语义：旧帧从会话 npz 重建 map_kf（只用 des3d+xyz），
  当前帧用在线 KeyframeFeatures。内点/覆盖率/重投影门槛全部生效。
* **跨会话专用的门**：``min_path_m`` 与漂移半径**不可用**（两个会话各自一个 gauge，路程与
  位置都不可比）；但 **HMD yaw 一致性门可用**（旋转与平移 gauge 无关；前提 = play space
  没被重置，重置过的话 yaw_jump 检测会留痕）+ ``max_offset_m`` 可用（相对量）。
  ⚠️ **2026-10-06 修正**：wrld_home 实测下这道**绝对 6° 门吞掉大量真重合**——001523 对
  10-01 库的真匹配成簇在 signed −6…−15°（内点中位 ~210，与被采纳的同档），绝对门只留下
  10 条、共识门（``yaw_consensus=True``）下 116 条。判据改为"相对该会话对带符号 yaw 残差
  中位数"的窗（``yaw_cap_deg`` 仍是硬顶：play space 重置 / 坏会话照拦）。
  当日已落地（默认开）并完成真世界并树：holdout 中位 0.169 / 0.27 m，见 ROADMAP P0 §洞 4。
* **隔离（v1 范围）**：确认的跨会话对**只写约束 jsonl，不碰位姿图**。把当前会话"采纳"进
  历史世界系需要世界系变换层（est/mapper/DR 全链换系），那是 P0.1 的活——v1 宁可只报告
  也不伪造修正。
* 词汇树是世界相关的（跨世界未测）：manifest 记 vocab 文件 sha1，换了词汇树自动重建。

线程模型：装载/构建在后台线程（start 不阻塞）；``on_keyframe`` 只在**建图线程**调用
（与 mapper/loops 同一个写者）；``write_back`` 在 stop() 里、``_end_memory`` 之后调用
（特征已落盘、线程已 join）。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

try:
    from .nav_bow import BowIndex, BowVocabulary
    from .nav_loop import KeyframeFeatures, LoopConfig, relative_pose, rotation_angle_deg
    from .nav_memory import (_NPZ_LOAD_ERRORS, _read_json, _write_atomic,
                             _write_json, _write_npz_atomic)
except ImportError:                                          # pragma: no cover - 离线脚本单文件加载
    from nav_bow import BowIndex, BowVocabulary              # type: ignore[no-redef]
    from nav_loop import KeyframeFeatures, LoopConfig, relative_pose, rotation_angle_deg  # type: ignore[no-redef]
    from nav_memory import (_NPZ_LOAD_ERRORS, _read_json, _write_atomic,  # type: ignore[no-redef]
                            _write_json, _write_npz_atomic)

__all__ = ["XSessionConfig", "XSessionIndex", "XSessionTracker", "estimate_gauge",
           "align_into", "align_into_auto", "align_world_tree", "session_pose_table"]

# 2 = 会话表标记进入索引 manifest（merged / raw）：会话被采纳后**换了一张表**，
#     旧缓存必须失效重算，否则索引会继续供旧坐标（2026-10-05，P0 收尾）。
SCHEMA = 2
_INCLUDE_STATUS = {"complete", "complete_with_errors", "interrupted"}


@dataclass
class XSessionConfig:
    enabled: bool = True
    vocab: str = "models/bow_vocab.npz"   # 与 LoopConfig.bow_vocab 同源（世界相关，换世界要重训）
    query_top: int = 8                    # 每帧跨会话检索 shortlist（先全量排序，验证预算内确认即停）
    verify_max: int = 2                   # 每帧最多验证的候选数（相对_pose ~4 ms/对，预算闸）
    min_session_kf: int = 20              # 建索引/写回的会话最少特征数（同 memory.min_session_keyframes）
    max_docs: int = 16384                 # 跨会话索引文档上限（超出保留最新会话）
    reconfirm_path_m: float = 1.5         # 同一旧 doc 两次确认之间，新会话至少要走的 OSC 路程（防原地刷约束）
    # 会话末自动采纳（P0.3b，write_back 成功后后台线程跑 align_into_auto）
    align_min_constraints: int = 8        # 对某旧会话的确认约束少于此数则不采纳（gauge 不足信）
    align_tail_m: float = 100.0           # 留出验证的"尾段"定义（路程阈值）
    align_holdout_frac: float = 0.3       # 尾段锚按 new_kf 分组留出的比例（A/B 铁律）
    align_elastic: float = 0.15           # 里程边弹性：σ = 0.05 + elastic·step（m）；0=刚性（拉不动漂移）
    # 跨会话 yaw 判据（2026-10-06，见模块 docstring 的"修正"段）。yaw_consensus=True 时：
    # θ = 该 (new, old) 对"已过几何验证候选"的带符号 yaw 残差中位数（进池即收样，不需要先确认），
    # 判 |signed − θ| ≤ loop.yaw_tol_deg；池 < yaw_consensus_min 时退回绝对门。
    yaw_consensus: bool = True            # 2026-10-06 离线闭环验证通过后默认开（ROADMAP P0 §洞 4）
    yaw_consensus_min: int = 8            # 共识起步样本数（用中位数，抗假匹配混样）
    yaw_cap_deg: float = 20.0             # 硬顶：总旋转角超它一律拒（与共识窗无关）
    loop: LoopConfig = field(default_factory=LoopConfig)  # 只消费 ratio/min_inliers/reproj_px/
    #                                                       min_coverage/yaw_tol_deg/max_offset_m


def _wrap_deg(deg: float) -> float:
    """将角度（度）规整到 ``(-180, 180]``；非有限值返回 ``NaN``。"""
    if not math.isfinite(deg):
        return float("nan")
    w = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if w == -180.0 else w


def _circular_median_deg(samples: Any, min_samples: int) -> float | None:
    """计算角度样本（度）的循环中位数：忽略非有限值，样本不足返回 ``None``。"""
    need = max(1, int(min_samples))
    if len(samples) < need:
        return None
    arr = np.fromiter((float(v) for v in samples), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < need:
        return None
    arr = ((arr + 180.0) % 360.0) - 180.0
    rad = np.deg2rad(arr)
    cs = float(np.cos(rad).sum())
    sn = float(np.sin(rad).sum())
    if math.hypot(cs, sn) >= 0.5 * len(arr):
        ref = math.degrees(math.atan2(sn, cs))
    else:
        # 大离散/多峰（池上限 256）取最小循环 L1 距离样本作展开基准，防止均值抵消或拉偏。
        diff = np.abs(((arr[:, None] - arr[None, :] + 180.0) % 360.0) - 180.0)
        ref = float(arr[int(np.argmin(diff.sum(axis=1)))])
    rel = ((arr - ref + 180.0) % 360.0) - 180.0
    return _wrap_deg(ref + float(np.median(rel)))


def _read_constraints(world_dir: Path) -> list[dict[str, Any]] | None:
    """逐行容错读取 ``xsession/constraints.jsonl``。

    文件不存在返回 ``None``；空行、截断/非 UTF-8、坏 JSON 与非 dict 行跳过，
    避免单条损坏记录锁死整个世界的跨会话对齐。底层 IO 错误仍抛 ``OSError``。
    """
    cpath = Path(world_dir) / "xsession" / "constraints.jsonl"
    if not cpath.is_file():
        return None
    out: list[dict[str, Any]] = []
    with open(cpath, "rb") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out


def _vocab_path(raw: str) -> Path | None:
    """与 nav_loop._init_bow 同款解析：绝对路径优先，否则相对仓库根。"""
    p = Path(str(raw or "").strip())
    if not p.is_absolute():
        cand = Path(__file__).resolve().parent.parent / raw
        p = cand if cand.exists() else Path(raw)
    return p if p.is_file() else None


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _merged_table_path(world_dir: Path, sid: str) -> Path | None:
    """该会话**最新**的已采纳表（``xsession/merged_<sid>_into_*.npz``）；没有则 None。

    多个 merged 取 mtime 最新（同一会话可能被先后采纳进不同基准）。
    """
    try:
        cands = sorted((Path(world_dir) / "xsession").glob(f"merged_{sid}_into_*.npz"),
                       key=lambda p: p.stat().st_mtime_ns, reverse=True)
    except OSError:
        return None
    return cands[0] if cands else None


def _table_marker(world_dir: Path, sid: str) -> str:
    """索引缓存的有效性标记：这个会话**现在该用哪张表**（原表 / 哪个 merged + 其 mtime）。

    会话被采纳后表换了、坐标就变了——没有这个标记，缓存的 ``index.npz`` 会继续
    供旧坐标，消费等于没接。
    """
    mp = _merged_table_path(world_dir, sid)
    if mp is None:
        return "raw"
    try:
        return f"merged:{mp.name}:{mp.stat().st_mtime_ns}"
    except OSError:                                  # pragma: no cover - 竞态删除
        return f"merged:{mp.name}"


def session_pose_table(world_dir: Path, sid: str) -> dict[str, Any] | None:
    """会话位姿表：**优先已采纳的 merged 表**，否则回退原表 ``sessions/<sid>/poses.npz``。

    merged 是会话末采纳的产物（P0.3b，在 ``xsession/`` 下与原表并存、**不覆盖原表**——
    v1 铁律）。下游（世界索引 / 再次对齐）从这里读到它，采纳的收益才真正进入链路：

    * 索引里该会话的 xy/R 换成**基准会话系**，后续会话的约束引用的是修正后的历史；
    * 再次对齐时按 ``base_sid`` 继续往上传（链式：C→B、B→A ⇒ C 落在 A 系）。

    ids 对不上 / 文件坏 ⇒ 退回原表（宁可旧坐标，不要错误坐标）。返回 dict：
    ``ids / T_map / dist_m / has_feat / source("raw"|"merged") / base_sid / parent_sid``。
    """
    sdir = Path(world_dir) / "sessions" / sid
    try:
        with np.load(sdir / "poses.npz") as z:
            ids = np.asarray(z["ids"], np.int64)
            raw = {"ids": ids,
                   "T_map": np.asarray(z["T_map"], np.float64),
                   "dist_m": np.asarray(z["dist_m"], np.float64),
                   "has_feat": (np.asarray(z["has_feat"], bool) if "has_feat" in z.files
                                else np.ones(len(ids), bool)),
                   "source": "raw", "base_sid": None, "parent_sid": None,
                   "table_marker": "raw"}
    except _NPZ_LOAD_ERRORS:
        return None
    mp = _merged_table_path(world_dir, sid)
    if mp is None:
        return raw
    try:
        m_mtime_ns = mp.stat().st_mtime_ns
        with np.load(mp) as z:
            m_ids = np.asarray(z["ids"], np.int64)
            T_map = np.asarray(z["T_map"], np.float64)
            dist_m = np.asarray(z["dist_m"], np.float64)
            base = (str(z["base_sid"]).strip() or None) if "base_sid" in z.files else None
            parent = (str(z["parent_sid"]).strip() or None) if "parent_sid" in z.files else None
    except _NPZ_LOAD_ERRORS:
        return raw
    if len(m_ids) != len(ids) or not np.array_equal(m_ids, ids):
        return raw
    return {"ids": ids, "T_map": T_map, "dist_m": dist_m, "has_feat": raw["has_feat"],
            "source": "merged", "base_sid": base, "parent_sid": parent,
            "table_marker": f"merged:{mp.name}:{m_mtime_ns}"}


class XSessionIndex:
    """世界级只读检索索引：文档 = 历史会话的关键帧（des3d 直方图 + 位姿 + 惰性特征）。"""

    def __init__(self, vocab: BowVocabulary, world_dir: Path,
                 sids: list[str], kfs: list[int], xy: np.ndarray, R: np.ndarray,
                 dist_m: np.ndarray, words: np.ndarray, indptr: np.ndarray,
                 dirs: dict[str, Path], manifest: dict[str, Any],
                 *, kf_cache_max: int = 4096):
        self.vocab = vocab
        self.world_dir = world_dir
        self.sids = sids
        self.kfs = kfs
        self.xy = xy
        self.R = R
        self.dist_m = dist_m
        self.words = words
        self.indptr = indptr
        self.dirs = dirs
        self.manifest = manifest
        self._bow = BowIndex.from_word_rows(vocab, words, indptr)
        # 真 LRU 缓存（默认 4096 帧，xyz 存 float16 约 ~40 MB），替代原 256 满即全清导致的机械盘随机读雪崩。
        self._kf_cache_max = max(1, int(kf_cache_max))
        self._kf_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._kf_index: dict[tuple[str, int], int] | None = None

    @property
    def n_docs(self) -> int:
        return len(self.kfs)

    def index_of(self, sid: str, kf: int) -> int | None:
        """(sid, kf) → doc 下标（惰性建一次全表；索引 ≤ ``max_docs`` 条，内存不成问题）。"""
        if self._kf_index is None:
            self._kf_index = {(str(s), int(k)): i for i, (s, k) in enumerate(zip(self.sids, self.kfs))}
        return self._kf_index.get((str(sid), int(kf)))

    def sessions(self) -> list[str]:
        return sorted(set(self.sids))

    def query(self, words: np.ndarray, top_n: int) -> list[tuple[int, float]]:
        """words = 查询帧 des3d 的 word id（XSessionTracker 已算好，避免二次 transform）。

        norm="l1"（对称打分）：REF 侧 des3d 分布与查询侧不同（跨会话各一个感知状态），
        "min" 口径会让 des3d 少的 REF 帧次次满分霸榜、把 verify 预算全部挤掉
        （2026-10-02 wrld_home 实测 025013 排名第一的帧 89% 过不了 min_inliers 门）。
        """
        return self._bow.query_words(words, top_n=top_n, norm="l1")

    def doc(self, i: int) -> tuple[str, int, np.ndarray, np.ndarray]:
        """(sid, kf, xy, R)。"""
        return self.sids[i], int(self.kfs[i]), self.xy[i], self.R[i]

    def load_kf(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """惰性加载旧帧的 (xyz f32, des3d)——验证时才读盘，LRU 缓存按 float16 紧缩存储。"""
        hit = self._kf_cache.get(i)
        if hit is not None:
            if isinstance(self._kf_cache, OrderedDict):
                self._kf_cache.move_to_end(i)
            return hit[0].astype(np.float32, copy=False), hit[1]
        sid, kf = self.sids[i], int(self.kfs[i])
        with np.load(self.dirs[sid] / "kf" / f"{kf:06d}.npz") as z:
            xyz_raw = z["xyz"]
            xyz_cached = np.asarray(xyz_raw, np.float16 if xyz_raw.dtype == np.float16 else np.float32)
            des3d = np.asarray(z["des3d"], np.uint8)
        cache_max = int(getattr(self, "_kf_cache_max", 4096))
        if len(self._kf_cache) >= cache_max:
            if isinstance(self._kf_cache, OrderedDict):
                self._kf_cache.popitem(last=False)
            else:
                self._kf_cache.clear()
        self._kf_cache[i] = (xyz_cached, des3d)
        return xyz_cached.astype(np.float32, copy=False), des3d


# 尺度一致性的**相对**容差。见 ``_same_scale`` 注释里的由来：原先用 1e-6 的**绝对**阈值，
# 把 0.0009% 的浮点尾巴当成了"换 avatar"，直接把跨会话索引清空。
SCALE_REL_TOL = 0.01


def _same_scale(meta: dict[str, Any], world_scale: float | None) -> bool:
    """会话的 world_scale 与当前一致（旧会话没记 ⇒ 当作一致）。头像缩放会让双目单位跟着缩放，
    不同缩放的会话之间 xyz/位姿差一个倍数，混进同一索引会把尺度误差当成位移。

    2026-10-16：``1e-6`` **绝对**阈值 ⇒ ``1%`` **相对**容差。
    起因（真 bug，**静默**）：10-14 起 world_scale 按 ScaleFactor **逐会话**换算，新会话带上
    浮点尾巴（043041 = 0.7550069214836606，旧会话是常量 0.755）——绝对差 6.9e-6 刚好越过
    1e-6，但**相对只差 0.0009%**。建索引时 19 场旧会话被全部排除，**索引塌成只剩自己 1 场**
    ⇒ 跨会话检索（P0）完全失效，且每录一场新会话就重演一次（基准总是取最新那场的 ws）。
    真换 avatar 的量级是 **11.3%**（0.755 vs 0.840），与浮点噪声差 4 个数量级 ⇒ 1% 是安全分界；
    且 1% 的尺度误差相对 17%/路程 的 DR 误差本就可忽略，混进来不会"把尺度误差当成位移"。
    """
    if world_scale is None or meta.get("world_scale") is None:
        return True
    try:
        a, b = float(meta["world_scale"]), float(world_scale)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0.0 or b <= 0.0:
        return False
    return abs(a - b) / max(a, b) <= SCALE_REL_TOL


def _scan_sessions(world_dir: Path, min_kf: int, world_scale: float | None = None) -> list[dict[str, Any]]:
    """列出一个世界里可入索引的会话：状态合法、特征数达标、poses/kf 都在、world_scale 相同。"""
    out = []
    sroot = world_dir / "sessions"
    if not sroot.is_dir():
        return out
    for sdir in sorted(sroot.iterdir()):
        if not sdir.is_dir():
            continue
        meta = _read_json(sdir / "session.json")
        if meta is None:
            continue
        if meta.get("status") not in _INCLUDE_STATUS or not _same_scale(meta, world_scale):
            continue
        try:
            n_feat = int(meta.get("features") or 0)
        except (TypeError, ValueError):
            continue
        if n_feat < min_kf or not (sdir / "poses.npz").is_file() or not (sdir / "kf").is_dir():
            continue
        out.append({"sid": sdir.name, "dir": sdir, "features": n_feat,
                    "table": _table_marker(world_dir, sdir.name)})
    return out


def _cap_sessions(sessions: list[dict[str, Any]], max_docs: int) -> list[dict[str, Any]]:
    """按 ``max_docs`` 截断已按 sid 升序排列的会话列表，优先保留最新会话（sid 即时间戳）。"""
    cap = max(0, int(max_docs))
    kept: list[dict[str, Any]] = []
    docs = 0
    for s in reversed(sessions):
        if docs >= cap:
            break
        kept.append(s)
        docs += max(0, int(s.get("features") or 0))
    kept.reverse()
    return kept


def _load_session_docs(
    sdir: Path, vocab: BowVocabulary,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, str] | None:
    """一个会话 → (kf ids, xy, R, dist, words, indptr, 表来源, manifest 表标记)。任何缺口返回 None。

    位姿走 ``session_pose_table``：**已采纳的会话读 merged 表**（采纳收益由此进入索引）；
    ``source``（``"raw"|"merged"``）与 ``marker`` 严格对应**实际用到的**那张表，
    避免 merged 坏掉/ids 失配静默回退 raw 时 manifest 仍宣称 merged 导致混 gauge。
    """
    tab = session_pose_table(sdir.parent.parent, sdir.name)
    if tab is None:
        return None
    ids, T_map, dist, has_feat = tab["ids"], tab["T_map"], tab["dist_m"], tab["has_feat"]
    kfs, xys, Rs, dists, wparts = [], [], [], [], []
    for row, k in enumerate(ids):
        if not has_feat[row]:
            continue
        try:
            with np.load(sdir / "kf" / f"{int(k):06d}.npz") as z:
                des3d = np.asarray(z["des3d"], np.uint8)
        except _NPZ_LOAD_ERRORS:
            continue
        if len(des3d) == 0:
            continue
        kfs.append(int(k))
        xys.append(T_map[row][:2, 3])
        Rs.append(T_map[row][:3, :3])
        dists.append(float(dist[row]))
        wparts.append(vocab.transform(des3d).astype(np.int16))
    if not kfs:
        return None
    source = str(tab.get("source", "raw"))
    if source == "merged":
        marker = str(tab.get("table_marker") or "")
        if not marker.startswith("merged:"):
            marker = _table_marker(sdir.parent.parent, sdir.name)
            if not marker.startswith("merged:"):
                marker = "merged"
    else:
        source = "raw"
        marker = "raw"
    words = np.concatenate(wparts) if wparts else np.zeros(0, np.int16)
    counts = np.array([len(w) for w in wparts], np.int64)
    indptr = np.concatenate([[0], np.cumsum(counts)])
    return (kfs, np.asarray(xys, np.float32), np.asarray(Rs, np.float32),
            np.asarray(dists, np.float32), words, indptr, source, marker)


def build_index(cfg: XSessionConfig, world_dir: Path, exclude_sid: str | None,
                world_scale: float | None = None) -> tuple[XSessionIndex | None, dict[str, Any]]:
    """扫世界目录重建索引（也是写回后刷新同一入口）。永不抛——失败返回 (None, info)。"""
    info: dict[str, Any] = {"sessions": 0, "docs": 0, "skipped": [], "tables": {}}
    vpath = _vocab_path(cfg.vocab)
    if vpath is None:
        info["reason"] = "vocab_missing"
        return None, info
    try:
        vocab = BowVocabulary.load(str(vpath))
    except Exception:                                    # pragma: no cover - 词汇树坏了不能拖垮导航
        info["reason"] = "vocab_load_error"
        return None, info
    info["vocab_sha1"] = _sha1(vpath)
    sessions = [s for s in _scan_sessions(world_dir, cfg.min_session_kf, world_scale) if s["sid"] != exclude_sid]
    # 文档上限：优先保留最新会话（sid 即时间戳）。
    kept = _cap_sessions(sessions, cfg.max_docs)
    kfs_all, xy_all, R_all, dist_all, w_all, ip_all, sids_all, dirs = [], [], [], [], [], [], [], {}
    manifest_sessions: list[dict[str, Any]] = []
    offsets = [0]
    for s in kept:
        got = _load_session_docs(s["dir"], vocab)
        if got is None:
            info["skipped"].append(s["sid"])
            continue
        kfs, xy, R, dist, words, indptr, source, marker = got
        info["tables"][s["sid"]] = source
        manifest_sessions.append({"sid": s["sid"], "features": s["features"], "table": marker})
        sids_all += [s["sid"]] * len(kfs)
        kfs_all += kfs
        xy_all.append(xy)
        R_all.append(R)
        dist_all.append(dist)
        w_all.append(words)
        ip_all.append(indptr[:-1] + offsets[-1])
        offsets.append(offsets[-1] + len(words))
        dirs[s["sid"]] = s["dir"]
        info["sessions"] += 1
        info["docs"] += len(kfs)
    if not kfs_all:
        info["reason"] = "no_sessions"
        return None, info
    manifest = {"schema": SCHEMA, "built_wall": time.time(), "vocab_sha1": info["vocab_sha1"],
                "min_session_kf": cfg.min_session_kf, "max_docs": int(cfg.max_docs),
                "sessions": manifest_sessions}
    idx = XSessionIndex(vocab, world_dir, sids_all, kfs_all,
                        np.concatenate(xy_all) if xy_all else np.zeros((0, 2), np.float32),
                        np.concatenate(R_all) if R_all else np.zeros((0, 3, 3), np.float32),
                        np.concatenate(dist_all) if dist_all else np.zeros(0, np.float32),
                        np.concatenate(w_all) if w_all else np.zeros(0, np.int16),
                        np.concatenate(ip_all + [np.array([offsets[-1]])]) if ip_all else np.zeros(1, np.int64),
                        dirs, manifest)
    # 持久化缓存：下次启动直接 load（重建 ~10 s/3400 帧，缓存读 <1 s）。
    try:
        _save_index(world_dir, idx, manifest)
    except OSError:
        info["cache_write"] = "failed"                    # 缓存写失败不影响本会话使用
    return idx, info


def _save_index(world_dir: Path, idx: XSessionIndex, manifest: dict[str, Any]) -> None:
    """原子写索引缓存 + manifest（唯一 tmp + fsync + Windows 重试），并写入 ``built_wall`` 成对校验。"""
    xdir = world_dir / "xsession"
    xdir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=1).encode("utf-8")
    built = _finite_float(manifest.get("built_wall"))
    _write_npz_atomic(
        xdir / "index.npz",
        kfs=np.asarray(idx.kfs, np.int32),
        sids=np.asarray(idx.sids),
        xy=idx.xy.astype(np.float32),
        R=idx.R.astype(np.float32),
        dist_m=idx.dist_m.astype(np.float32),
        words=idx.words.astype(np.int16),
        indptr=idx.indptr.astype(np.int64),
        built_wall=np.float64(0.0 if built is None else built),
    )
    _write_atomic(xdir / "manifest.json", manifest_bytes)


def load_index(cfg: XSessionConfig, world_dir: Path, exclude_sid: str | None,
               world_scale: float | None = None) -> tuple[XSessionIndex | None, dict[str, Any]]:
    """优先读缓存；manifest（会话集/特征数/词汇树 sha）对不上或缓存坏 → 重建。"""
    info: dict[str, Any] = {"source": "cache"}
    vpath = _vocab_path(cfg.vocab)
    if vpath is None:
        return None, {"reason": "vocab_missing"}
    try:
        vocab = BowVocabulary.load(str(vpath))
    except (*_NPZ_LOAD_ERRORS, TypeError):
        out = build_index(cfg, world_dir, exclude_sid, world_scale)
        return out[0], {"source": "rebuild", **out[1]}
    manifest = _read_json(world_dir / "xsession" / "manifest.json")
    if manifest is None:
        out = build_index(cfg, world_dir, exclude_sid, world_scale)
        return out[0], {"source": "rebuild", **out[1]}
    try:
        if int(manifest.get("schema", 0)) != SCHEMA or manifest.get("vocab_sha1") != _sha1(vpath):
            raise ValueError("manifest_mismatch")
        if "max_docs" in manifest:
            raw_max_docs = manifest["max_docs"]
            if isinstance(raw_max_docs, bool) or int(raw_max_docs) != int(cfg.max_docs):
                raise ValueError("manifest_max_docs_mismatch")
        raw_sessions = manifest.get("sessions", [])
        if not isinstance(raw_sessions, list):
            raise ValueError("manifest_bad_sessions")
        want = {str(s["sid"]): (int(s.get("features") or 0), str(s.get("table") or "raw"))
                for s in raw_sessions}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        out = build_index(cfg, world_dir, exclude_sid, world_scale)
        return out[0], {"source": "rebuild", **out[1]}
    scanned = [s for s in _scan_sessions(world_dir, cfg.min_session_kf, world_scale) if s["sid"] != exclude_sid]
    have = {s["sid"]: s for s in _cap_sessions(scanned, cfg.max_docs)}
    # 会话表标记也算有效性：会话被采纳后换了表（raw → merged），缓存必须重算。
    if have.keys() != want.keys() or any(
            (have[k]["features"], have[k].get("table", "raw")) != v for k, v in want.items()):
        out = build_index(cfg, world_dir, exclude_sid, world_scale)
        return out[0], {"source": "rebuild", **out[1]}
    try:
        with np.load(world_dir / "xsession" / "index.npz") as z:
            if "built_wall" in z.files:
                bw_npz = _finite_float(z["built_wall"])
                bw_man = _finite_float(manifest.get("built_wall"))
                if bw_npz is None or bw_man is None or abs(bw_npz - bw_man) > 1e-6:
                    raise ValueError("index_pair_mismatch")
            sids = [str(s) for s in z["sids"]]
            kfs = [int(k) for k in z["kfs"]]
            words = np.asarray(z["words"], np.int16)
            indptr = np.asarray(z["indptr"], np.int64)
            xy = np.asarray(z["xy"], np.float32)
            R = np.asarray(z["R"], np.float32)
            dist = np.asarray(z["dist_m"], np.float32)
        dirs = {sid: world_dir / "sessions" / sid for sid in set(sids)}
        if len(indptr) != len(kfs) + 1 or (len(kfs) and indptr[-1] != len(words)):
            raise ValueError("index_corrupt")
        idx = XSessionIndex(vocab, world_dir, sids, kfs, xy, R, dist, words, indptr, dirs, manifest)
    except (*_NPZ_LOAD_ERRORS, TypeError):
        out = build_index(cfg, world_dir, exclude_sid, world_scale)
        return out[0], {"source": "rebuild", **out[1]}
    info["sessions"] = len(set(sids))
    info["docs"] = len(kfs)
    return idx, info


def estimate_gauge(R_old: np.ndarray, p_old: np.ndarray, R_ab: np.ndarray, t_ab: np.ndarray,
                   R_new: np.ndarray, p_new: np.ndarray, weights: np.ndarray | None = None, *,
                   iters: int = 3, pos_tol_m: float = 0.5, rot_tol_deg: float = 5.0,
                   strict_tol: bool = True
                   ) -> dict[str, Any] | None:
    """从跨会话约束估计新会话 → 旧会话 map 系的 gauge 变换（旋转 R_G + 平移 t_G，无尺度）。

    输入每条约束 i（形状 (N,3,3) / (N,3)）：
      * ``R_old/p_old``：旧 kf 在旧会话 map 系的位姿；
      * ``R_ab/t_ab``：新帧头部在旧 kf base 系下的相对位姿（constraints.jsonl 原样）；
      * ``R_new/p_new``：新 kf 在新会话 map 系的位姿。
    模型：``p_pred = R_old @ t_ab + p_old ≈ R_G @ p_new + t_G``（旋转同式）。
    两会话 yaw 基准同源（SteamVR 锚）⇒ 期望 R_G ≈ I；``R_dev_deg`` 偏离即对齐质量自检。

    鲁棒性：加权 SVD 旋转平均 + 平移均值，IRLS 按 pos/rot 残差剔外点后重拟合。
    返回 dict（G/R_G/t_G/内外点数/残差统计），约束 <3 条或退化返回 None。
    """
    R_old = np.asarray(R_old, np.float64); p_old = np.asarray(p_old, np.float64)
    R_ab = np.asarray(R_ab, np.float64); t_ab = np.asarray(t_ab, np.float64)
    R_new = np.asarray(R_new, np.float64); p_new = np.asarray(p_new, np.float64)
    n = len(p_new)
    if n < 3 or not (len(R_old) == len(p_old) == len(R_ab) == len(t_ab) == len(R_new) == n):
        return None
    if (R_old.shape != (n, 3, 3) or R_ab.shape != (n, 3, 3) or R_new.shape != (n, 3, 3)
            or p_old.shape != (n, 3) or t_ab.shape != (n, 3) or p_new.shape != (n, 3)):
        return None
    pos_tol = float(pos_tol_m)
    rot_tol = float(rot_tol_deg)
    if not (math.isfinite(pos_tol) and math.isfinite(rot_tol)) or pos_tol < 0.0 or rot_tol < 0.0:
        return None
    if weights is None:
        w_raw = np.ones(n, np.float64)
    else:
        w_raw = np.asarray(weights, np.float64)
    if w_raw.shape != (n,):
        return None
    if not (np.all(np.isfinite(R_old)) and np.all(np.isfinite(p_old))
            and np.all(np.isfinite(R_ab)) and np.all(np.isfinite(t_ab))
            and np.all(np.isfinite(R_new)) and np.all(np.isfinite(p_new))
            and np.all(np.isfinite(w_raw))):
        return None
    w = np.maximum(w_raw, 1e-6)
    # 约束给出的"新帧头部在旧 map 系"观测
    with np.errstate(over="ignore", invalid="ignore"):
        p_pred = np.einsum("nij,nj->ni", R_old, t_ab) + p_old
        R_pred = np.einsum("nij,njk->nik", R_old, R_ab)
    if not (np.all(np.isfinite(p_pred)) and np.all(np.isfinite(R_pred))):
        return None

    def _fit(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        wk = w[mask]
        wsum = float(wk.sum())
        if not math.isfinite(wsum) or wsum <= 0.0:
            return None
        # 旋转：加权 SVD 投影平均 of R_pred @ R_new^T
        with np.errstate(over="ignore", invalid="ignore"):
            Msum = np.einsum("n,nij,nkj->ik", wk / wsum, R_pred[mask], R_new[mask])
        if not np.all(np.isfinite(Msum)):
            return None
        try:
            U, _s, Vt = np.linalg.svd(Msum)
        except np.linalg.LinAlgError:
            return None
        R = U @ Vt
        if not np.all(np.isfinite(R)):
            return None
        if np.linalg.det(R) < 0:                    # 反射退化：镜像修正
            U[:, -1] *= -1.0
            R = U @ Vt
        with np.errstate(over="ignore", invalid="ignore"):
            t = np.average(p_pred[mask] - np.einsum("ij,nj->ni", R, p_new[mask]),
                           axis=0, weights=wk)
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            return None
        return R, t

    def _errors(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(over="ignore", invalid="ignore"):
            ep = np.linalg.norm(p_pred - (p_new @ R.T + t), axis=1)
            # 逐条旋转残差：angle( R_pred_i, R_G @ R_new_i )
            d = np.einsum("ij,njk->nik", R, R_new)
            cross = np.einsum("nij,nij->n", R_pred, d)     # trace(R_pred^T d)
            er = np.degrees(np.arccos(np.clip((cross - 1.0) / 2.0, -1.0, 1.0)))
        return ep, er

    keep = np.ones(n, bool)
    R_G = np.eye(3)
    t_G = np.zeros(3)
    nit = max(1, int(iters))
    prev_tol = float("inf")
    converged = False
    for it in range(nit):
        fit = _fit(keep)
        if fit is None:
            return None
        R_G, t_G = fit
        e_pos, e_rot = _errors(R_G, t_G)
        fin_pos = e_pos[np.isfinite(e_pos)]
        if len(fin_pos) < 3:
            return None
        # 剔除阈值单调渐进收紧：首轮外点重污染时先借 60 分位保住多数派，
        # 后续轮次单调不增，末轮严格收到 pos_tol_m（strict_tol=False 仅留给 nav_prior 粗全局归属）。
        pct60 = float(np.percentile(fin_pos, 60))
        if strict_tol:
            tol = pos_tol if it == nit - 1 else max(pos_tol, min(prev_tol, pct60))
            prev_tol = tol
        else:
            tol = max(pos_tol, pct60)
        new_keep = np.isfinite(e_pos) & (e_pos <= tol) & np.isfinite(e_rot) & (e_rot <= rot_tol)
        if int(new_keep.sum()) < 3:
            return None
        if np.array_equal(new_keep, keep) and (not strict_tol or tol <= pos_tol):
            keep = new_keep
            converged = True
            break
        keep = new_keep
    if strict_tol and not converged:
        fit = _fit(keep)
        if fit is None:
            return None
        R_G, t_G = fit
    if not (np.all(np.isfinite(R_G)) and np.all(np.isfinite(t_G))):
        return None
    e_pos, e_rot = _errors(R_G, t_G)
    if strict_tol:
        keep = np.isfinite(e_pos) & (e_pos <= pos_tol) & np.isfinite(e_rot) & (e_rot <= rot_tol)
    else:
        keep = keep & np.isfinite(e_pos) & np.isfinite(e_rot)
    if int(keep.sum()) < 3:
        return None
    yaw_dev = math.degrees(math.atan2(R_G[1, 0], R_G[0, 0]))
    return {"R_G": R_G, "t_G": t_G, "n": n, "n_inlier": int(keep.sum()),
            "inlier": keep,
            "pos_med": float(np.median(e_pos[keep])), "pos_p90": float(np.percentile(e_pos[keep], 90)),
            "pos_max": float(e_pos[keep].max()),
            "rot_med": float(np.median(e_rot[keep])), "rot_p90": float(np.percentile(e_rot[keep], 90)),
            "R_dev_deg": float(abs(yaw_dev)),
            "e_pos": e_pos, "e_rot": e_rot}


def _is_scipy_lsq_patched(lsq_fn: Any) -> bool:
    try:
        from scipy.optimize._lsq.least_squares import least_squares as orig_lsq
        return lsq_fn is not orig_lsq
    except Exception:
        return False


def _solve_banded_lm(
    residuals_fn: Any,
    normal_fn: Any,
    x0: np.ndarray,
    args: tuple[Any, ...],
    *,
    max_iter: int = 50,
    ftol: float = 1e-8,
    xtol: float = 1e-7,
    gtol: float = 1e-7,
) -> SimpleNamespace:
    """带状 Cholesky 直接 Levenberg-Marquardt（半带宽 ≤ 5，LAPACK ``dpbsv``）。

    1D 链状位姿图的法方程 ``J^T J + λD`` 严格是对称正定 3×3 块三对角（半带宽 5），
    零填充、无稀疏矩阵乘法，单步求解仅 ~1.5–3 ms（较 SciPy 默认无预条件 lsmr 提速
    数百至上千倍，彻底消除千帧级长会话 max_nfev 假失败）。
    """
    from scipy.linalg import solveh_banded

    x = np.asarray(x0, dtype=np.float64).copy()
    n = x.size
    if n == 0 or not np.all(np.isfinite(x)):
        return SimpleNamespace(success=False, x=x, nfev=0, cost=float("nan"))

    r = residuals_fn(x, *args)
    if not np.all(np.isfinite(r)):
        return SimpleNamespace(success=False, x=x, nfev=1, cost=float("nan"))
    cost = 0.5 * float(np.dot(r, r))
    ab, g = normal_fn(x, r, *args)
    bw = ab.shape[0] - 1
    if not (np.all(np.isfinite(ab)) and np.all(np.isfinite(g))):
        return SimpleNamespace(success=False, x=x, nfev=1, cost=cost)
    if float(np.max(np.abs(g))) <= gtol:
        return SimpleNamespace(success=True, x=x, nfev=1, cost=cost)

    d_scale = np.maximum(ab[bw], 1.0)
    lam = 1e-6
    nu = 2.0
    nfev = 1
    for _ in range(max_iter):
        H = ab.copy()
        H[bw] += lam * d_scale
        try:
            dx = solveh_banded(H, -g, lower=False, overwrite_ab=True,
                               overwrite_b=True, check_finite=False)
        except Exception:
            lam *= nu
            nu *= 2.0
            if lam > 1e12:
                break
            continue
        if dx.shape != (n,) or not np.all(np.isfinite(dx)):
            lam *= nu
            nu *= 2.0
            if lam > 1e12:
                break
            continue
        step_inf = float(np.max(np.abs(dx)))
        if step_inf <= xtol:
            return SimpleNamespace(success=True, x=x, nfev=nfev, cost=cost)
        x_new = x + dx
        r_new = residuals_fn(x_new, *args)
        nfev += 1
        if not np.all(np.isfinite(r_new)):
            lam *= nu
            nu *= 2.0
            if lam > 1e12:
                break
            continue
        cost_new = 0.5 * float(np.dot(r_new, r_new))
        dF = cost - cost_new
        dL = 0.5 * float(np.dot(dx, lam * d_scale * dx - g))
        if dF > 0.0 and dL > 0.0:
            x = x_new
            r = r_new
            rel_df = dF / max(cost, 1.0)
            cost = cost_new
            rho = dF / dL
            lam = max(1e-12, lam * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3))
            nu = 2.0
            if rel_df <= ftol or step_inf <= xtol:
                return SimpleNamespace(success=True, x=x, nfev=nfev, cost=cost)
            ab, g = normal_fn(x, r, *args)
            if not (np.all(np.isfinite(ab)) and np.all(np.isfinite(g))):
                return SimpleNamespace(success=False, x=x, nfev=nfev, cost=cost)
            if float(np.max(np.abs(g))) <= gtol:
                return SimpleNamespace(success=True, x=x, nfev=nfev, cost=cost)
            d_scale = np.maximum(ab[bw], 1.0)
        else:
            lam *= nu
            nu *= 2.0
            if lam > 1e12:
                if step_inf <= xtol * 10.0 or float(np.max(np.abs(g))) <= gtol * 10.0:
                    return SimpleNamespace(success=True, x=x, nfev=nfev, cost=cost)
                return SimpleNamespace(success=False, x=x, nfev=nfev, cost=cost)
    return SimpleNamespace(
        success=bool(float(np.max(np.abs(g))) <= gtol * 10.0),
        x=x, nfev=nfev, cost=cost,
    )


def _elastic_merge(T: np.ndarray, dist: np.ndarray, anchors: list[dict[str, Any]],
                   R_G: np.ndarray, t_G: np.ndarray, *, elastic: float, tail_m: float,
                   holdout_frac: float, seed: int, irls_rounds: int) -> dict[str, Any]:
    """P0.2 弹性锚定位姿图：节点=(x,y,yaw)（z 不动），里程边保形 + 跨会话锚绝对观测。

    ⚠️ 两个学费（Docs/P0.2）：yaw 残差全程无 wrap（unwrap+锚分支对齐，±π 缝隙毁导数）；
    里程边 σ 必须按步长弹性（0.05+elastic·step），恒定刚性拉不动累积漂移。
    使用解析法方程 + 带状 Cholesky（半带宽 5，LAPACK ``dpbsv``）直接 LM 求解，
    千帧级长会话从数十秒假超时降到数十毫秒精确收敛。
    """
    from scipy.optimize import least_squares

    N = len(T)
    NE = N - 1
    if N < 1 or not (np.all(np.isfinite(T)) and np.all(np.isfinite(dist))
                     and np.all(np.isfinite(R_G)) and np.all(np.isfinite(t_G))):
        empty_xy = np.full((N, 2), np.nan, dtype=np.float64)
        empty_yaw = np.full(N, np.nan, dtype=np.float64)
        return {"xy": empty_xy, "yaw": empty_yaw, "xy0": empty_xy, "head_u": empty_yaw,
                "n_train": 0, "n_holdout": 0,
                "train_med": None, "train_p90": None,
                "holdout_med": None, "holdout_p90": None,
                "e_train": np.zeros(0), "moved": np.full(N, np.nan, dtype=np.float64),
                "sol_success": False, "x_finite": False}
    dp = T[1:, :2, 3] - T[:-1, :2, 3]
    step = np.linalg.norm(dp, axis=1)
    sig_od = np.column_stack([0.05 + elastic * step, 0.05 + elastic * step,
                              0.01 + 0.2 * elastic * step])
    inv_od0 = 1.0 / sig_od[:, 0]
    inv_od1 = 1.0 / sig_od[:, 1]
    inv_od2 = 1.0 / sig_od[:, 2]
    inv_od2_sq = inv_od2 * inv_od2
    sig_an = np.array([0.35, 0.35, 0.05])
    inv_an0, inv_an1, inv_an2 = 1.0 / sig_an[0], 1.0 / sig_an[1], 1.0 / sig_an[2]
    # 里程边与 gauge 初值均构造严格 2×2 正交 SO(2) 旋转矩阵，避免 HMD pitch/roll 把 T[:2,:2] 缩成 cos θ。
    head_u = np.unwrap(np.arctan2(T[:, 1, 0], T[:, 0, 0]))
    ch, sh = np.cos(head_u[:NE]), np.sin(head_u[:NE])
    d_meas = np.column_stack([ch * dp[:, 0] + sh * dp[:, 1],
                              -sh * dp[:, 0] + ch * dp[:, 1]])
    dyaw_meas = np.diff(head_u)
    yg = math.atan2(float(R_G[1, 0]), float(R_G[0, 0]))
    cg, sg = math.cos(yg), math.sin(yg)
    R_G2 = np.array([[cg, -sg], [sg, cg]], dtype=np.float64)
    xy0 = T[:, :2, 3] @ R_G2.T + t_G[:2]
    yaw0 = head_u + yg
    for a in anchors:                                 # 锚 yaw 分支对齐（无缠绕）
        d = a["ayaw"] - yaw0[a["row"]]
        a["ayaw_adj"] = yaw0[a["row"]] + (d + math.pi) % (2 * math.pi) - math.pi

    # 留出：尾段锚按 new_kf 分组（A/B 铁律——验证集不参与优化）；至少保留 1 个训练锚行
    all_rows = {a["row"] for a in anchors}
    rows_tail = sorted({a["row"] for a in anchors if a["dist"] > tail_m})
    te_rows: set[int] = set()
    if rows_tail and holdout_frac > 0 and len(all_rows) > 1:
        frac = min(1.0, float(holdout_frac))
        n_te = min(len(all_rows) - 1, len(rows_tail), max(1, int(frac * len(rows_tail))))
        rng = np.random.default_rng(seed)
        te_rows = set(rng.choice(rows_tail, size=n_te, replace=False).tolist())
    tr_an = [a for a in anchors if a["row"] not in te_rows]
    te_an = [a for a in anchors if a["row"] in te_rows]

    tr_rows = np.array([a["row"] for a in tr_an], dtype=np.intp)
    tr_c0 = 3 * tr_rows
    tr_c1 = tr_c0 + 1
    tr_c2 = tr_c0 + 2
    tr_ax = np.array([a["ax"] for a in tr_an], dtype=np.float64)
    tr_ay = np.array([a["ay"] for a in tr_an], dtype=np.float64)
    tr_ayaw = np.array([a["ayaw_adj"] for a in tr_an], dtype=np.float64)
    M = len(tr_an)
    n_res = NE * 3 + M * 3
    n_var = 3 * N
    bw = min(5, n_var - 1)
    base_an = NE * 3

    def residuals(x, _an_list, aw_cur):
        X = x.reshape(N, 3)
        xy, th = X[:, :2], X[:, 2]
        r = np.empty(n_res, dtype=np.float64)
        if NE:
            d = xy[1:] - xy[:NE]
            c, s = np.cos(th[:NE]), np.sin(th[:NE])
            r[0:base_an:3] = ((c * d[:, 0] + s * d[:, 1]) - d_meas[:, 0]) * inv_od0
            r[1:base_an:3] = ((-s * d[:, 0] + c * d[:, 1]) - d_meas[:, 1]) * inv_od1
            r[2:base_an:3] = (np.diff(th) - dyaw_meas) * inv_od2
        r[base_an + 0::3] = (xy[tr_rows, 0] - tr_ax) * (inv_an0 * aw_cur)
        r[base_an + 1::3] = (xy[tr_rows, 1] - tr_ay) * (inv_an1 * aw_cur)
        r[base_an + 2::3] = (th[tr_rows] - tr_ayaw) * (inv_an2 * aw_cur)
        return r

    def normal_eqs(x, r, _an_list, aw_cur):
        """直接组装上带状 ``J^T J``（shape ``(bw+1, 3N)``）与梯度 ``g = J^T r``。"""
        X = x.reshape(N, 3)
        xy, th = X[:, :2], X[:, 2]
        ab = np.zeros((bw + 1, n_var), dtype=np.float64)
        g = np.zeros(n_var, dtype=np.float64)
        if NE:
            d = xy[1:] - xy[:NE]
            dx, dy = d[:, 0], d[:, 1]
            c, s = np.cos(th[:NE]), np.sin(th[:NE])
            c0, s0 = c * inv_od0, s * inv_od0
            c1, s1 = c * inv_od1, s * inv_od1
            dt0 = (-s * dx + c * dy) * inv_od0
            dt1 = (-c * dx - s * dy) * inv_od1
            a0 = (-c0, -s0, dt0, c0, s0)
            a1 = (s1, -c1, dt1, -s1, c1)
            r0 = r[0:base_an:3]
            r1 = r[1:base_an:3]
            r2 = r[2:base_an:3]
            for p in range(5):
                g[p:base_an + p:3] += a0[p] * r0 + a1[p] * r1
                a0p, a1p = a0[p], a1[p]
                for q in range(p, 5):
                    ab[bw - (q - p), q:base_an + q:3] += a0p * a0[q] + a1p * a1[q]
            w2_r = inv_od2 * r2
            g[2:base_an + 2:3] -= w2_r
            g[5:base_an + 5:3] += w2_r
            ab[bw, 2:base_an + 2:3] += inv_od2_sq
            ab[bw - 3, 5:base_an + 5:3] -= inv_od2_sq
            ab[bw, 5:base_an + 5:3] += inv_od2_sq
        wa0 = inv_an0 * aw_cur
        wa1 = inv_an1 * aw_cur
        wa2 = inv_an2 * aw_cur
        np.add.at(ab[bw], tr_c0, wa0 * wa0)
        np.add.at(ab[bw], tr_c1, wa1 * wa1)
        np.add.at(ab[bw], tr_c2, wa2 * wa2)
        np.add.at(g, tr_c0, wa0 * r[base_an + 0::3])
        np.add.at(g, tr_c1, wa1 * r[base_an + 1::3])
        np.add.at(g, tr_c2, wa2 * r[base_an + 2::3])
        return ab, g

    def residuals_of(alist, xy_, yaw_):
        return np.array([math.hypot(xy_[a["row"], 0] - a["ax"], xy_[a["row"], 1] - a["ay"])
                         for a in alist])

    xy, yaw = xy0.copy(), yaw0.copy()
    x_finite = bool(np.all(np.isfinite(xy)) and np.all(np.isfinite(yaw)))
    sol_success = False
    use_patched_lsq = _is_scipy_lsq_patched(least_squares)
    jacobian_fn: Any = None
    if use_patched_lsq and tr_an:
        from scipy.sparse import csc_matrix
        e_idx = np.arange(NE, dtype=np.intp)
        r0_i, r1_i, r2_i = 3 * e_idx, 3 * e_idx + 1, 3 * e_idx + 2
        cx0, cy0, ct0 = 3 * e_idx, 3 * e_idx + 1, 3 * e_idx + 2
        cx1, cy1, ct1 = 3 * e_idx + 3, 3 * e_idx + 4, 3 * e_idx + 5
        a_idx = np.arange(M, dtype=np.intp)
        ar0 = base_an + 3 * a_idx
        jac_rows = np.concatenate([
            r0_i, r0_i, r0_i, r0_i, r0_i,
            r1_i, r1_i, r1_i, r1_i, r1_i,
            r2_i, r2_i,
            ar0, ar0 + 1, ar0 + 2,
        ])
        jac_cols = np.concatenate([
            cx0, cy0, ct0, cx1, cy1,
            cx0, cy0, ct0, cx1, cy1,
            ct0, ct1,
            tr_c0, tr_c1, tr_c2,
        ])

        def _jacobian(x, _an_list, aw_cur):
            X = x.reshape(N, 3)
            xy_, th_ = X[:, :2], X[:, 2]
            if NE:
                d = xy_[1:] - xy_[:NE]
                dx, dy = d[:, 0], d[:, 1]
                c, s = np.cos(th_[:NE]), np.sin(th_[:NE])
                c0, s0 = c * inv_od0, s * inv_od0
                c1, s1 = c * inv_od1, s * inv_od1
                dt0 = (-s * dx + c * dy) * inv_od0
                dt1 = (-c * dx - s * dy) * inv_od1
                vals = np.concatenate([
                    -c0, -s0, dt0, c0, s0,
                    s1, -c1, dt1, -s1, c1,
                    -inv_od2, inv_od2,
                    inv_an0 * aw_cur, inv_an1 * aw_cur, inv_an2 * aw_cur,
                ])
            else:
                vals = np.concatenate([inv_an0 * aw_cur, inv_an1 * aw_cur, inv_an2 * aw_cur])
            return csc_matrix((vals, (jac_rows, jac_cols)), shape=(n_res, n_var))

        jacobian_fn = _jacobian

    if tr_an:
        ws = np.maximum(np.array([a["w"] for a in tr_an], dtype=np.float64), 1e-6)
        aw = np.sqrt(ws / ws.mean())
        cau = np.ones(len(tr_an))
        for _ in range(max(1, irls_rounds)):
            x_init = np.column_stack([xy, yaw]).ravel()
            if not np.all(np.isfinite(x_init)):
                sol_success = False
                x_finite = False
                break
            w_cur = aw * np.sqrt(cau)
            try:
                if use_patched_lsq:
                    sol = least_squares(residuals, x_init, jac=jacobian_fn,
                                        args=(tr_an, w_cur), method="trf", max_nfev=200)
                else:
                    sol = _solve_banded_lm(residuals, normal_eqs, x_init, args=(tr_an, w_cur))
            except (ValueError, np.linalg.LinAlgError):
                sol_success = False
                x_finite = False
                break
            x_arr = np.asarray(sol.x, dtype=np.float64)
            if x_arr.shape != (3 * N,) or not np.all(np.isfinite(x_arr)):
                sol_success = False
                x_finite = False
                break
            sol_success = bool(getattr(sol, "success", False))
            X = x_arr.reshape(N, 3)
            xy, yaw = X[:, :2].copy(), X[:, 2].copy()
            e = np.hypot(xy[tr_rows, 0] - tr_ax, xy[tr_rows, 1] - tr_ay)
            cau = 1.0 / (1.0 + (e / 0.8) ** 2)            # Cauchy IRLS 抗坏锚

    e_tr = residuals_of(tr_an, xy, yaw) if tr_an else np.zeros(0)
    e_te = residuals_of(te_an, xy, yaw) if te_an else np.zeros(0)
    return {"xy": xy, "yaw": yaw, "xy0": xy0, "head_u": head_u,
            "n_train": len(tr_an), "n_holdout": len(te_an),
            "train_med": float(np.median(e_tr)) if len(e_tr) else None,
            "train_p90": float(np.percentile(e_tr, 90)) if len(e_tr) else None,
            "holdout_med": float(np.median(e_te)) if len(e_te) else None,
            "holdout_p90": float(np.percentile(e_te, 90)) if len(e_te) else None,
            "e_train": e_tr,
            "moved": np.linalg.norm(xy - xy0, axis=1),
            "sol_success": bool(sol_success and x_finite),
            "x_finite": bool(x_finite)}


def _group_constraints(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """将全量约束一次性按 ``(new_sid, old_sid)`` 分桶，免去多对对齐时重复解析 10 MB JSONL。"""
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in rows:
        ns, os_ = c.get("new_sid"), c.get("old_sid")
        if ns is None or os_ is None:
            continue
        by_pair.setdefault((str(ns), str(os_)), []).append(c)
    return by_pair


def _invert_constraint(c: dict[str, Any]) -> dict[str, Any] | None:
    """将 ``new → old`` 约束刚体求逆为 ``old → new``（``R_ba = R_ab^T, t_ba = -R_ab^T t_ab``）。"""
    ns, os_ = c.get("new_sid"), c.get("old_sid")
    nk, ok = c.get("new_kf"), c.get("old_kf")
    if ns is None or os_ is None or nk is None or ok is None:
        return None
    try:
        R_ab = np.asarray(c["R_ab"], np.float64)
        t_ab = np.asarray(c["t_ab"], np.float64)
        inliers = float(c["inliers"])
    except (KeyError, TypeError, ValueError):
        return None
    if R_ab.shape != (3, 3) or t_ab.shape != (3,) or not (np.all(np.isfinite(R_ab)) and np.all(np.isfinite(t_ab))):
        return None
    Rt = R_ab.T
    ti = -(Rt @ t_ab)
    if not np.all(np.isfinite(ti)):
        return None
    return {
        "new_sid": str(os_), "new_kf": int(ok),
        "old_sid": str(ns), "old_kf": int(nk),
        "inliers": inliers,
        "R_ab": Rt, "t_ab": ti,
        "inverted": True,
    }


def _group_constraints_bidir(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """双向约束分桶：同时收录正向 ``(new, old)`` 与刚体求逆后的反向 ``(old, new)`` 约束。"""
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in rows:
        ns, os_ = c.get("new_sid"), c.get("old_sid")
        if ns is None or os_ is None:
            continue
        u, v = str(ns), str(os_)
        if u == v:
            continue
        by_pair.setdefault((u, v), []).append(c)
        inv = _invert_constraint(c)
        if inv is not None:
            by_pair.setdefault((v, u), []).append(inv)
    return by_pair


def _commit_align_payload(world_dir: Path, out: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """将 ``_align_into_core`` 算好的结果原子落盘（先 align_*.json 再 merged_*.npz），并清理同会话旧父残留。"""
    new_sid = str(payload["new_sid"])
    old_sid = str(payload["old_sid"])
    base_sid = str(payload["base_sid"])
    g = payload["g"]
    m = payload["m"]
    xdir = Path(world_dir) / "xsession"
    xdir.mkdir(parents=True, exist_ok=True)
    mp = xdir / f"merged_{new_sid}_into_{old_sid}.npz"
    jp = xdir / f"align_{new_sid}_into_{old_sid}.json"
    tr_med_f = _finite_float(m.get("train_med"))
    tr_med_val = tr_med_f if tr_med_f is not None else 1.0
    thr = max(2.0 * float(tr_med_val), 1.0)       # 内外点掩码（供证据加权参考）
    rec = {"wall": round(time.time(), 1), "method": "anchored_pose_graph_v1",
           "new_sid": new_sid, "old_sid": old_sid, "parent_sid": old_sid,
           "base_sid": base_sid,
           **{k: v for k, v in out.items() if k not in ("ok", "written")},
           "gauge_R_G": [[round(float(v), 5) for v in row] for row in g["R_G"]],
           # 掩码只对训练锚（len = train.n）；留出锚不参与优化故无残差
           "inlier_note": "per TRAIN anchor, len==train.n; holdout anchors excluded",
           "inlier": [bool(v) for v in (m["e_train"] < thr)]}
    # 先原子写 align_*.json，再原子写 merged_*.npz 作为提交点，避免并发读到新 merged 配旧/缺失 align。
    _write_json(jp, rec)
    _write_npz_atomic(mp, ids=payload["ids"], T_map=payload["T_out"], dist_m=payload["dist"],
                      base_sid=base_sid, parent_sid=old_sid,
                      method="anchored_pose_graph_v1")
    # 清理该会话此前指向其他旧父的过时 merged/align 文件（例如改根重对齐后防残留冲突）。
    for pattern, keep in ((f"merged_{new_sid}_into_*.npz", mp), (f"align_{new_sid}_into_*.json", jp)):
        try:
            for stale in xdir.glob(pattern):
                if stale != keep:
                    stale.unlink(missing_ok=True)
        except OSError:
            pass
    out["written"] = True
    out["merged"] = str(mp)
    out["align"] = str(jp)
    return out


def _raw_pose_table(world_dir: Path, sid: str) -> dict[str, Any] | None:
    try:
        with np.load(Path(world_dir) / "sessions" / sid / "poses.npz") as z:
            ids = np.asarray(z["ids"], np.int64)
            return {"ids": ids, "T_map": np.asarray(z["T_map"], np.float64),
                    "dist_m": np.asarray(z["dist_m"], np.float64),
                    "source": "raw", "base_sid": None, "parent_sid": None}
    except _NPZ_LOAD_ERRORS:
        return None


def _align_into_core(world_dir: Path, new_sid: str, old_sid: str, *, tail_m: float = 100.0,
                     holdout_frac: float = 0.3, elastic: float = 0.15, seed: int = 7,
                     irls_rounds: int = 4, min_constraints: int = 8,
                     extra_old_sids: Sequence[str] | None = None,
                     min_extra_constraints: int = 4,
                     bidirectional: bool = False,
                     _cons_by_pair: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
                     _raw_refs: set[str] | None = None,
                     ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """执行一次对齐计算但不写盘，返回 ``(out, payload)`` 供门控通过后直接复用落盘。

    支持多父联合锚定（``extra_old_sids``）：仅纳入与主父 ``old_sid`` 处于**同一 ``base_sid`` 系**
    且约束数 ≥ ``min_extra_constraints`` 的已落位参考会话，把跨分支闭环约束一并喂入带状 LM。
    """
    world_dir = Path(world_dir)
    # 新会话**必须**读原表：它可能已被对齐过，拿 merged 当输入会把同一修正叠第二次。
    try:
        with np.load(world_dir / "sessions" / new_sid / "poses.npz") as z:
            ids = np.asarray(z["ids"], np.int64)
            T = np.asarray(z["T_map"], np.float64)
            dist = np.asarray(z["dist_m"], np.float64)
    except _NPZ_LOAD_ERRORS as exc:
        return {"ok": False, "written": False, "reason": f"poses_unreadable:{type(exc).__name__}"}, None
    if not (np.all(np.isfinite(T)) and np.all(np.isfinite(dist))):
        return {"ok": False, "written": False, "reason": "non_finite_poses"}, None

    def _load_ref(sid: str) -> dict[str, Any] | None:
        if _raw_refs is not None and sid in _raw_refs:
            return _raw_pose_table(world_dir, sid)
        return session_pose_table(world_dir, sid)

    # 旧会话（主父基准）：优先已采纳的 merged 表 ⇒ 链式采纳（C→B、B→A）时 C 落在最终基准系，
    # base_sid 随之往上传（同时持久化直接父 parent_sid=old_sid 供 _chain_sids 逐跳查新）。
    old_tab = _load_ref(old_sid)
    if old_tab is None:
        return {"ok": False, "written": False, "reason": "poses_unreadable:OSError"}, None
    base_sid = str(old_tab.get("base_sid") or old_sid)

    if _cons_by_pair is None:
        try:
            all_cons = _read_constraints(world_dir)
        except OSError as exc:
            return {"ok": False, "written": False, "reason": f"constraints_unreadable:{type(exc).__name__}"}, None
        if all_cons is None:
            return {"ok": False, "written": False, "reason": "no_constraints"}, None
        by_pair_local = _group_constraints_bidir(all_cons) if bidirectional else _group_constraints(all_cons)
    else:
        by_pair_local = _cons_by_pair

    ref_specs: list[tuple[str, dict[int, np.ndarray], list[dict[str, Any]]]] = [
        (str(old_sid),
         {int(k): Tm for k, Tm in zip(old_tab["ids"], old_tab["T_map"])},
         list(by_pair_local.get((str(new_sid), str(old_sid)), []))),
    ]
    seen_refs = {str(new_sid), str(old_sid)}
    min_extra = max(1, int(min_extra_constraints))
    for esid in (extra_old_sids or ()):
        es = str(esid)
        if es in seen_refs:
            continue
        seen_refs.add(es)
        econs = by_pair_local.get((str(new_sid), es), [])
        if len(econs) < min_extra:
            continue
        etab = _load_ref(es)
        if etab is None:
            continue
        # 绝不混 gauge：额外参考会话必须与主父同根（同在 base_sid 坐标系下）。
        if str(etab.get("base_sid") or es) != base_sid:
            continue
        ref_specs.append((es, {int(k): Tm for k, Tm in zip(etab["ids"], etab["T_map"])}, list(econs)))

    total_cons = sum(len(cs) for _, _, cs in ref_specs)
    if total_cons < int(min_constraints):
        return {"ok": False, "written": False, "reason": "too_few_constraints", "n": total_cons,
                "threshold": int(min_constraints)}, None

    # 锚：汇总主父与同根参考会话的约束 → base_sid 世界系绝对观测（p_pred/yaw_pred）
    row_of = {int(k): r for r, k in enumerate(ids)}
    anchors = []
    sel: list[tuple[dict[str, Any], np.ndarray]] = []
    used_ref_sids: list[str] = []
    for ref_sid, T_ref, cs in ref_specs:
        n_before = len(anchors)
        for c in cs:
            try:
                Tj = T_ref.get(int(c["old_kf"]))
                r = row_of.get(int(c["new_kf"]))
                if Tj is None or r is None:
                    continue
                R_ab = np.asarray(c["R_ab"], np.float64)
                t_ab = np.asarray(c["t_ab"], np.float64)
                w_val = float(c["inliers"])
            except (KeyError, TypeError, ValueError):
                continue
            if R_ab.shape != (3, 3) or t_ab.shape != (3,):
                continue
            R_pred = Tj[:3, :3] @ R_ab
            p_pred = Tj[:3, :3] @ t_ab + Tj[:3, 3]
            anchors.append({"row": r, "ax": p_pred[0], "ay": p_pred[1],
                            "ayaw": math.atan2(R_pred[1, 0], R_pred[0, 0]),
                            "w": w_val, "dist": float(dist[r])})
            sel.append((c, Tj))
        if len(anchors) > n_before:
            used_ref_sids.append(ref_sid)
    if len(anchors) < int(min_constraints):
        return {"ok": False, "written": False, "reason": "too_few_valid_anchors", "n": len(anchors),
                "threshold": int(min_constraints)}, None

    # P0.1 gauge 初值
    R_old = np.array([Tj[:3, :3] for _, Tj in sel])
    p_old = np.array([Tj[:3, 3] for _, Tj in sel])
    R_ab = np.array([np.asarray(c["R_ab"], np.float64) for c, _ in sel])
    t_ab = np.array([np.asarray(c["t_ab"], np.float64) for c, _ in sel])
    R_new = np.array([T[row_of[int(c["new_kf"])]][:3, :3] for c, _ in sel])
    p_new = np.array([T[row_of[int(c["new_kf"])]][:3, 3] for c, _ in sel])
    wts = np.array([float(c["inliers"]) for c, _ in sel])
    g = estimate_gauge(R_old, p_old, R_ab, t_ab, R_new, p_new, wts)
    if g is None:
        return {"ok": False, "written": False, "reason": "gauge_degenerate"}, None

    m = _elastic_merge(T, dist, anchors, g["R_G"], g["t_G"], elastic=elastic, tail_m=tail_m,
                       holdout_frac=holdout_frac, seed=seed, irls_rounds=irls_rounds)

    def _rfin(val: Any, nd: int) -> float | None:
        fv = _finite_float(val)
        return round(fv, nd) if fv is not None else None

    T_out = T.copy()
    x_finite = bool(m.get("x_finite", np.all(np.isfinite(m["xy"])) and np.all(np.isfinite(m["yaw"]))))
    if x_finite:
        # 仅绕世界 z 轴旋转 (yaw_new - yaw_old)，完整保留 HMD 原始 pitch/roll（同 pose_graph4.py）。
        with np.errstate(over="ignore", invalid="ignore"):
            T_out[:, :2, 3] = m["xy"]
            head_u = m.get("head_u")
            if head_u is None:
                head_u = np.unwrap(np.arctan2(T[:, 1, 0], T[:, 0, 0]))
            dyaw = np.asarray(m["yaw"], np.float64) - np.asarray(head_u, np.float64)
            c_dy, s_dy = np.cos(dyaw), np.sin(dyaw)
            Rz = np.zeros((len(dyaw), 3, 3), dtype=np.float64)
            Rz[:, 0, 0] = c_dy
            Rz[:, 0, 1] = -s_dy
            Rz[:, 1, 0] = s_dy
            Rz[:, 1, 1] = c_dy
            Rz[:, 2, 2] = 1.0
            T_out[:, :3, :3] = Rz @ T[:, :3, :3]
    T_out_finite = bool(np.all(np.isfinite(T_out)))
    finite = bool(x_finite and T_out_finite)
    sol_success = bool(m.get("sol_success", False)) and finite
    moved = np.asarray(m["moved"], np.float64)

    out: dict[str, Any] = {
        "ok": finite, "written": False,
        "new_sid": new_sid, "old_sid": old_sid,
        "ref_sids": used_ref_sids,
        "n_constraints": total_cons, "n_anchors": len(anchors),
        "sol_success": sol_success, "finite": finite,
        "x_finite": x_finite, "T_out_finite": T_out_finite,
        "gauge": {"R_dev_deg": _rfin(g["R_dev_deg"], 2),
                  "pos_med_m": _rfin(g["pos_med"], 3),
                  "rot_med_deg": _rfin(g["rot_med"], 2),
                  "n_inlier": int(g["n_inlier"]), "n": int(g["n"]),
                  "t_G": [round(float(v), 4) for v in g["t_G"]]},
        "train": {"n": int(m["n_train"]),
                  "med_m": _rfin(m["train_med"], 3),
                  "p90_m": _rfin(m["train_p90"], 3)},
        "holdout": {"n": int(m["n_holdout"]),
                    "med_m": _rfin(m["holdout_med"], 3),
                    "p90_m": _rfin(m["holdout_p90"], 3)},
        "moved_m": {"head_med": _rfin(np.median(moved[dist <= tail_m]), 3)
                    if (dist <= tail_m).any() else None,
                    "tail_med": _rfin(np.median(moved[dist > tail_m]), 3)
                    if (dist > tail_m).any() else None,
                    "max": _rfin(moved.max(), 3) if len(moved) else None}}
    if not finite:
        out["reason"] = "non_finite_solution"
        return out, None
    payload = {"ids": ids, "T_out": T_out, "dist": dist, "base_sid": base_sid,
               "old_sid": old_sid, "new_sid": new_sid, "g": g, "m": m}
    return out, payload


def align_into(world_dir: Path, new_sid: str, old_sid: str, *, tail_m: float = 100.0,
               holdout_frac: float = 0.3, elastic: float = 0.15, seed: int = 7,
               irls_rounds: int = 4, write: bool = True,
               min_constraints: int = 8,
               extra_old_sids: Sequence[str] | None = None,
               bidirectional: bool = False,
               _cons_by_pair: dict[tuple[str, str], list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """把新会话对齐进旧会话世界系（P0.1 gauge 初值 + P0.2 弹性位姿图），产物与原表并存。

    ``min_constraints``：采纳门槛（默认 8，与 ``XSessionConfig.align_min_constraints`` 同源）——
    **原始约束数**与**有效锚数**都少于此数就拒绝（世界树 pass 用它当桥门槛）。
    产物（write=True 时，均在世界 ``xsession/`` 下，**不碰 sessions/*/poses.npz 原表**）：
      * ``align_<new>_into_<old>.json``：gauge/优化/留出统计 + 逐锚内外点掩码；
      * ``merged_<new>_into_<old>.npz``：修正整表（ids/T_map/dist_m + base_sid/parent_sid/method）。
    返回 dict（ok/reason + 统计）；输入缺口返回 ok=False（不抛，供后台线程直接消费）。
    """
    out, payload = _align_into_core(
        world_dir, new_sid, old_sid, tail_m=tail_m, holdout_frac=holdout_frac,
        elastic=elastic, seed=seed, irls_rounds=irls_rounds,
        min_constraints=min_constraints, extra_old_sids=extra_old_sids,
        bidirectional=bidirectional, _cons_by_pair=_cons_by_pair)
    if write and payload is not None:
        _commit_align_payload(Path(world_dir), out, payload)
    return out


def align_into_auto(world_dir: Path, new_sid: str, cfg: XSessionConfig) -> dict[str, Any]:
    """会话末自动采纳入口：按约束数降序挑选旧会话（并联合同根已对齐邻会话锚），单次求解过严格质量闸后落盘。"""
    try:
        cons = _read_constraints(Path(world_dir))
    except OSError as exc:
        return {"ok": False, "written": False, "reason": f"constraints_unreadable:{type(exc).__name__}"}
    if cons is None:
        return {"ok": False, "written": False, "reason": "no_constraints"}
    by_pair = _group_constraints(cons)
    per: dict[str, int] = {os_: len(lst) for (ns, os_), lst in by_pair.items() if ns == str(new_sid)}
    if not per:
        return {"ok": False, "written": False, "reason": "no_constraints_for_session"}
    ranked = sorted(per.items(), key=lambda kv: (-kv[1], kv[0]))
    best_sid, best_n = ranked[0]
    min_c = int(cfg.align_min_constraints)
    if best_n < min_c:
        return {"ok": False, "written": False, "reason": "too_few_constraints",
                "best_old_sid": best_sid, "n": best_n,
                "threshold": min_c}
    attempts: list[dict[str, Any]] = []
    first_prev: dict[str, Any] | None = None
    first_why: str | None = None
    all_peers = [os_ for os_, _ in ranked]
    for old_sid, n in ranked:
        if n < min_c:
            break
        extra = [s for s in all_peers if s != old_sid]
        prev, payload = _align_into_core(
            world_dir, new_sid, old_sid,
            tail_m=cfg.align_tail_m, holdout_frac=cfg.align_holdout_frac,
            elastic=cfg.align_elastic,
            min_constraints=min_c, extra_old_sids=extra, _cons_by_pair=by_pair)
        if not prev.get("ok") or payload is None:
            attempts.append({"old_sid": old_sid, "n": n, "reason": prev.get("reason")})
            if first_prev is None:
                first_prev = prev
            continue
        gate_ok, gate_why = _align_gate(prev)
        if not gate_ok and len(prev.get("ref_sids") or ()) > 1:
            # 多父联合未过闸时退回纯主父复核一次，确保绝不劣于单父基线
            prev_sp, payload_sp = _align_into_core(
                world_dir, new_sid, old_sid,
                tail_m=cfg.align_tail_m, holdout_frac=cfg.align_holdout_frac,
                elastic=cfg.align_elastic,
                min_constraints=min_c, _cons_by_pair=by_pair)
            if prev_sp.get("ok") and payload_sp is not None:
                ok_sp, why_sp = _align_gate(prev_sp)
                if ok_sp:
                    prev, payload, gate_ok, gate_why = prev_sp, payload_sp, ok_sp, why_sp
        if not gate_ok:
            attempts.append({"old_sid": old_sid, "n": n, "reason": "gate_rejected",
                             "gate_reason": gate_why})
            if first_prev is None:
                first_prev, first_why = prev, gate_why
            continue
        try:
            real = _commit_align_payload(Path(world_dir), dict(prev), payload)
        except OSError as exc:
            real = {"ok": False, "written": False, "reason": f"write_failed:{type(exc).__name__}"}
        if real.get("ok") and real.get("written"):
            return real
        attempts.append({"old_sid": old_sid, "n": n, "reason": real.get("reason", "write_failed")})
        if first_prev is None:
            first_prev = real
    if first_prev is not None and first_why is not None:
        return {**{k: v for k, v in first_prev.items() if k not in ("ok", "merged", "align")},
                "ok": False, "written": False, "skipped": True,
                "reason": f"gate_rejected:{first_why}", "gate_reason": first_why,
                "best_old_sid": best_sid, "attempts": attempts}
    base_fail = first_prev or {"reason": "align_failed"}
    return {**{k: v for k, v in base_fail.items() if k not in ("ok", "merged", "align")},
            "ok": False, "written": False, "skipped": True,
            "best_old_sid": best_sid, "attempts": attempts}


# ---- 世界树 pass（P0 §洞4：spanning tree —— 把多棵树并进同一坐标系）------------
# 跨会话采纳（align_into）是**逐对**的：世界里会各自长成多棵"树"（每棵各一个 gauge），
# 新会话落在哪棵取决于它看见了谁、看见多少。世界树 pass 补上"世界级"的那一步：
# 按约束图把够格的桥**链式**采纳进同一坐标系，产出一棵指向根的树 + 一份诚实的报告
#（分量 / 对外缺口 / 逐操作证据）。弱桥（低于 bridge_min 或过不了质量闸）**只报告不落盘**
# ——v1 铁律：宁可只报告，也不伪造修正。

_TREE_WRITE_GATE = {"min_holdout": 2, "holdout_med_max": 1.0}   # 落盘前质量闸（force 可关）
_ALIGN_WRITE_GATE = {
    **_TREE_WRITE_GATE,
    "min_inlier": 3,         # 同 estimate_gauge 硬下限
    "pos_med_max": 0.5,      # 同 estimate_gauge.pos_tol_m / PriorConfig.max_pos_med_m
    "rot_med_max": 5.0,      # 同 estimate_gauge.rot_tol_deg / PriorConfig.max_rot_med_deg
    "train_med_max": 1.0,    # 与 holdout_med_max 同量级（m）
}


def _effective_table_path(world_dir: Path, sid: str) -> Path | None:
    """该会话**实际生效**的位姿表文件（口径与 ``session_pose_table`` 一致）：
    合法 merged 就是它，否则原表；都没有返回 None。"""
    raw = Path(world_dir) / "sessions" / sid / "poses.npz"
    mp = _merged_table_path(world_dir, sid)
    if mp is not None:
        tab = session_pose_table(world_dir, sid)
        if tab is not None and tab["source"] == "merged":
            return mp
    return raw if raw.is_file() else None


def _chain_sids(world_dir: Path, sid: str, max_hops: int = 16) -> list[str] | None:
    """"已采纳链"上的 sid 列表（含自己、以坐标系终点结尾）；过期/改系/成环返回 None。

    优先沿直接父 ``parent_sid`` 逐跳上溯（旧版 ``merged_*.npz`` 缺该键时回退到文件名
    ``_merged_target`` 或 ``base_sid``），每一跳均校验：
      * ``merged_u`` 不早于直接父当前有效表（以及最终 ``base_sid`` 当前有效表）；
      * 全链 ``base_sid`` 一致且终点等于该 ``base_sid``（捕获中间父被重对齐或改系）。
    """
    chain, cur = [sid], sid
    seen = {sid}
    expected_base: str | None = None
    for _ in range(max_hops):
        tab = session_pose_table(world_dir, cur)
        if tab is None:
            return None
        base = tab.get("base_sid") if tab.get("source") == "merged" else None
        if not base or str(base) == cur:
            if expected_base is not None and cur != expected_base:
                return None
            return chain
        base_s = str(base)
        if expected_base is None:
            expected_base = base_s
        elif base_s != expected_base:
            return None
        mp = _merged_table_path(world_dir, cur)
        if mp is None:
            return None
        parent_raw = tab.get("parent_sid")
        nxt = str(parent_raw) if parent_raw else (_merged_target(mp, cur) or base_s)
        pp = _effective_table_path(world_dir, nxt)
        if pp is None:
            return None
        try:
            m_ns = mp.stat().st_mtime_ns
            if m_ns < pp.stat().st_mtime_ns:
                return None
            if base_s != nxt:
                bp = _effective_table_path(world_dir, base_s)
                if bp is None or m_ns < bp.stat().st_mtime_ns:
                    return None
        except OSError:                              # pragma: no cover - 竞态删除
            return None
        if nxt in seen:
            return None
        seen.add(nxt)
        chain.append(nxt)
        cur = nxt
    return None


def _constraint_edges(world_dir: Path) -> dict[tuple[str, str], int]:
    """扫 ``xsession/constraints.jsonl`` → 有向边计数 {(new, old): 条数}。

    方向即采纳方向：``new → old`` = "new 的帧看见了 old 的帧"，``align_into(new, old)`` 可用。
    计数口径与 align_into 的门槛一致（它就是逐条拿去当锚的）。坏行跳过（报告件不拖垮谁）。
    """
    out: dict[tuple[str, str], int] = {}
    try:
        rows = _read_constraints(Path(world_dir))
    except OSError:
        return out
    if not rows:
        return out
    for c in rows:
        ns, os_ = c.get("new_sid"), c.get("old_sid")
        if ns is None or os_ is None:
            continue
        k = (str(ns), str(os_))
        out[k] = out.get(k, 0) + 1
    return out


def _plan_tree(root: str, members: list[str], out_edges: dict[str, list[tuple[str, int]]],
               kf_of: dict[str, int], chains: dict[str, list[str] | None]) -> dict[str, Any]:
    """从 root 反向长出**指向 root 的树**（in-arborescence）。纯计算、不碰盘，选根与执行复用。

    * 只走"能采纳"方向的有向边 u→v（u 的帧看见过 v），边权 = 约束条数；
    * u 若已有新鲜**链**（u 被采纳进 b、边仍够格）⇒ 父 = b 并**等 b 先落位**：强链整段
      跟着基走（99 条的那条不会被 7 条的弱桥顶掉）；基落不了位，u 一起不动（只报告）；
    * 其余节点：到根距离（反向 BFS）近的先落位，父 = 已落位节点里边权最大者（树的最弱边
      尽量大）；同层先放"被别的会话链指着的基"，平手取会话规模、sid 升序（确定性）。
    """
    rev: dict[str, list[str]] = {}
    for u, lst in out_edges.items():
        for v, _c in lst:
            rev.setdefault(v, []).append(u)
    dist = {root: 0}
    dq = deque([root])
    while dq:
        v = dq.popleft()
        for u in rev.get(v, []):
            if u not in dist:
                dist[u] = dist[v] + 1
                dq.append(u)
    mem = set(members)
    bases = {ch[1] for ch in chains.values() if ch and len(ch) >= 2}
    chain_base: dict[str, str] = {}
    for u in members:
        ch = chains.get(u) or []
        if (len(ch) >= 2 and ch[1] != u and ch[1] in mem
                and any(v == ch[1] for v, _c in out_edges.get(u, []))):
            chain_base[u] = ch[1]

    def key(u: str) -> tuple:
        best = max((c for v, c in out_edges.get(u, []) if dist.get(v, 1 << 30) < dist.get(u, 1 << 30)),
                   default=0)
        return (dist.get(u, 1 << 30), 0 if u in bases else 1, -best, -kf_of.get(u, 0), u)

    order: list[str] = [root]
    parent: dict[str, tuple[str, int]] = {}
    pending = sorted((s for s in members if s != root), key=key)
    while pending:
        rest, progressed = [], False
        for u in pending:
            b = chain_base.get(u)
            if b is not None and b not in order:       # 链基还没落位：等它（链整段走）
                rest.append(u)
                continue
            if b is not None:                          # 挂回自己的链基（不另投强父，保链完整）
                parent[u] = (b, next(c for v, c in out_edges[u] if v == b))
            else:
                cand = [(c, v) for v, c in out_edges.get(u, []) if v in order]
                if not cand:                           # 等更强的父落位（或最后判不可达）
                    rest.append(u)
                    continue
                c, p = max(cand, key=lambda t: (t[0], t[1]))
                parent[u] = (p, c)
            order.append(u)
            progressed = True
        if not progressed:
            break
        pending = rest
    used = [c for _p, c in parent.values()]
    return {"root": root, "order": order, "parent": parent,
            "unreachable": sorted(set(members) - set(order)),
            "min_edge": min(used) if used else None, "total": sum(used)}


def _best_edge_of(sid: str, edges: dict[tuple[str, str], int],
                  bmin: int) -> dict[str, Any] | None:
    """该会话最强的一条跨会话边（含弱边）：给 unreachable 一个诚实解释（差多少才够桥）。"""
    best = None
    for (u, v), c in sorted(edges.items()):
        if sid not in (u, v):
            continue
        rec = ({"dir": "out", "peer": v, "count": c} if u == sid
               else {"dir": "in", "peer": u, "count": c})
        if best is None or c > best["count"]:
            best = {**rec, "meets_min": c >= bmin}
    return best


def _component_bridge(members: list[str], edges: dict[tuple[str, str], int],
                      bmin: int) -> dict[str, Any] | None:
    """该分量对外最强的一条边 = **合树的缺口**（含低于门槛的弱边）：还差多少才够桥。"""
    mem = set(members)
    best = None
    for (u, v), c in sorted(edges.items()):
        if (u in mem) == (v in mem):
            continue
        if best is None or c > best["count"]:
            best = {"new": u, "old": v, "count": c, "meets_min": c >= bmin}
    return best


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _tree_gate(out: dict[str, Any]) -> tuple[bool, str]:
    """落盘质量闸：预览够格吗（留出锚 ≥2 且留出中位 ≤1 m）。不够 ⇒ 只报告不落盘。"""
    if not isinstance(out, dict):
        return False, "invalid_record"
    ho = out.get("holdout")
    if not isinstance(ho, dict):
        return False, "holdout_missing"
    raw_n = ho.get("n")
    if isinstance(raw_n, bool):
        return False, f"holdout_bad_n:{raw_n}"
    try:
        n = int(raw_n or 0)
    except (TypeError, ValueError):
        return False, f"holdout_bad_n:{raw_n}"
    med = ho.get("med_m")
    if n < int(_TREE_WRITE_GATE["min_holdout"]):
        return False, f"holdout_too_few:{n}"
    med_f = _finite_float(med)
    if med_f is None or med_f < 0.0 or med_f > float(_TREE_WRITE_GATE["holdout_med_max"]):
        return False, f"holdout_med:{med}"
    return True, "ok"


def _align_gate(out: dict[str, Any], *, legacy_ok: bool = False) -> tuple[bool, str]:
    """严格落盘质量闸：复用 ``_tree_gate``，叠加求解成功、有限性与 gauge/train 残差校验。

    ``legacy_ok=True`` 仅用于 ``align_world_tree`` 核验历史 ``align_*.json``：
    旧版未写入的 ``sol_success`` / ``finite`` / ``gauge.rot_med_deg`` 缺省时放行，
    只要字段存在就严格校验（非真、非有限或超阈值仍拒）。
    """
    if not isinstance(out, dict):
        return False, "invalid_record"
    if "sol_success" in out or not legacy_ok:
        if out.get("sol_success") is not True:
            return False, "solver_failed"
    if "finite" in out or not legacy_ok:
        if out.get("finite") is not True:
            return False, "non_finite"
    for fk in ("x_finite", "T_out_finite"):
        if fk in out and out.get(fk) is not True:
            return False, "non_finite"
    g = out.get("gauge")
    if not isinstance(g, dict):
        return False, "gauge_missing"
    raw_in = g.get("n_inlier")
    if isinstance(raw_in, bool):
        return False, f"gauge_inliers_bad:{raw_in}"
    try:
        n_in = int(raw_in or 0)
    except (TypeError, ValueError):
        return False, f"gauge_inliers_bad:{raw_in}"
    if n_in < int(_ALIGN_WRITE_GATE["min_inlier"]):
        return False, f"gauge_inliers_too_few:{n_in}"
    pos_med = _finite_float(g.get("pos_med_m"))
    if pos_med is None or pos_med < 0.0 or pos_med > float(_ALIGN_WRITE_GATE["pos_med_max"]):
        return False, f"gauge_pos_med:{g.get('pos_med_m')}"
    if "rot_med_deg" in g or not legacy_ok:
        rot_med = _finite_float(g.get("rot_med_deg"))
        if rot_med is None or rot_med < 0.0 or rot_med > float(_ALIGN_WRITE_GATE["rot_med_max"]):
            return False, f"gauge_rot_med:{g.get('rot_med_deg')}"
    t_G = g.get("t_G")
    if t_G is not None and (not isinstance(t_G, (list, tuple))
                            or any(_finite_float(v) is None for v in t_G)):
        return False, "non_finite"
    tr = out.get("train")
    if not isinstance(tr, dict):
        return False, "train_missing"
    raw_trn = tr.get("n")
    if isinstance(raw_trn, bool):
        return False, f"train_bad_n:{raw_trn}"
    try:
        tr_n = int(raw_trn or 0)
    except (TypeError, ValueError):
        return False, f"train_bad_n:{raw_trn}"
    if tr_n < 1:
        return False, f"train_too_few:{tr_n}"
    tr_med = _finite_float(tr.get("med_m"))
    if tr_med is None or tr_med < 0.0 or tr_med > float(_ALIGN_WRITE_GATE["train_med_max"]):
        return False, f"train_med:{tr.get('med_m')}"
    for sec in (tr, out.get("holdout")):
        if isinstance(sec, dict) and sec.get("p90_m") is not None and _finite_float(sec.get("p90_m")) is None:
            return False, "non_finite"
    mv = out.get("moved_m")
    if isinstance(mv, dict):
        for v in mv.values():
            if v is not None and _finite_float(v) is None:
                return False, "non_finite"
    return _tree_gate(out)


def _merged_target(mp: Path, sid: str) -> str | None:
    prefix = f"merged_{sid}_into_"
    if mp.suffix == ".npz" and mp.name.startswith(prefix):
        return mp.stem[len(prefix):]
    return None


def _verify_existing_align(world_dir: Path, sid: str) -> tuple[bool, str, str | None]:
    """核验 ``sid`` 当前生效的 ``merged_*.npz`` 与对应 ``align_*.json`` 是否有效且过质量闸。"""
    mp = _merged_table_path(world_dir, sid)
    if mp is None:
        return False, "merged_missing", None
    tab = session_pose_table(world_dir, sid)
    if tab is None or tab.get("source") != "merged":
        return False, "merged_invalid", _merged_target(mp, sid)
    target = tab.get("parent_sid") or _merged_target(mp, sid)
    if not (np.all(np.isfinite(tab["T_map"])) and np.all(np.isfinite(tab["dist_m"]))):
        return False, "merged_non_finite", target
    jp = mp.with_name(f"align_{mp.stem[len('merged_'):]}.json")
    if not jp.is_file():
        return False, "align_json_missing", target
    rec = _read_json(jp)
    if rec is None or rec.get("new_sid") not in (None, sid):
        return False, "align_json_corrupt", target
    gate_ok, why = _align_gate(rec, legacy_ok=True)
    if not gate_ok:
        return False, f"align_gate:{why}", target
    return True, "ok", target


def _brief_align(o: dict[str, Any]) -> dict[str, Any]:
    """align_into 结果的精简证据（报告里每条操作留这些）。"""
    refs = o.get("ref_sids")
    return {"ok": bool(o.get("ok")), "reason": o.get("reason"),
            "sol_success": o.get("sol_success"), "finite": o.get("finite"),
            "n_constraints": o.get("n_constraints"), "n_anchors": o.get("n_anchors"),
            "n_refs": len(refs) if isinstance(refs, list) else 1,
            "gauge": o.get("gauge"), "train": o.get("train"),
            "holdout": o.get("holdout"), "moved_m": o.get("moved_m")}


def _directed_reach_count(root: str, members: list[str], dir_edges: dict[str, list[tuple[str, int]]]) -> int:
    """只沿原始有向边 ``new → old`` 反向 BFS 可达节点数（供等规模候选根确定性决胜）。"""
    mem = set(members)
    rev: dict[str, list[str]] = {}
    for u, lst in dir_edges.items():
        if u not in mem:
            continue
        for v, _ in lst:
            if v in mem:
                rev.setdefault(v, []).append(u)
    seen = {root}
    dq = deque([root])
    while dq:
        v = dq.popleft()
        for u in rev.get(v, ()):
            if u not in seen:
                seen.add(u)
                dq.append(u)
    return len(seen)


def align_world_tree(world_dir: Path, cfg: XSessionConfig | None = None, *,
                     bridge_min: int | None = None, root: str | None = None,
                     write: bool = True, force: bool = False,
                     world_scale: float | None = None) -> dict[str, Any]:
    """世界树 pass：双向选根 + 多父联合锚定，把约束图里够格的桥采纳成"一个分量一个坐标系"。

    步骤：1) 双向约束图（``new → old`` 正向 + 刚体求逆后的 ``old → new`` 反向，边权 = 总条数）；
    2) 弱连通分量（只认 ≥ ``bridge_min`` 的边）→ 逐候选根规划，按（覆盖率、既有稳态根、
       特征规模、有向可达数、树瓶颈、树总权，平手取 sid 最早）择优选根（避免被迫用小旧会话当根）；
    3) 按树次序逐个对齐，主父之外自动纳入**所有已落位同根邻会话**做多父联合锚定（压平跨分支漂移），
       单次求解过质量闸后直接原子落盘；多父未过闸时自动退回纯主父复核。

    报告落 ``<world>/xsession/world_tree.json``（分量/缺口/树边/逐操作证据）。不抛异常。
    """
    world_dir = Path(world_dir)
    cfg = cfg or XSessionConfig()
    bmin = int(cfg.align_min_constraints if bridge_min is None else bridge_min)
    if not (world_dir / "xsession" / "constraints.jsonl").is_file():
        return {"ok": False, "reason": "no_constraints"}
    try:
        all_rows = _read_constraints(world_dir) or []
    except OSError:
        all_rows = []
    by_pair_dir = _group_constraints(all_rows)
    by_pair_bi = _group_constraints_bidir(all_rows)
    edges_all = {k: len(v) for k, v in by_pair_dir.items()}
    edges_bi = {k: len(v) for k, v in by_pair_bi.items()}
    feats = {s["sid"]: int(s["features"]) for s in _scan_sessions(world_dir, cfg.min_session_kf, world_scale)}
    if root is not None and root not in feats:
        return {"ok": False, "reason": f"root_not_found:{root}"}
    nodes = sorted(feats)
    excluded = sorted({s for pair in edges_all for s in pair} - set(nodes))
    out_edges_dir: dict[str, list[tuple[str, int]]] = {}
    for (u, v), c in edges_all.items():
        if u in feats and v in feats and c >= bmin:
            out_edges_dir.setdefault(u, []).append((v, c))
    out_edges: dict[str, list[tuple[str, int]]] = {}
    for (u, v), c in edges_bi.items():
        if u in feats and v in feats and c >= bmin:
            out_edges.setdefault(u, []).append((v, c))
    adj: dict[str, set[str]] = {s: set() for s in nodes}
    for u, lst in out_edges.items():
        for v, _c in lst:
            adj[u].add(v)
            adj[v].add(u)
    comps: list[list[str]] = []
    seen: set[str] = set()
    for s in nodes:
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in sorted(adj[u]):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(sorted(comp))
    # 每个会话的"已采纳链"（新鲜性/成环由 _chain_sids 判，且已采纳者须对应 align_*.json 过闸；
    # 缺失/损坏/未过闸一律视为无链，重新参与规划与对齐）。
    chains: dict[str, list[str] | None] = {}
    for s in nodes:
        ch_s = _chain_sids(world_dir, s)
        if ch_s is not None and len(ch_s) >= 2 and not _verify_existing_align(world_dir, s)[0]:
            ch_s = None
        chains[s] = ch_s

    report: dict[str, Any] = {
        "wall": round(time.time(), 1), "world": str(world_dir), "bridge_min": bmin,
        "write": bool(write), "force": bool(force), "dry_run": not write,
        "sessions": {s: feats[s] for s in nodes}, "excluded_sessions": excluded,
        "edges": {f"{u}->{v}": c for (u, v), c in sorted(edges_all.items())},
        "components": []}
    for comp in comps:
        comp_set = set(comp)
        max_f = max((feats.get(s, 0) for s in comp), default=0)
        # 既有稳态根防抖：某节点若已被分量内 ≥1 个会话有效采纳为根，且规模不弱于最大会话的 1/1.5，
        # 保持该根不无谓翻根；若旧根是过小历史会话（如 321 帧 vs 2316 帧），则允许自然升级到大会话根。
        existing_support: dict[str, int] = {}
        for s in comp:
            chs = chains.get(s)
            if chs and len(chs) >= 2 and chs[-1] in comp_set and chs[-1] != s:
                existing_support[chs[-1]] = existing_support.get(chs[-1], 0) + 1
        cands = [root] if (root is not None and root in comp) else comp
        best_sc: tuple | None = None
        best_plan: dict[str, Any] | None = None
        for r in cands:                              # cands 有序 ⇒ 平手时 sid 最早的赢
            r_ch = chains.get(r)
            r_target = r_ch[-1] if (r_ch and r_ch[-1] not in comp_set) else r
            chains_r = {s: (chs if (chs and chs[-1] == r_target) else None)
                        for s, chs in chains.items()}
            plan = _plan_tree(r, comp, out_edges, feats, chains_r)
            stable = 1 if (existing_support.get(r, 0) >= 1 and feats.get(r, 0) * 1.5 >= max_f) else 0
            dir_cov = _directed_reach_count(r, comp, out_edges_dir)
            sc = (len(plan["order"]), stable, feats.get(r, 0), dir_cov,
                  plan["min_edge"] or 0, plan["total"])
            if best_sc is None or sc > best_sc:
                best_sc, best_plan = sc, plan
        assert best_plan is not None
        root_sid = str(best_plan["root"])
        ch = chains.get(root_sid)
        # 若新选的根此前被采纳到同一分量内的旧根下，需解除旧 merged 使其成为干净原表根（避免环依赖）。
        rerooted = bool(ch and len(ch) >= 2 and ch[-1] in comp_set and ch[-1] != root_sid)
        root_gauge = root_sid if rerooted else (ch[-1] if ch else root_sid)
        raw_refs: set[str] = set()
        ops: list[dict[str, Any]] = []
        ok_sids = {root_sid}                       # 执行后（干跑=计划里）应在根系的会话
        previewable = {root_sid}                   # **此刻**真在根系的会话（预演只对它们成立）
        realigned: set[str] = set()                # 本轮刚重算落盘的会话（下游不得直接 already）
        if rerooted:
            realigned.add(root_sid)
            if write:
                xdir_r = world_dir / "xsession"
                for pat in (f"merged_{root_sid}_into_*.npz", f"align_{root_sid}_into_*.json"):
                    try:
                        for old_f in xdir_r.glob(pat):
                            old_f.unlink(missing_ok=True)
                    except OSError:
                        pass
            else:
                raw_refs.add(root_sid)
        for u in best_plan["order"][1:]:
            p, cnt = best_plan["parent"][u]
            op: dict[str, Any] = {"sid": u, "parent": p, "count": cnt}
            chu = _chain_sids(world_dir, u)
            if chu is not None and chu[-1] == root_gauge:
                if len(chu) == 1:
                    op["status"] = "already"              # 链新鲜且已在该系：不重复算
                    ok_sids.add(u)
                    previewable.add(u)
                    ops.append(op)
                    continue
                ex_ok, ex_why, target = _verify_existing_align(world_dir, u)
                if ex_ok:
                    ext_anc = [anc for anc in chu[1:] if anc not in comp_set and anc != root_gauge]
                    target_ok = (target == root_gauge or target in previewable
                                 or (target is not None and target not in comp_set
                                     and all(_verify_existing_align(world_dir, anc)[0] for anc in ext_anc)))
                    if target_ok and not any(anc in realigned for anc in chu[1:]):
                        op["status"] = "already"          # 链新鲜、align 报告过闸且已在该系：不重复算
                        ok_sids.add(u)
                        previewable.add(u)
                        ops.append(op)
                        continue
                    op["prev_invalid"] = "parent_updated"
                else:
                    op["prev_invalid"] = ex_why
            if p not in ok_sids:
                # 计划父未落位（例如短会话留出不足被拒）：若无已锁定旧链，尝试回退到已落位的备选强父。
                ch_u_valid = chains.get(u) or []
                locked_to_p = (len(ch_u_valid) >= 2 and ch_u_valid[1] == p and ch_u_valid[-1] == root_gauge)
                alt_cands = ([] if locked_to_p else sorted(
                    ((v, c) for v, c in out_edges.get(u, [])
                     if v in (previewable if write else ok_sids) and v != p),
                    key=lambda kv: (1 if kv[0] in previewable else 0, kv[1], kv[0]),
                    reverse=True,
                ))
                if not alt_cands:
                    op["status"] = "blocked_parent"       # 父这轮没落位且无备选父，链断在这里
                    ops.append(op)
                    continue
                op["planned_parent"] = p
                cand_list = alt_cands
            else:
                cand_list = [(p, cnt)]

            chosen = False
            first_fail_op: dict[str, Any] | None = None
            for cand_p, cand_cnt in cand_list:
                if cand_p not in previewable:
                    op["parent"] = cand_p
                    op["count"] = cand_cnt
                    op["status"] = "planned"              # 干跑里的链下游：父还没写，预演不成立
                    ok_sids.add(u)
                    chosen = True
                    break
                # 多父联合锚定：除主父 cand_p 外，一并纳入所有已落位同根邻会话的约束，压平跨分支误差。
                extra_refs = sorted(
                    (v for v in previewable if v not in (u, cand_p) and len(by_pair_bi.get((u, v), [])) >= 4),
                    key=lambda v: (-len(by_pair_bi.get((u, v), [])), v),
                )
                prev, payload = _align_into_core(
                    world_dir, u, cand_p, tail_m=cfg.align_tail_m,
                    holdout_frac=cfg.align_holdout_frac, elastic=cfg.align_elastic,
                    min_constraints=bmin, extra_old_sids=extra_refs,
                    _cons_by_pair=by_pair_bi, _raw_refs=raw_refs or None)
                gate_ok, why = (_align_gate(prev) if (prev.get("ok") and payload is not None) else (False, "align_failed"))
                if extra_refs and not gate_ok and len(prev.get("ref_sids") or ()) > 1:
                    # 多父联合未过闸时退回纯主父复核一次，保证绝不劣于单父基线。
                    prev_sp, payload_sp = _align_into_core(
                        world_dir, u, cand_p, tail_m=cfg.align_tail_m,
                        holdout_frac=cfg.align_holdout_frac, elastic=cfg.align_elastic,
                        min_constraints=bmin, _cons_by_pair=by_pair_bi, _raw_refs=raw_refs or None)
                    if prev_sp.get("ok") and payload_sp is not None:
                        ok_sp, why_sp = _align_gate(prev_sp)
                        if ok_sp:
                            prev, payload, gate_ok, why = prev_sp, payload_sp, ok_sp, why_sp
                cand_op: dict[str, Any] = {**op, "parent": cand_p, "count": cand_cnt,
                                           "preview": _brief_align(prev)}
                if not prev.get("ok") or payload is None:
                    cand_op["status"] = "align_failed"
                    if first_fail_op is None:
                        first_fail_op = cand_op
                    continue
                if not write:
                    cand_op["gate"] = why
                    if gate_ok or force:
                        cand_op["status"] = "would_align"
                        op = cand_op
                        ok_sids.add(u)
                        chosen = True
                        break
                    cand_op["status"] = "would_refuse"
                    if first_fail_op is None:
                        first_fail_op = cand_op
                    continue
                if gate_ok or force:
                    try:
                        real = _commit_align_payload(world_dir, dict(prev), payload)
                    except OSError:
                        real = {"ok": False, "written": False}
                    cand_op["status"] = "aligned" if (real.get("ok") and real.get("written")) else "align_failed"
                    cand_op["merged"] = real.get("merged")
                    if cand_op["status"] == "aligned":
                        op = cand_op
                        ok_sids.add(u)
                        previewable.add(u)
                        realigned.add(u)
                        chosen = True
                        break
                    if first_fail_op is None:
                        first_fail_op = cand_op
                    continue
                cand_op["status"] = "refused_gate"
                cand_op["gate"] = why
                if first_fail_op is None:
                    first_fail_op = cand_op
            if not chosen and first_fail_op is not None:
                op = first_fail_op
            ops.append(op)
        report["components"].append({
            "root": root_sid, "nodes": comp,
            "coverage": f"{len(best_plan['order'])}/{len(comp)}",
            "tree": [{"sid": u, "parent": best_plan["parent"][u][0],
                      "count": best_plan["parent"][u][1]} for u in best_plan["order"][1:]],
            "bridge": _component_bridge(comp, edges_all, bmin),
            "unreachable": [{"sid": u, "best_edge": _best_edge_of(u, edges_all, bmin)}
                            for u in best_plan["unreachable"]],
            "ops": ops})
    report["aligned"] = sum(1 for c in report["components"] for o in c["ops"]
                            if o["status"] == "aligned")
    report["skipped"] = sum(1 for c in report["components"] for o in c["ops"]
                            if o["status"] == "already")
    report["refused"] = sum(1 for c in report["components"] for o in c["ops"]
                            if o["status"] in ("refused_gate", "would_refuse"))
    xdir = world_dir / "xsession"
    xdir.mkdir(parents=True, exist_ok=True)
    jp = xdir / "world_tree.json"
    try:
        _write_json(jp, report)                       # 原子写（唯一 tmp + fsync + 重试）
        report["report"] = str(jp)
    except OSError:                                   # pragma: no cover - 报告写不出去不影响结论
        report["report"] = None
    return {"ok": True, **report}


class XSessionTracker:
    """会话侧：装载世界索引（后台线程）→ 每关键帧查询+验证（建图线程）→ 会话末写回。

    * 任何失败都不抛：错误进 status，跨会话检索只是候选/约束来源，坏了导航照常。
    * v1 隔离：确认对只写约束 jsonl，**不碰位姿图**（世界系采纳是 P0.1）。
    """

    def __init__(self, cfg: XSessionConfig, world_dir: Path, sid: str,
                 session_dir: Path | None = None, world_scale: float | None = None) -> None:
        self.cfg = cfg
        self.world_scale = world_scale                # 只索引同 world_scale 的历史会话（None = 不筛）
        self.world_dir = Path(world_dir)
        self.sid = str(sid)
        self.session_dir = Path(session_dir) if session_dir is not None else None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._index: XSessionIndex | None = None
        self._info: dict[str, Any] = {}
        self._reason = "disabled" if not cfg.enabled else "loading"
        self._n_queries = self._n_verified = self._n_confirmed = self._n_errors = 0
        self._rejects: dict[str, int] = {}
        self._recent: deque = deque(maxlen=8)
        self._last_confirm_dist: dict[int, float] = {}
        self._yaw_pool: dict[tuple[str, str], deque] = {}   # (new, old) → 带符号 yaw 残差样本
        self._base_cache: dict[str, str | None] = {}        # old_sid → 其位姿表坐标系根（table_base）
        self._query_ms: float | None = None
        self._written: dict[str, Any] = {"written": False}
        self._words: dict[int, np.ndarray] = {}       # k → des3d 的 word id（写回收集，建图线程写）
        self._vocab: BowVocabulary | None = None
        self._vocab_sha: str | None = None
        self._xdir_ready = False
        self._thread: threading.Thread | None = None
        if not cfg.enabled:
            return
        vpath = _vocab_path(cfg.vocab)
        if vpath is None:
            self._reason = "vocab_missing"
            return
        try:
            self._vocab = BowVocabulary.load(str(vpath))
            self._vocab_sha = _sha1(vpath)
        except Exception:                             # pragma: no cover
            self._vocab, self._reason = None, "vocab_load_error"
            return
        self._thread = threading.Thread(target=self._load_bg, name="navmesh-xsession", daemon=True)
        self._thread.start()

    # ---- 装载（后台线程）----
    def _load_bg(self) -> None:
        try:
            idx, info = load_index(self.cfg, self.world_dir, exclude_sid=self.sid, world_scale=self.world_scale)
            with self._lock:
                self._index, self._info = idx, info
                self._reason = "ok" if idx is not None else str(info.get("reason", "no_sessions"))
        except Exception as exc:                      # pragma: no cover
            with self._lock:
                self._index, self._reason = None, f"load_error:{type(exc).__name__}"
        finally:
            self._ready.set()

    @property
    def ready(self) -> bool:
        return self._ready.is_set() and self._index is not None

    def wait_ready(self, timeout: float = 30.0) -> bool:
        """等后台装载结束（不保证成功，用 ready/status 判断结果）。"""
        return self._ready.wait(timeout=timeout)

    def join(self, timeout: float = 30.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    # ---- 只读查询（在线 gauge 估计 / 先验消费用；建图线程调）----
    def old_pose(self, sid: str, kf: int) -> tuple[np.ndarray, np.ndarray] | None:
        """旧关键帧在**本索引快照**系里的 ``(R(3,3), xy(2,))``；查不到返回 None。

        取向与会话末采纳一致：索引的 xy/R 来自 ``session_pose_table``（merged 优先），
        即"该会话位姿表所在的坐标系"——约束验证用的正是这份坐标。在线估 gauge 必须拿
        同一份，而不是重新读盘（盘上可能已是另一张表 ⇒ 混 gauge）。
        """
        with self._lock:
            idx = self._index
        if idx is None:
            return None
        i = idx.index_of(sid, kf)
        if i is None:
            return None
        _sid, _k, xy, R = idx.doc(i)
        return np.asarray(R, np.float64), np.asarray(xy, np.float64)

    def table_base(self, sid: str) -> str | None:
        """``sid`` 的位姿表在**当前索引快照**里所处坐标系的根：merged → 其 base_sid；raw → 自己。

        给"绝不混 gauge"的闸用（``nav_prior.PriorConsumer`` 要求先验坐标系根与约束引用
        的旧会话同根）。会话不在快照里 / merged 文件读不到 ⇒ None（无据可依，不猜）。
        """
        with self._lock:
            idx = self._index
        if idx is None:
            return None
        if sid in self._base_cache:
            return self._base_cache[sid]
        marker: str | None = None
        sessions = idx.manifest.get("sessions", []) if isinstance(idx.manifest, dict) else []
        for s in sessions if isinstance(sessions, list) else []:
            if isinstance(s, dict) and s.get("sid") == sid:
                marker = str(s.get("table") or "raw")
                break
        if marker is None or marker == "merged":
            base: str | None = None
        elif marker.startswith("merged:"):
            name = marker.split(":", 2)[1]
            try:
                with np.load(self.world_dir / "xsession" / name) as z:
                    base = (str(z["base_sid"]).strip() or sid) if "base_sid" in z.files else sid
            except _NPZ_LOAD_ERRORS:
                base = None
        else:
            base = sid
        self._base_cache[sid] = base
        return base

    # ---- 每关键帧（建图线程）----
    def on_keyframe(self, k: int, feat: Any, dist_m: float, R_map: np.ndarray, refresh: bool) -> list[dict[str, Any]]:
        """收集本会话写回数据 + 跨会话查询验证。返回本帧确认的约束（通常 0 或 1 条）。"""
        has_new = self._vocab is not None and feat is not None and len(feat.des3d) > 0
        if not has_new:
            return []
        try:
            words = self._vocab.transform(feat.des3d).astype(np.int16)
        except Exception:                             # pragma: no cover
            return []
        if refresh and (k - 1) in self._words:        # 原地补帧：有新有效特征且量化成功后才替换（与 SessionWriter 同口径）
            del self._words[k - 1]
        self._words[int(k)] = words
        if not self.ready:
            return []
        t0 = time.perf_counter()
        confirmed: list[dict[str, Any]] = []
        try:
            verify_max = max(0, int(self.cfg.verify_max))
            ranked = self._index.query(self._words[int(k)], top_n=int(self.cfg.query_top))
            min_inliers = int(self.cfg.loop.min_inliers)
            raw_indptr = getattr(self._index, "indptr", None)
            indptr = raw_indptr if isinstance(raw_indptr, (np.ndarray, list, tuple)) else None
            tries = 0
            for doc_i, score in ranked:
                if tries >= verify_max:
                    break
                doc_idx = int(doc_i)
                last = self._last_confirm_dist.get(doc_idx)
                if last is not None and dist_m - last < self.cfg.reconfirm_path_m:
                    continue                            # 原地重复确认不花验证预算
                if indptr is not None and 0 <= doc_idx and doc_idx + 1 < len(indptr):
                    if int(indptr[doc_idx + 1] - indptr[doc_idx]) < min_inliers:
                        self._reject("short_map_kf")
                        continue                        # 不可验证短帧先跳过，不消耗 verify_max 预算（免读盘）
                try:
                    xyz, des3d = self._index.load_kf(doc_idx)
                except _NPZ_LOAD_ERRORS:
                    tries += 1
                    with self._lock:
                        self._n_verified += 1
                    self._reject("kf_unreadable")
                    continue
                if len(des3d) < min_inliers:
                    self._reject("short_map_kf")
                    continue                            # 不可验证短帧先跳过，不消耗 verify_max 预算
                tries += 1
                with self._lock:
                    self._n_verified += 1
                rec = self._verify_one(doc_idx, float(score), feat, R_map, float(dist_m), int(k),
                                       _kf=(xyz, des3d))
                if rec is not None:
                    confirmed.append(rec)
                    self._last_confirm_dist[doc_idx] = dist_m
        except Exception as exc:                      # 瞬时 IO/检索错不禁用，计数留痕
            with self._lock:
                self._n_errors += 1
                self._reason = f"query_error:{type(exc).__name__}"
        with self._lock:
            self._n_queries += 1
            self._query_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return confirmed

    def _reject(self, why: str) -> None:
        with self._lock:
            self._rejects[why] = self._rejects.get(why, 0) + 1

    def _verify_one(self, doc_i: int, score: float, feat: Any, R_map: np.ndarray,
                    dist_m: float, k: int, *,
                    _kf: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any] | None:
        cfg = self.cfg.loop
        sid, old_k, _xy_old, R_old = self._index.doc(doc_i)
        if _kf is None:
            try:
                xyz, des3d = self._index.load_kf(doc_i)
            except _NPZ_LOAD_ERRORS:
                self._reject("kf_unreadable")
                return None
        else:
            xyz, des3d = _kf
        if len(des3d) < cfg.min_inliers:
            self._reject("short_map_kf")
            return None
        # relative_pose 对 map 侧只用 des3d + xyz；uv/des/K/size/eye_y 都是 query 侧的。
        # 传入双方 HMD 朝向以启用 Rust 重力约束 2 点 4-DoF PnP（自由求解 yaw，兼容跨会话 yaw_consensus）；
        # 保留 TypeError 回退以兼容仅收 3 位置参数的测试桩。
        map_kf = KeyframeFeatures(np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8),
                                  xyz, des3d, feat.K, feat.size, feat.eye_y)
        try:
            rel, why = relative_pose(map_kf, feat, cfg, R_map=R_old, R_query=R_map)
        except TypeError:
            rel, why = relative_pose(map_kf, feat, cfg)
        if rel is None:
            self._reject(why)
            return None
        # HMD 朝向不漂（跨会话也成立：旋转与平移 gauge 无关；play space 被重置会先被 yaw_jump 留痕）。
        # 在世界系比较 R_err = R_map @ (R_old @ R_ab)^T：纯世界 z 轴 gauge 偏置不随 HMD 俯仰/滚转泄入倾角。
        with np.errstate(over="ignore", invalid="ignore"):
            R_pred = np.asarray(R_old, np.float64) @ np.asarray(rel["R_ab"], np.float64)
            R_err = np.asarray(R_map, np.float64) @ R_pred.T
            yaw_err = rotation_angle_deg(R_err)
            signed = math.degrees(math.atan2(float(R_err[1, 0]), float(R_err[0, 0])))
            tilt_err = math.degrees(math.atan2(
                math.hypot(float(R_err[0, 2]), float(R_err[1, 2])), float(R_err[2, 2])))
        if not (np.isfinite(R_err).all() and math.isfinite(yaw_err) and math.isfinite(signed)
                and yaw_err <= float(self.cfg.yaw_cap_deg)):
            self._reject("rotation_mismatch")         # 硬顶：重置/坏会话（如 025013）照拦
            return None
        # 俯仰/滚转残差门：即使 yaw 共识 θ 已建立，也始终约束重力轴倾角 ≤ yaw_tol_deg。
        if not (math.isfinite(tilt_err) and tilt_err <= float(cfg.yaw_tol_deg)):
            self._reject("rotation_mismatch")
            return None
        t_ab = np.asarray(rel["t_ab"], np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            off = float(np.hypot(t_ab[0], t_ab[1])) if t_ab.size >= 2 else float("nan")
        if not (np.isfinite(t_ab).all() and math.isfinite(off) and off <= float(cfg.max_offset_m)):
            self._reject("too_far")
            return None
        # 2026-10-06：绝对 6° 门实测吞真重合 ⇒ yaw_consensus 用"相对该会话对循环中位数"的窗。
        # 入池在有限性 / yaw_cap_deg / 俯仰滚转 / too_far 之后、yaw_tol_deg 之前（C18 §洞 4），
        # 既防坏样本与 NaN 污染 256 池，又保留冷启动阶段中位数收敛能力。
        theta: float | None = None
        if self.cfg.yaw_consensus:
            pool = self._yaw_pool.setdefault((self.sid, sid), deque(maxlen=256))
            theta = _circular_median_deg(pool, int(self.cfg.yaw_consensus_min))
            pool.append(_wrap_deg(signed))
        yaw_diff = yaw_err if theta is None else abs(_wrap_deg(signed - theta))
        if not (math.isfinite(yaw_diff) and yaw_diff <= float(cfg.yaw_tol_deg)):
            self._reject("rotation_mismatch")
            return None
        rec = {"wall": round(time.time(), 3), "new_sid": self.sid, "new_kf": k,
               "old_sid": sid, "old_kf": old_k, "score": round(score, 3),
               "inliers": rel["inliers"], "coverage": rel["coverage"], "reproj_px": rel["reproj_px"],
               "rot_err_deg": round(yaw_err, 2), "offset_m": round(off, 3),
               "new_dist_m": round(dist_m, 2),
               "t_ab": [round(float(v), 4) for v in t_ab],
               "R_ab": [[round(float(v), 5) for v in row] for row in rel["R_ab"]]}
        try:                                          # 约束落盘：append-only，坏不了先验（读侧 _read_constraints 会跳过截断尾行；
                                                      # 不调 os.fsync，避免在机械硬盘上每帧触发全盘写屏障拖慢建图与录制线程）
            xdir = self.world_dir / "xsession"
            if not getattr(self, "_xdir_ready", False):
                xdir.mkdir(parents=True, exist_ok=True)
                self._xdir_ready = True
            with open(xdir / "constraints.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
        except OSError:
            self._xdir_ready = False                  # 目录可能被外部删掉，下次重试 mkdir；写盘失败只丢留痕，不影响内存态
        with self._lock:
            self._n_confirmed += 1
            self._recent.append({k2: rec[k2] for k2 in ("new_kf", "old_sid", "old_kf", "inliers",
                                                        "rot_err_deg", "offset_m")})
        return rec

    # ---- 会话末写回（stop() 里调用，装载线程已可 join）----
    def write_back(self, table: dict[str, np.ndarray] | None) -> dict[str, Any]:
        """把本会话关键帧的直方图 + 终态位姿并入世界索引（原子重写缓存）。"""
        out: dict[str, Any] = {"written": False, "n_words": len(self._words)}
        if self._vocab is None:
            out["reason"] = self._reason
            self._written = out
            return out
        if len(self._words) < int(self.cfg.min_session_kf):
            out["reason"] = "too_few_keyframes"
            self._written = out
            return out
        try:
            if self._thread is not None:
                self._thread.join(timeout=60.0)       # 装载完成再写，避免与后台重建竞争
            if self._index is None:                   # 首个会话 / 装载失败：重建一次（含本会话）
                idx, binfo = build_index(self.cfg, self.world_dir, exclude_sid=None, world_scale=self.world_scale)
                if idx is None:
                    with self._lock:
                        self._index, self._info = None, binfo
                    out["reason"] = str(binfo.get("reason", "no_sessions"))
                    self._written = out
                    return out
                has_self_rebuilt = any(isinstance(s, dict) and s.get("sid") == self.sid
                                       for s in idx.manifest.get("sessions", []))
                if has_self_rebuilt and binfo.get("cache_write") == "failed":
                    # 缓存写盘失败时不占位 self._index，允许后续重试写回而非误报 already_written。
                    out["rebuilt"] = True
                    out["reason"] = "cache_write_failed"
                    self._written = out
                    return out
                with self._lock:
                    self._index, self._info = idx, binfo
                    self._reason = "ok"
                out["rebuilt"] = True
            idx = self._index
            has_self = any(isinstance(s, dict) and s.get("sid") == self.sid
                           for s in idx.manifest.get("sessions", []))
            if out.get("rebuilt") and has_self:
                self_docs = sum(1 for s in idx.sids if s == self.sid)
                out.update(written=True, docs=self_docs, sessions=idx.manifest["sessions"])
                self._written = out
                return out
            if idx.manifest.get("vocab_sha1") != self._vocab_sha:
                out["reason"] = "vocab_changed"
                self._written = out
                return out
            if has_self:
                out["reason"] = "already_written"     # 双重 stop 防护
                self._written = out
                return out
            ids = np.asarray(table["ids"], np.int64) if table else np.zeros(0, np.int64)
            T_map = np.asarray(table["T_map"], np.float64) if table else np.zeros((0, 4, 4))
            dist = np.asarray(table["dist_m"], np.float64) if table else np.zeros(0)
            row_of = {int(k): r for r, k in enumerate(ids)}
            ks = sorted(k for k in self._words if k in row_of)
            if len(ks) < int(self.cfg.min_session_kf):
                out["reason"] = "poses_missing"
                self._written = out
                return out
            max_docs = int(self.cfg.max_docs)
            existing_meta = [dict(s) for s in idx.manifest.get("sessions", []) if isinstance(s, dict)]
            new_entry = {"sid": self.sid, "features": len(ks), "table": "raw"}
            combined_meta = sorted(existing_meta + [new_entry], key=lambda s: str(s.get("sid") or ""))
            kept_meta = _cap_sessions(combined_meta, max_docs)
            keep_set = {str(s["sid"]) for s in kept_meta}
            if self.sid not in keep_set:
                out["reason"] = "evicted_by_max_docs"
                self._written = out
                return out
            evicted_sids = [str(s["sid"]) for s in existing_meta if str(s.get("sid") or "") not in keep_set]
            wparts = [self._words[k] for k in ks]
            new_xy_add = np.asarray([T_map[row_of[k]][:2, 3] for k in ks], np.float32).reshape(len(ks), 2)
            new_R_add = np.asarray([T_map[row_of[k]][:3, :3] for k in ks], np.float32).reshape(len(ks), 3, 3)
            new_dist_add = np.asarray([dist[row_of[k]] for k in ks], np.float32).reshape(len(ks),)
            n0 = idx.n_docs
            keep_idx = [i for i, s in enumerate(idx.sids) if s in keep_set]
            evicted = len(keep_idx) < n0
            if evicted:
                keep_arr = np.asarray(keep_idx, dtype=np.intp)
                sids_next = [idx.sids[i] for i in keep_idx] + [self.sid] * len(ks)
                kfs_next = [idx.kfs[i] for i in keep_idx] + ks
                xy_next = np.concatenate([idx.xy[keep_arr], new_xy_add])
                R_next = np.concatenate([idx.R[keep_arr], new_R_add])
                dist_next = np.concatenate([idx.dist_m[keep_arr], new_dist_add])
                all_wparts = ([idx.words[idx.indptr[i]:idx.indptr[i + 1]] for i in keep_idx]
                              + [np.asarray(w, np.int16) for w in wparts])
                words_next = (np.concatenate(all_wparts).astype(np.int16, copy=False)
                              if all_wparts else np.zeros(0, np.int16))
                counts = np.asarray([len(w) for w in all_wparts], np.int64)
                indptr_next = np.concatenate([[0], np.cumsum(counts)]) if len(counts) else np.zeros(1, np.int64)
            else:
                base = int(idx.indptr[-1]) if len(idx.indptr) else 0
                sids_next = idx.sids + [self.sid] * len(ks)
                kfs_next = idx.kfs + ks
                xy_next = np.concatenate([idx.xy, new_xy_add])
                R_next = np.concatenate([idx.R, new_R_add])
                dist_next = np.concatenate([idx.dist_m, new_dist_add])
                w_add = np.concatenate(wparts).astype(np.int16) if wparts else np.zeros(0, np.int16)
                words_next = np.concatenate([idx.words, w_add])
                counts = np.asarray([len(w) for w in wparts], np.int64)
                indptr_next = np.concatenate([idx.indptr, base + np.cumsum(counts)])
            dirs_next = {s: p for s, p in idx.dirs.items() if s in keep_set}
            if self.session_dir is not None:
                dirs_next[self.sid] = self.session_dir
            manifest_next = {**idx.manifest, "built_wall": time.time(),
                             "min_session_kf": int(self.cfg.min_session_kf),
                             "max_docs": max_docs,
                             "sessions": kept_meta}
            # 先落盘再提交内存快照，避免 _save_index 失败留下半更新的 idx。
            snap = SimpleNamespace(kfs=kfs_next, sids=sids_next, xy=xy_next, R=R_next,
                                   dist_m=dist_next, words=words_next, indptr=indptr_next)
            _save_index(self.world_dir, snap, manifest_next)  # type: ignore[arg-type]
            idx.sids = sids_next
            idx.kfs = kfs_next
            idx.xy = xy_next
            idx.R = R_next
            idx.dist_m = dist_next
            idx.words = words_next
            idx.indptr = indptr_next
            idx.dirs = dirs_next
            idx.manifest = manifest_next
            idx._kf_index = None
            if evicted or len(kfs_next) > int(idx._bow._cap):
                idx._bow = BowIndex.from_word_rows(idx.vocab, words_next, indptr_next)
                idx._kf_cache.clear()
            else:
                idx._bow.reserve(len(kfs_next))
                for j, w in enumerate(wparts):
                    idx._bow.add_words(n0 + j, w)
            for esid in evicted_sids:
                self._base_cache.pop(esid, None)
            with self._lock:
                self._info = {**self._info, "sessions": len(kept_meta), "docs": len(kfs_next)}
            out.update(written=True, docs=len(ks), sessions=idx.manifest["sessions"])
            if evicted_sids:
                out["evicted"] = evicted_sids
        except Exception as exc:                      # noqa: BLE001 - 写回失败不能拖垮 stop
            out["reason"] = f"{type(exc).__name__}: {exc}"[:200]
        self._written = out
        return out

    # ---- 遥测 ----
    def status(self) -> dict[str, Any]:
        with self._lock:
            return {"active": self._vocab is not None,
                    "reason": self._reason,
                    "vocab_sha1": (self._vocab_sha or "")[:12],
                    "sessions": int(self._info.get("sessions") or 0),
                    "docs": int(self._info.get("docs") or 0),
                    "collected": len(self._words),
                    "queries": self._n_queries, "verified": self._n_verified,
                    "confirmed": self._n_confirmed, "errors": self._n_errors,
                    "rejects": dict(self._rejects), "query_ms": self._query_ms,
                    "recent": list(self._recent), "write_back": dict(self._written)}
