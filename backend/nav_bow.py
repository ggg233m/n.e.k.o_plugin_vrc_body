# -*- coding: utf-8 -*-
"""ORB 词袋（BoW）索引 —— 让回环**候选发现不再依赖当前位置**。

背景（`Docs/archive/停顿后地图错位-根因诊断（2026-10-01）.md` §9.9）：
`LoopCloser._candidates` 按 **当前估计位置的欧氏距离** 取最近 N 个当候选。
而位置本身就是漂移量 ⇒ 漂移一大，轨迹自我折叠，59 个不相干的帧比真匹配"几何上更近"，
真配对排到第 60 名，永远进不了前 N —— 这是"用错误量去找错误量的修正"。
修复：再加一路 **外观** 候选（本模块），与位置候选取并集。

为什么不用现成 DBoW2 —— ⚠️ **两个"现成跑不通"的事实（已实测，2026-10-02）**：

1. **cv2 的 Python 绑定里根本没有 DBoW2 的检索部分。**
   `cv2` 4.14.0 只有 3 个 BOW 符号：`BOWTrainer` / `BOWKMeansTrainer` / `BOWImgDescriptorExtractor`。
   `cv2.ORBVocabulary` / `cv2.DBoW2` / `cv2.Database` / `cv2.InvertedFile` **一律不存在**
   ——`ORBVocabulary`（带倒排索引 + 打分）是 ORB-SLAM 自己写在 C++ 里的，OpenCV 从未发布它。
   ⇒ cv2.BOW 只能**训词表**和**算每帧的 BoW 直方图**，**没有"检索最像的历史帧"这一步**，
   而我们要的恰恰就是那一步。
2. **cv2 的 k-means 只吃 float32，喂不了 ORB 的 uint8 二进制描述子。**
   `BOWKMeansTrainer(16,(3,10,0.001),1,KMEANS_PP_CENTERS).cluster(D_uint8)`
   → `error: (-215:Assertion failed) data0.dims <= 2 && type == CV_32F`；
   `cluster(D.astype(np.float32))` 能跑，但那是**欧氏 k-means**——对汉明空间是错的度量。
   ⇒ 想用它就得先把汉明距离硬塞进欧氏 k-means，**先引入一个错误的度量，再谈可审计**。

至于仓库里那份 `.slam_probe/ORB_SLAM3/Thirdparty/DBoW2`：**许可没问题**（BSD，见 `README.txt`），
但它是 **C++ / 要链接**；ORB-SLAM3 已因 GPLv3 出局，把它拖进在线主链路不合算。
**再强调一次：真正的障碍是"cv2 没有检索 API"，不是"许可"**（我原先写的"依赖扩展/要管内存"
是错的说法，已删）。

本模块只用 numpy，**汉明 k-means（质心按位取多数值）+ 稠密直方图 + idf 打分**，自写、可审计。
词汇树需**离线训练**后随包发布（见 `train()` / `save()` / `load()`），在线只做检索。

实测口径（录制 `20261001_044153`，见 `.tmp/_bow_check.py`）：
* 朴素"对全部历史帧做描述子互匹配"要 ~5 ms/历史帧 ⇒ 第 385 帧要 **1835 ms**，在线不可用。
  本模块把单帧查询压到毫秒级。
* ⚠️ 本模块只解决"找到候选"，**不解决**验证门。配合 `search_max_m` 抬到 10.0 才完整
  （外观候选到位后，漂移半径封顶才成为可见约束）。
"""
from __future__ import annotations

import math
import threading

import numpy as np

from . import nav_native

__all__ = ["BowVocabulary", "BowIndex", "bits"]

# query_words 分块打分的单块元素上限（512 KB float32），避免物化完整 (n, V) 临时矩阵。
_QUERY_CHUNK_ELEMS = 131_072


def bits(des: np.ndarray) -> np.ndarray:
    """(N,32) uint8 ORB 描述子 → (N,256) uint8 位平面。"""
    return np.unpackbits(np.ascontiguousarray(des, dtype=np.uint8), axis=1)


class BowVocabulary:
    """汉明词汇树。质心 = 按位多数投票（不是均值），分裂用汉明 k-means。

    结构：`levels[l]` 形状 (n_nodes_l, branching, 256) uint8，n_nodes_l = branching ** l。
    叶子数 = branching ** depth。`transform()` 返回的 word id 就是叶子在树里的序号。
    """

    def __init__(self, branching: int = 16, depth: int = 3, seed: int = 0):
        self.branching = int(branching)
        self.depth = int(depth)
        self.seed = int(seed)
        self.levels: list[np.ndarray] = []
        self.n_words = self.branching ** self.depth

    # ---------- 训练 ----------
    def train(self, des: np.ndarray, iters: int = 10, max_rows: int = 120_000) -> "BowVocabulary":
        """在给定描述子上训练词汇树。描述子应来自**与在线场景同类**的世界。"""
        des = np.asarray(des, dtype=np.uint8)
        if len(des) > max_rows:
            rng = np.random.default_rng(self.seed)
            des = des[rng.choice(len(des), max_rows, replace=False)]
        A = bits(des).astype(np.float32)
        rng = np.random.default_rng(self.seed)
        cur = A
        groups = np.zeros(len(A), np.int64)     # 当前每个描述子所属节点
        for _ in range(self.depth):
            cents = np.empty((len(cur) and (groups.max() + 1) or 1, self.branching, 256), np.uint8)
            n_nodes = int(groups.max()) + 1
            cents = np.empty((n_nodes, self.branching, 256), np.uint8)
            new_groups = np.empty(len(A), np.int64)
            for node in range(n_nodes):
                m = groups == node
                B = cur[m]
                if len(B) < self.branching:
                    cents[node] = 0
                    new_groups[m] = 0
                    continue
                c = self._kmeans(B, self.branching, iters, rng)
                cents[node] = (c > 0.5).astype(np.uint8) * 255
                d = self._dist(B, c)
                new_groups[m] = d.argmin(1)
            self.levels.append(cents)
            groups = groups * self.branching + new_groups
        self._lv64 = None
        self._lv64_flat = None
        return self

    @staticmethod
    def _dist(A: np.ndarray, C: np.ndarray) -> np.ndarray:
        """汉明距离 (N,K)：‖a−b‖² = |a| + |b| − 2a·b，位平面上等价于汉明距离。"""
        return A.sum(1)[:, None] + C.sum(1)[None, :] - 2.0 * (A @ C.T)

    def _kmeans(self, A: np.ndarray, k: int, iters: int, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(len(A), k, replace=False)
        c = A[idx].copy()
        for _ in range(iters):
            lab = self._dist(A, c).argmin(1)
            for j in range(k):
                m = lab == j
                if m.any():
                    c[j] = A[m].mean(0)
        return (c > 0.5).astype(np.float32)

    # ---------- 变换 ----------
    def _packed(self) -> list[np.ndarray]:
        """质心打包成 uint64（每层 (nodes, branching, 4)），供快速汉明距离用。只算一次。"""
        if getattr(self, "_lv64", None) is None:
            out = []
            for cents in self.levels:
                p = np.ascontiguousarray(np.packbits(cents.reshape(-1, 256), axis=1))
                out.append(p.view(np.uint64).reshape(cents.shape[0], cents.shape[1], 4))
            self._lv64 = out
        return self._lv64

    def _packed_flat(self) -> tuple[np.ndarray, np.ndarray]:
        """将各层 uint64 质心拼成连续一维数组与层偏移，供 Rust popcount 内核零拷贝调用。"""
        cached = getattr(self, "_lv64_flat", None)
        if cached is None:
            packed = self._packed()
            parts = [np.ascontiguousarray(c, dtype=np.uint64).ravel() for c in packed]
            offsets = np.empty(len(parts), dtype=np.uintp)
            pos = 0
            for i, p in enumerate(parts):
                offsets[i] = pos
                pos += p.size
            flat = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)
            cached = (flat, offsets)
            self._lv64_flat = cached
        return cached

    def transform(self, des: np.ndarray) -> np.ndarray:
        """(N,32) 描述子 → (N,) 叶子 word id（由必选 Rust 硬件 popcount 内核释放 GIL 执行）。"""
        if not self.levels:
            raise RuntimeError("词汇树未训练：先 train() 或 load()")
        des_u8 = np.ascontiguousarray(des, dtype=np.uint8)
        if len(des_u8) == 0:
            return np.zeros(0, np.int64)
        flat, offsets = self._packed_flat()
        return nav_native.bow_transform(des_u8, flat, offsets, self.branching)

    # ---------- 存取 ----------
    def save(self, path: str) -> None:
        np.savez_compressed(path,
                            levels=np.array(self.levels, dtype=object),
                            branching=np.array(self.branching),
                            depth=np.array(self.depth),
                            seed=np.array(self.seed))

    @classmethod
    def load(cls, path: str) -> "BowVocabulary":
        z = np.load(path, allow_pickle=True)
        v = cls(int(z["branching"]), int(z["depth"]), int(z["seed"]))
        v.levels = [np.asarray(x, np.uint8) for x in z["levels"]]
        return v


class BowIndex:
    """按关键帧累积的词袋直方图 + idf 加权检索。在线只做 add / query。

    打分 = **直方图交集 / min(双方 L1 范数)**，对"两帧描述子总数不同"鲁棒。
    ⚠️ 两侧的范数都必须按**各自全部词**算，不能只算查询词那一撮 —— 早期版本只在查询词
    支撑集上算文档范数，把分数虚抬到 0.86（真值 0.47）且排名完全失真（`.tmp/_bow_dbg.py`）。
    """

    def __init__(self, vocab: BowVocabulary, cap_docs: int = 8192, *, compact_docs: int | None = None):
        self.v = vocab
        self.V = vocab.n_words
        self._ids: list[int] = []
        self._df = np.zeros(self.V, np.int32)
        # 会话内原来先分配 256 行，扩容时才检查上限，保留小容量调用的收帧行为。
        self._cap = max(256 if compact_docs is None else 0, int(cap_docs))
        # 会话内保持 float32 行存储。跨会话批量装入时先用窄整数，按实际最高词频升位。
        rows = 256 if compact_docs is None else min(compact_docs, self._cap)
        self._C = np.zeros((rows, self.V), np.float32 if compact_docs is None else np.uint8)
        self._n = 0
        self._weights: tuple[np.ndarray, np.ndarray] | None = None
        self._lock = threading.RLock()

    @classmethod
    def from_word_rows(cls, vocab: BowVocabulary, words: np.ndarray, indptr: np.ndarray) -> "BowIndex":
        """从跨会话缓存按实际文档数建表。先按原行序求范数，再按列压紧词频供反复检索。"""
        n = len(indptr) - 1
        idx = cls(vocab, cap_docs=max(1024, n * 4), compact_docs=n)
        for i in range(n):
            idx.add_words(i, words[indptr[i]:indptr[i + 1]])
        idx._weights = idx._idf_norms()
        packed = np.empty_like(idx._C, order="F")
        # 按块转置布局，让源行留在缓存内，避免逐列跨整张表读取。
        step = max(1, _QUERY_CHUNK_ELEMS // idx.V)
        for i in range(0, n, step):
            packed[i:i + step] = idx._C[i:i + step]
        idx._C = packed
        return idx

    def reserve(self, docs: int) -> None:
        """已知追加批量时一次扩到目标行数，只拷贝有效前缀，避免 np.resize 周期性复制。"""
        with self._lock:
            rows = min(docs, self._cap)
            if rows > self._C.shape[0]:
                order = "F" if self._C.flags.f_contiguous else "C"
                grown = np.empty((rows, self.V), dtype=self._C.dtype, order=order)
                grown[:self._n] = self._C[:self._n]
                self._C = grown

    def __len__(self) -> int:
        return self._n

    def add(self, kf_id: int, des: np.ndarray) -> None:
        self.add_words(kf_id, self.v.transform(des))

    def add_words(self, kf_id: int, words: np.ndarray) -> None:
        """直接收一帧的 word id 序列（跨会话索引从持久化直方图重建时用，免去重算 transform）。"""
        with self._lock:
            if self._n >= self._cap:
                return
            w = np.asarray(words, np.int64)
            cnt = np.bincount(w, minlength=self.V)
            if self._n == self._C.shape[0]:
                self.reserve(max(1, 2 * self._n))
            if self._C.dtype.kind == "u" and len(w) > 255:
                # 新帧可能比历史文档出现更多同词，不能让窄整数静默回绕。
                peak = cnt.max()
                if peak > np.iinfo(self._C.dtype).max:
                    self._C = self._C.astype(np.uint16 if peak <= 65535 else np.float32)
            self._C[self._n] = cnt
            self._df += cnt > 0
            self._ids.append(int(kf_id))
            self._n += 1
            self._weights = None

    def _idf_norms(self) -> tuple[np.ndarray, np.ndarray]:
        """IDF 依赖文档全集。每次追加都失效，查询本身不改变权重。"""
        n = self._n
        idf = (np.log((n + 1.0) / (self._df.astype(np.float32) + 1.0)) + 1.0).astype(
            np.float32, copy=False
        )
        C = self._C[:n]
        # 保持与原检索同形状、同行序的整表乘法。分块乘会改变 BLAS 的分线程和
        # 尾行求和顺序，可能改变临界分数的排名。临时浮点表只在建表或追加后使用一次。
        if C.flags.c_contiguous:
            counts = C.astype(np.float32, copy=False)
        else:
            counts = np.empty(C.shape, dtype=np.float32)
            step = max(1, _QUERY_CHUNK_ELEMS // self.V)
            for i in range(0, n, step):
                # 追加后的列存储先连续读入小块，避免逐行跨整表访问。
                counts[i:i + step] = C[i:i + step].copy(order="F")
        return idf, counts @ idf

    def query(self, des: np.ndarray, top_n: int = 4, min_score: float = 0.0
              ) -> list[tuple[int, float]]:
        """返回 [(kf_id, score)]，score ∈ [0,1]，越大越像同一处。"""
        return self.query_words(self.v.transform(des), top_n=top_n, min_score=min_score)

    def query_words(self, words: np.ndarray, top_n: int = 4, min_score: float = 0.0,
                    norm: str = "min") -> list[tuple[int, float]]:
        """同 query，但直接收 word id（跨会话索引已持久化直方图，免二次 transform）。

        norm="min"（默认，会话内回环的历史口径）：score = 交集 / min(双方 L1)。
        ⚠️ 该口径在**查询与文档词数悬殊**时有短文档偏置：查询帧词多时几乎必然覆盖
        短文档的全部词，交集≈文档总质量 ⇒ 短文档次次趋近满分霸榜
        （实测 wrld_home：025013 排名第一的帧 89% 是 des3d<50 的帧，把验证预算全部
        挤掉——`.tmp/_diag_025013_*.py`，2026-10-02）。
        norm="l1"（DBoW2 经典对称口径）：score = 0.5 + 交集/(双方 L1 之和)，∈[0.5,1]，
        两直方图完全不交时 0.5，完全相同时 1.0——对词数悬殊对称。
        **只该在查询/文档词数分布不一致的索引上用 l1**（跨会话：REF 侧 des3d 分布与
        查询侧不同）；会话内回环两侧同分布，保持 "min" 不动（参数停调 binding）。
        """
        if self._n == 0 or top_n <= 0:
            return []
        q = np.bincount(np.asarray(words, np.int64), minlength=self.V).astype(np.float32)
        nz = np.nonzero(q)[0]
        if not len(nz):
            return []
        # 范数计算会释放 GIL，须与追加互斥，避免旧权重覆盖刚失效的缓存。
        # 已写入的行和 ID 不再修改，拿到同一版本的前缀和权重后可并行打分。
        with self._lock:
            if self._weights is None:
                self._weights = self._idf_norms()
            idf_all, dn = self._weights
            n = self._n
            C = self._C[:n]
        q_nz = q[nz]
        idf_nz = idf_all[nz]
        qs = float(np.dot(q_nz, idf_nz))
        if not (math.isfinite(qs) and qs > 0.0):
            return []
        # 因 idf_all >= 1.0 > 0，min(C*idf, q*idf) == min(C, q) * idf，按行分块仅切 nz 列。
        num = np.empty(n, dtype=np.float32)
        step = max(1, min(n, _QUERY_CHUNK_ELEMS // len(nz)))
        for i in range(0, n, step):
            sub = C[i:i + step, nz].astype(np.float32, copy=False)
            np.minimum(sub, q_nz, out=sub)
            num[i:i + step] = sub @ idf_nz
        qs_f = np.float32(qs)
        with np.errstate(divide="ignore", invalid="ignore"):
            if norm == "l1":
                denom = dn + qs_f
                raw = np.float32(0.5) + num / np.maximum(denom, np.float32(1e-9))
                valid = np.isfinite(dn) & np.isfinite(num) & (dn >= 0.0) & np.isfinite(raw)
            else:
                denom = np.minimum(dn, qs_f)
                raw = num / np.maximum(denom, np.float32(1e-12))
                valid = np.isfinite(dn) & np.isfinite(num) & (denom > 0.0) & np.isfinite(raw)
        s = np.where(valid, raw, np.float32(0.0))
        order = np.argsort(-s)
        return [(self._ids[int(j)], float(s[j])) for j in order[:top_n] if s[j] >= min_score]
