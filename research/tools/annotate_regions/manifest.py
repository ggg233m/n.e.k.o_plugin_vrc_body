# -*- coding: utf-8 -*-
"""样本 manifest 的读取、路径解析与校验。

设计约束（来自任务书）：

* 工具**只读** manifest 与图像，绝不重新抽帧、绝不改写源文件。
* 图像路径解析对相对/绝对、正反斜杠都成立；找不到就是错误，不猜。
* 兼容本仓已有的 policy_obs.jsonl 字段（sid/world/i/t/img_L），见 FIELD_MAPPINGS。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .schema import SchemaError

#: 本工具自己的 manifest 字段名 -> 允许的别名。
#: 第一项是本工具的标准字段名，其余是仓库现有数据里出现过的写法。
FIELD_MAPPINGS: dict[str, tuple[str, ...]] = {
    "sample_id": ("sample_id", "id", "key"),
    "world": ("world", "world_key", "world_label"),
    "session_id": ("session_id", "sid", "session"),
    "frame_i": ("frame_i", "i", "frame", "frame_index"),
    "t": ("t", "t_rel", "time"),
    "image_path": ("image_path", "img_L", "image", "path"),
}


class ManifestError(SchemaError):
    """manifest 不可用。"""


@dataclass(frozen=True)
class SampleRecord:
    """一条样本引用。image_path 已解析成绝对路径。"""

    sample_id: str
    world: str
    session_id: str
    frame_i: int
    t: float | None
    image_path: Path
    raw: dict[str, Any]

    def to_context(self) -> dict[str, Any]:
        """给标注记录用的来源键（保留可追溯信息）。"""
        return {
            "sample_id": self.sample_id,
            "world": self.world,
            "session_id": self.session_id,
            "frame_i": self.frame_i,
            "t": self.t,
            "image_path": str(self.image_path),
        }


def _pick(raw: dict[str, Any], field: str) -> Any:
    for alias in FIELD_MAPPINGS[field]:
        if alias in raw and raw[alias] not in (None, ""):
            return raw[alias]
    return None


def _resolve_image(raw_path: str, *, root: Path, manifest_dir: Path) -> Path:
    """把图像引用解析成绝对路径。

    顺序：绝对路径 -> 相对 manifest 目录 -> 相对 manifest 的 root 字段。
    三条都失败就返回相对 manifest 目录的结果，由调用方判定是否存在（并报错），
    不会去猜"找一张名字相似的图"。
    """
    p = Path(raw_path)
    if p.is_absolute():
        return p
    for base in (manifest_dir, root):
        cand = base / p
        if cand.exists():
            return cand
    return manifest_dir / p


def load_manifest(path: Path, *, limit: int | None = None,
                  world: str | None = None) -> tuple[list[SampleRecord], dict[str, Any]]:
    """读取 manifest。支持 .jsonl（每行一个样本）与 .json（数组或含 samples 键）。

    返回 (records, meta)。meta 含 root 字段（若有）。
    重复 sample_id 直接报错 —— 重复键会让标注互相覆盖。
    """
    path = Path(path)
    if not path.exists():
        raise ManifestError(f"manifest 不存在: {path}")
    text = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        for lineno, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"{path}:{lineno} 不是合法 JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ManifestError(f"{path}:{lineno} 必须是对象")
            rows.append(obj)
    else:
        obj = json.loads(text)
        if isinstance(obj, list):
            rows = obj
        elif isinstance(obj, dict):
            rows = obj.get("samples") or obj.get("records") or []
            meta = {k: v for k, v in obj.items() if k not in ("samples", "records")}
        else:
            raise ManifestError("manifest 必须是数组或对象")

    root = Path(meta["root"]) if isinstance(meta.get("root"), str) else path.parent
    manifest_dir = path.parent

    records: list[SampleRecord] = []
    seen: dict[str, int] = {}
    for idx, raw in enumerate(rows):
        sid = _pick(raw, "sample_id")
        if sid is None:
            raise ManifestError(f"第 {idx} 条样本缺少 sample_id")
        sid = str(sid)
        if sid in seen:
            raise ManifestError(
                f"重复 sample_id: {sid!r}（第 {seen[sid]} 条与第 {idx} 条）")
        seen[sid] = idx
        img = _pick(raw, "image_path")
        if img is None:
            raise ManifestError(f"样本 {sid!r} 缺少 image_path")
        w = str(_pick(raw, "world") or "")
        if world is not None and w != world:
            continue
        fi = _pick(raw, "frame_i")
        try:
            frame_i = int(fi) if fi is not None else -1
        except (TypeError, ValueError) as exc:
            raise ManifestError(f"样本 {sid!r} 的 frame_i 不是整数: {fi!r}") from exc
        tv = _pick(raw, "t")
        try:
            tv = float(tv) if tv is not None else None
        except (TypeError, ValueError) as exc:
            raise ManifestError(f"样本 {sid!r} 的 t 不是数字: {tv!r}") from exc
        records.append(SampleRecord(
            sample_id=sid,
            world=w,
            session_id=str(_pick(raw, "session_id") or ""),
            frame_i=frame_i,
            t=tv,
            image_path=_resolve_image(str(img), root=root, manifest_dir=manifest_dir),
            raw=raw,
        ))
    if limit is not None and limit >= 0:
        records = records[:limit]
    meta.setdefault("root", str(root))
    return records, meta


def check_images_exist(records: Iterable[SampleRecord]) -> list[tuple[str, str]]:
    """返回 [(sample_id, 原因)]。空列表表示全部可解析。"""
    bad: list[tuple[str, str]] = []
    for r in records:
        if not r.image_path.exists():
            bad.append((r.sample_id, f"图像不存在: {r.image_path}"))
    return bad


def summarize_worlds(records: Sequence[SampleRecord]) -> dict[str, int]:
    """按世界统计样本数（导出/校验报告用）。"""
    out: dict[str, int] = {}
    for r in records:
        out[r.world] = out.get(r.world, 0) + 1
    return dict(sorted(out.items()))


def stratified_even_sample(
    records: Sequence[SampleRecord],
    *,
    per_world: int,
    min_gap_s: float = 0.0,
) -> list[SampleRecord]:
    """按世界分层并按时间均匀抽样，结果完全确定、无需随机种子。

    每个 world 取 ``per_world`` 条。优先使用记录中的 ``t`` 排序；缺失时间时
    回退到 ``frame_i``。``min_gap_s`` 只用于避免相邻帧，若数据本身不足以满足
    间隔，则保留最接近的候选并由调用方在元数据中记录实际间隔。
    """
    if per_world < 1:
        raise ManifestError("per_world 必须大于 0")
    if min_gap_s < 0:
        raise ManifestError("min_gap_s 不能为负数")

    by_world: dict[str, list[SampleRecord]] = {}
    for record in records:
        by_world.setdefault(record.world or "(none)", []).append(record)

    selected: list[SampleRecord] = []
    for world in sorted(by_world):
        rows = sorted(
            by_world[world],
            key=lambda r: (r.t is None, r.t if r.t is not None else float(r.frame_i), r.sample_id),
        )
        if len(rows) <= per_world:
            chosen = rows
        else:
            # 先取均匀位置，再按最小时间间隔过滤；这样不依赖随机种子。
            raw_indices = [
                round(i * (len(rows) - 1) / (per_world - 1))
                for i in range(per_world)
            ] if per_world > 1 else [len(rows) // 2]
            chosen = []
            for index in raw_indices:
                candidate = rows[index]
                if min_gap_s and chosen and candidate.t is not None and chosen[-1].t is not None:
                    if float(candidate.t) - float(chosen[-1].t) < min_gap_s:
                        continue
                chosen.append(candidate)
            # 过滤后不足时，从剩余样本中按时间顺序补齐，不重复。
            if len(chosen) < per_world:
                used = {r.sample_id for r in chosen}
                for candidate in rows:
                    if candidate.sample_id in used:
                        continue
                    chosen.append(candidate)
                    used.add(candidate.sample_id)
                    if len(chosen) >= per_world:
                        break
            chosen = sorted(chosen[:per_world], key=lambda r: (r.t is None, r.t if r.t is not None else float(r.frame_i), r.sample_id))
        selected.extend(chosen)
    return selected


def derive_sample_id(world: str, session_id: str, frame_i: int) -> str:
    """从 (world, session_id, frame_i) 生成确定性的 sample_id。

    只在**导入**旧数据时使用（见 CLI 的 import 子命令）。
    规则写死在这里，保证同一份输入每次导入得到同样的 ID，
    并且不含随机数、时间戳或递增计数器 —— 否则重跑一次导入就对不上上一轮标注。
    """
    w = world or "noworld"
    s = session_id or "nosession"
    if frame_i < 0:
        return "%s/%s" % (w, s)
    return "%s/%s/%06d" % (w, s, frame_i)
