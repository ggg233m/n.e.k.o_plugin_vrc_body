# -*- coding: utf-8 -*-
"""标注库：增量落盘、恢复、校验、导出。

落盘策略（任务书要求可恢复继续）：

* 每个样本一条记录，追加到 labels.jsonl，**不是**一次写整个文件；
* 同一样本再次保存 = 在 jsonl 里再写一条，读取时以**最后一条**为准；
* 这样崩溃/断电最多丢最后一条，不会把整份标注写坏；
* compaction 用临时文件 + 原子替换，避免半行。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .schema import (CATEGORIES, SCHEMA_VERSION, Polygon, SampleAnnotation,
                     SchemaError, validate_polygon)

LABELS_NAME = "labels.jsonl"
META_NAME = "annotations.json"


@dataclass
class StoreStats:
    total: int
    done: int
    skipped: int
    unlabeled: int
    polygons: int


class AnnotationStore:
    """把一个输出目录当作标注库。目录与源数据目录完全分离。"""

    def __init__(self, out_dir: Path, *, annotator: str = "") -> None:
        self.out_dir = Path(out_dir)
        self.annotator = annotator
        self.labels_path = self.out_dir / LABELS_NAME
        self.meta_path = self.out_dir / META_NAME
        self._latest: dict[str, SampleAnnotation] = {}

    def load(self) -> dict[str, SampleAnnotation]:
        """读回已有标注。坏行跳过，不让一行坏数据挡住整份标注。"""
        self._latest = {}
        if not self.labels_path.exists():
            return self._latest
        with self.labels_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                try:
                    ann = SampleAnnotation.from_dict(obj)
                except SchemaError:
                    continue
                self._latest[ann.sample_id] = ann
        return self._latest

    def get(self, sample_id: str) -> SampleAnnotation | None:
        return self._latest.get(sample_id)

    def save(self, ann: SampleAnnotation, *,
             image_size: tuple[int, int] | None = None) -> None:
        """追加一条记录并立刻 fsync。同一样本以最后一条为准。"""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        rec = ann.to_dict(annotator=self.annotator, image_size=image_size)
        line = json.dumps(rec, ensure_ascii=False, allow_nan=False)
        with self.labels_path.open("a", encoding="utf-8") as f:
            f.write(line + chr(10))
            f.flush()
            os.fsync(f.fileno())
        self._latest[ann.sample_id] = ann

    def write_meta(self, *, manifest_path: str,
                   extra: dict[str, Any] | None = None) -> None:
        """写 annotations.json：manifest 来源、schema 版本、标注者、时间。"""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "manifest": str(manifest_path),
            "annotator": self.annotator,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "categories": list(CATEGORIES),
        }
        if extra:
            meta.update(extra)
        tmp = self.meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.meta_path)

    def compact(self) -> int:
        """把 jsonl 压成每样本一条（保留最后一条）。返回压缩后行数。"""
        if not self.labels_path.exists():
            return 0
        latest = self.load()
        tmp = self.labels_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for ann in latest.values():
                rec = ann.to_dict(annotator=self.annotator, image_size=None)
                f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + chr(10))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.labels_path)
        return len(latest)

    def counts(self, records: Sequence[Any]) -> StoreStats:
        """按 manifest 的样本全集统计完成度（manifest 有但没标 = unlabeled）。"""
        done = skipped = polygons = 0
        for r in records:
            ann = self._latest.get(r.sample_id)
            if ann is None or ann.status == "unlabeled":
                continue
            if ann.status == "skipped":
                skipped += 1
            else:
                done += 1
            polygons += len(ann.polygons)
        total = len(records)
        return StoreStats(total=total, done=done, skipped=skipped,
                          unlabeled=total - done - skipped, polygons=polygons)
