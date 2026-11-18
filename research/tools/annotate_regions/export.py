# -*- coding: utf-8 -*-
"""导出：把多边形标注栅格化成 mask / patch 标签（可重复步骤）。

两条硬约束（任务书）：

1. **不改变原标注**：本模块只读 labels.jsonl，只写导出目录；
2. **patch 网格必须来自真实 processor**，不能硬编码 14x8。
   本模块的 patch 网格由调用方显式传入 (grid_h, grid_w)，
   默认值来自实测的 GameScaling-0.8B-S3 视觉塔（见 VISION_GRID_*），
   但**不**在此处 import torch/transformers —— 导出不该依赖推理环境。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .schema import (CATEGORIES, MASK_INDEX, MASK_INDEX_UNLABELED,
                     OBJECT_ATTRIBUTES,
                     SCHEMA_VERSION, SampleAnnotation)

#: 实测值（2026-11-06 审计）：GameScaling-0.8B-S3 视觉塔对 448x256 输入给出
#: grid_thw=[1,16,28] -> merge 2x2 -> 8x14 = 112 个 LM 侧视觉 token。
#: 这两个常量只是**默认参数**，必须可由命令行覆盖；换模型/换分辨率时不能沿用。
VISION_GRID_H = 8
VISION_GRID_W = 14
VISION_PATCH_GRID_H = 16
VISION_PATCH_GRID_W = 28


def rasterize_mask(polys: Sequence[Any], width: int, height: int) -> np.ndarray:
    """把多边形画成 uint8 索引图。0 = 未标注，其余见 MASK_INDEX。

    后画的多边形覆盖先画的；unknown 也是普通类别，同样参与覆盖。
    """
    img = Image.new("L", (width, height), MASK_INDEX_UNLABELED)
    draw = ImageDraw.Draw(img)
    for poly in polys:
        idx = MASK_INDEX.get(poly.category)
        if idx is None:
            continue
        pts = [(float(x), float(y)) for x, y in poly.points]
        if len(pts) < 3:
            continue
        draw.polygon(pts, fill=idx)
    return np.asarray(img, dtype=np.uint8)


def mask_to_patch_labels(mask: np.ndarray, *, grid_h: int, grid_w: int,
                         min_coverage: float = 0.5) -> np.ndarray:
    """把像素 mask 汇总到 patch 网格，返回 int8，-1 表示该 patch 无标签。

    规则：取每个 patch 内覆盖最多的类别；若该类别占比 < min_coverage，
    或整个 patch 未被标注，则该 patch 记为 -1，而不是猜一个类别。
    """
    h, w = mask.shape[:2]
    out = np.full((grid_h, grid_w), -1, dtype=np.int8)
    ys = np.arange(h) * grid_h // h
    xs = np.arange(w) * grid_w // w
    for r in range(grid_h):
        row_keys = np.nonzero(ys == r)[0]
        if row_keys.size == 0:
            continue
        for c in range(grid_w):
            col_keys = np.nonzero(xs == c)[0]
            if col_keys.size == 0:
                continue
            block = mask[np.ix_(row_keys, col_keys)].ravel()
            counts = np.bincount(block, minlength=len(CATEGORIES) + 1)
            label_ids = counts[1:]
            if label_ids.sum() == 0:
                continue
            best = int(np.argmax(label_ids))
            frac = label_ids[best] / block.size
            if frac < min_coverage:
                continue
            out[r, c] = best
    return out


def mask_to_patch_attributes(masks: dict[str, np.ndarray], *, grid_h: int,
                             grid_w: int, min_coverage: float = 0.5) -> np.ndarray:
    """汇总仅有正例证据的物品属性；-1 表示未知/未标，1 表示已确认属性。"""
    out = np.full((len(OBJECT_ATTRIBUTES), grid_h, grid_w), -1, dtype=np.int8)
    for ai, name in enumerate(OBJECT_ATTRIBUTES):
        mask = masks.get(name)
        if mask is None or not np.any(mask):
            continue
        h, w = mask.shape[:2]
        ys = np.arange(h) * grid_h // h
        xs = np.arange(w) * grid_w // w
        for r in range(grid_h):
            row_keys = np.nonzero(ys == r)[0]
            if row_keys.size == 0:
                continue
            for c in range(grid_w):
                col_keys = np.nonzero(xs == c)[0]
                if col_keys.size == 0:
                    continue
                block = mask[np.ix_(row_keys, col_keys)]
                if float(block.mean()) >= min_coverage:
                    out[ai, r, c] = 1
    return out


def rasterize_attribute_masks(polys: Sequence[Any], width: int,
                              height: int) -> dict[str, np.ndarray]:
    """只栅格化人工确认的 object 正例；未标属性保持未知，不推断为否。"""
    masks = {name: Image.new("L", (width, height), 0)
             for name in OBJECT_ATTRIBUTES}
    draws = {name: ImageDraw.Draw(img) for name, img in masks.items()}
    for poly in polys:
        if poly.category != "object":
            continue
        pts = [(float(x), float(y)) for x, y in poly.points]
        if len(pts) < 3:
            continue
        for name in poly.attributes:
            if name in draws:
                draws[name].polygon(pts, fill=1)
    return {name: np.asarray(img, dtype=np.uint8)
            for name, img in masks.items()}


def safe_filename(sample_id: str, *, max_len: int = 120) -> str:
    """把 sample_id 转成安全的单个文件名。

    sample_id 里可能含 "/"（如 home/session/000759），直接当路径用会在磁盘上
    造出目录层级，甚至因为目录不存在而报错（实测踩到）。
    这里做可逆性够用的转义：非 [A-Za-z0-9._-] 一律换成 "_"，
    并附一段短哈希防止不同 ID 转义后撞名。
    """
    import hashlib
    import re
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", sample_id)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len]
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8]
    return "%s_%s" % (cleaned, digest)


def _infer_size_from_polygons(ann: SampleAnnotation) -> tuple[int, int] | None:
    """没有 image_size 记录时，用多边形包围盒兜一个下界（仅导出用，不写回）。"""
    pts = [(x, y) for p in ann.polygons for x, y in p.points]
    if not pts:
        return None
    mx = max(x for x, _ in pts)
    my = max(y for _, y in pts)
    return (int(mx) + 1, int(my) + 1)


def export_dir(labels: dict[str, SampleAnnotation], records: Sequence[Any],
               out_dir: Path, *, grid_h: int = VISION_GRID_H,
               grid_w: int = VISION_GRID_W,
               image_size_of: dict[str, tuple[int, int]] | None = None,
               write_masks: bool = True) -> dict[str, Any]:
    """导出 mask PNG + patch 标签 npz + 清单 json。返回摘要。

    records 决定导出哪些样本；未标注或跳过的样本不导出，只计入 skipped。
    """
    out_dir = Path(out_dir)
    mask_dir = out_dir / "masks"
    if write_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, Any]] = []
    patch_stack: list[np.ndarray] = []
    patch_attribute_stack: list[np.ndarray] = []
    patch_ids: list[str] = []
    skipped = 0
    for r in records:
        ann = labels.get(r.sample_id)
        if ann is None or ann.status != "done":
            skipped += 1
            continue
        # 尺寸优先级：调用方显式给 > 标注记录里存的 > 多边形包围盒。
        # 最后一条只是兜底，空标注（合法）在它这里会失败，所以前两条必须可靠。
        size = (image_size_of or {}).get(r.sample_id)
        if size is None:
            size = ann.image_size
        if size is None:
            size = _infer_size_from_polygons(ann)
        if size is None:
            skipped += 1
            continue
        w, h = size
        mask = rasterize_mask(ann.polygons, w, h)
        if write_masks:
            Image.fromarray(mask, mode="L").save(
                mask_dir / (safe_filename(r.sample_id) + ".png"))
        pl = mask_to_patch_labels(mask, grid_h=grid_h, grid_w=grid_w)
        attr_masks = rasterize_attribute_masks(ann.polygons, w, h)
        pa = mask_to_patch_attributes(attr_masks, grid_h=grid_h, grid_w=grid_w)
        patch_stack.append(pl)
        patch_attribute_stack.append(pa)
        patch_ids.append(r.sample_id)
        exported.append({"sample_id": r.sample_id,
                         "mask_file": safe_filename(r.sample_id) + ".png",
                         "world": r.world,
                         "image_size": [w, h],
                         "categories": sorted({p.category for p in ann.polygons}),
                         "n_polygons": len(ann.polygons),
                         "labeled_patches": int((pl >= 0).sum()),
                         "total_patches": int(pl.size)})
    if patch_stack:
        np.savez_compressed(out_dir / "patch_labels.npz",
                            labels=np.stack(patch_stack),
                            patch_attributes=np.stack(patch_attribute_stack),
                            attribute_names=np.array(OBJECT_ATTRIBUTES),
                            sample_id=np.array(patch_ids),
                            grid=np.array([grid_h, grid_w]),
                            categories=np.array(CATEGORIES))
    summary = {
        "schema_version": SCHEMA_VERSION,
        "grid": [grid_h, grid_w],
        "categories": list(CATEGORIES),
        "n_exported": len(exported),
        "n_skipped": skipped,
        "samples": exported,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "export_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
