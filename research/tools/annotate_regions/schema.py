# -*- coding: utf-8 -*-
"""标注数据契约：类别、多边形、样本键、版本。

这里是**唯一**定义类别与字段的地方，其它模块一律 import 本模块，
不允许各自维护一份字符串常量（仓库已因同类问题踩过坑）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

#: 标注 schema 版本。任何字段语义变化都必须升版本，
#: 因为导出的标签会被训练/评测侧当作真值引用。
SCHEMA_VERSION = "visible_regions_v2"

#: 类别。**没有 obstacle** —— 见 __init__ 里的说明。
#: unknown 是显式类别，不是一个"没标"的空位：它表示"这块地方我看不清/判断不了"，
#: 与"这里什么都没有"是不同结论，必须能分别落盘。新类追加在旧类之后，保持旧 mask index 稳定。
CATEGORIES: tuple[str, ...] = (
    "floor", "wall", "object", "unknown", "ceiling", "self_body", "sky"
)
OBJECT_ATTRIBUTES: tuple[str, ...] = ("interactive", "noncollidable")

CATEGORY_IDS: dict[str, int] = {name: i for i, name in enumerate(CATEGORIES)}

#: 导出 mask 时的索引图取值：0 保留给"未标注"，
#: 因此 unknown 不能是 0，否则"未标注"和"标了 unknown"会混成一类。
MASK_INDEX: dict[str, int] = {name: i + 1 for i, name in enumerate(CATEGORIES)}
MASK_INDEX_UNLABELED = 0

#: 一个多边形至少要有 3 个顶点，且面积不能小到是误点。
MIN_POLY_POINTS = 3
MIN_POLY_AREA_PX = 16.0


class SchemaError(ValueError):
    """标注数据不符合契约。"""


@dataclass(frozen=True)
class Polygon:
    """图像像素坐标系下的闭合多边形（左上为原点，y 向下）。

    坐标是 **float 像素坐标**，不是归一化坐标，也不是 canvas 坐标。
    存像素是因为它与人眼看到的一致、可被任何工具二次使用；
    归一化留到导出时按需换算。
    """

    category: str
    points: tuple[tuple[float, float], ...]
    attributes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"category": self.category,
                "points": [[float(x), float(y)] for x, y in self.points],
                "attributes": list(self.attributes)}

    @staticmethod
    def from_dict(obj: Any) -> "Polygon":
        if not isinstance(obj, dict):
            raise SchemaError("多边形必须是对象")
        cat = obj.get("category")
        pts = obj.get("points")
        attrs = obj.get("attributes", [])
        if not isinstance(cat, str):
            raise SchemaError("多边形缺少 category")
        if not isinstance(pts, (list, tuple)):
            raise SchemaError("多边形缺少 points 列表")
        if not isinstance(attrs, (list, tuple)) or any(not isinstance(a, str) for a in attrs):
            raise SchemaError("attributes 必须是字符串列表")
        if len(set(attrs)) != len(attrs) or any(a not in OBJECT_ATTRIBUTES for a in attrs):
            raise SchemaError("object attributes 含重复值或未知值")
        if attrs and cat != "object":
            raise SchemaError("只有 object 多边形可以带物品属性")
        cleaned: list[tuple[float, float]] = []
        for p in pts:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise SchemaError("多边形顶点必须是 [x, y]")
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError) as exc:
                raise SchemaError("多边形顶点必须是数字") from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise SchemaError("多边形顶点不能是 NaN/Inf")
            cleaned.append((x, y))
        return Polygon(category=cat, points=tuple(cleaned), attributes=tuple(attrs))


def polygon_area(points: Sequence[tuple[float, float]]) -> float:
    """鞋带公式求面积（绝对值，与顶点绕向无关）。"""
    n = len(points)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def validate_polygon(poly: Polygon, *, width: int, height: int,
                     tolerance: float = 1.5) -> list[str]:
    """返回问题列表；空列表表示合法。

    tolerance 允许顶点略微越界（用户滚轮缩放到边缘时常见），
    但**不允许**整片跑到图像外面 —— 那种情况一定是坐标映射错了。
    """
    problems: list[str] = []
    if poly.category not in CATEGORY_IDS:
        problems.append(f"未知类别: {poly.category!r}")
    if any(a not in OBJECT_ATTRIBUTES for a in poly.attributes):
        problems.append("物品属性包含未知值")
    if len(set(poly.attributes)) != len(poly.attributes):
        problems.append("物品属性重复")
    if poly.attributes and poly.category != "object":
        problems.append("只有 object 多边形可以带物品属性")
    n = len(poly.points)
    if n < MIN_POLY_POINTS:
        problems.append(f"顶点数 {n} < {MIN_POLY_POINTS}")
        return problems
    for i, (x, y) in enumerate(poly.points):
        if not (math.isfinite(x) and math.isfinite(y)):
            problems.append(f"顶点 {i} 不是有限数")
            continue
        if x < -tolerance or x > width + tolerance:
            problems.append(f"顶点 {i} x={x:.1f} 超出 [0, {width}]")
        if y < -tolerance or y > height + tolerance:
            problems.append(f"顶点 {i} y={y:.1f} 超出 [0, {height}]")
    area = polygon_area(poly.points)
    if area < MIN_POLY_AREA_PX:
        problems.append(f"面积 {area:.1f}px2 小于 {MIN_POLY_AREA_PX}px2")
    return problems


def clamp_point(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    """把顶点夹回图像范围内（保存前调用，避免浮点误差写出越界值）。"""
    return (min(max(float(x), 0.0), float(width)),
            min(max(float(y), 0.0), float(height)))


@dataclass
class SampleAnnotation:
    """一个样本的完整标注。"""

    sample_id: str
    world: str = ""
    session_id: str = ""
    frame_i: int = -1
    t: float | None = None
    image_path: str = ""
    status: str = "unlabeled"          # unlabeled | done | skipped
    polygons: list[Polygon] = field(default_factory=list)
    note: str = ""
    #: 保存时记录的源图像尺寸 (w, h)。导出栅格化必须知道画布大小，
    #: 而"从多边形包围盒猜"在空标注（合法：这一帧什么都没有）时会失败。
    image_size: tuple[int, int] | None = None

    def to_dict(self, *, schema_version: str = SCHEMA_VERSION,
                annotator: str = "",
                image_size: tuple[int, int] | None = None) -> dict[str, Any]:
        size = image_size if image_size is not None else self.image_size
        w, h = size if size else (None, None)  # type: ignore[assignment]
        return {
            "schema_version": schema_version,
            "sample_id": self.sample_id,
            "world": self.world,
            "session_id": self.session_id,
            "frame_i": self.frame_i,
            "t": self.t,
            "image_path": self.image_path,
            "image_size": [w, h],
            "status": self.status,
            "polygons": [p.to_dict() for p in self.polygons],
            "note": self.note,
            "annotator": annotator,
        }

    @staticmethod
    def from_dict(obj: dict[str, Any]) -> "SampleAnnotation":
        if not isinstance(obj, dict):
            raise SchemaError("标注记录必须是对象")
        sid = obj.get("sample_id")
        if not isinstance(sid, str) or not sid:
            raise SchemaError("标注记录缺少 sample_id")
        polys = obj.get("polygons") or []
        if not isinstance(polys, list):
            raise SchemaError("polygons 必须是列表")
        return SampleAnnotation(
            sample_id=sid,
            world=str(obj.get("world") or ""),
            session_id=str(obj.get("session_id") or ""),
            frame_i=int(obj.get("frame_i", -1)),
            t=obj.get("t"),
            image_path=str(obj.get("image_path") or ""),
            status=str(obj.get("status") or "unlabeled"),
            polygons=[Polygon.from_dict(p) for p in polys],
            note=str(obj.get("note") or ""),
            image_size=_size_from(obj.get("image_size")),
        )


def _size_from(raw: Any) -> tuple[int, int] | None:
    """解析存下来的 image_size；形状不对就当作没有，不猜。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        w, h = int(raw[0]), int(raw[1])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return (w, h)
