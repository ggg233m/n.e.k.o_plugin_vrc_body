# -*- coding: utf-8 -*-
"""X-AnyLabeling 双向转换（官方格式 v4.3.1 实测对齐）。

对齐依据（同版本 4.3.1 上游源码 + 官方发行版 exe 行为验证，不是猜测）：

* ``anylabeling/views/labeling/schema.py::create_xlabel_template``
  -> 顶层字段固定为 version/flags/checked/shapes/imagePath/imageData/imageHeight/imageWidth；
* ``shape.py`` -> ``Shape.attributes`` 是 **dict**，不是列表；
* ``label_file.py`` -> ``checked`` 只接受 ``True`` / ``False`` / ``"failed"``；
* ``widgets/utils/upload.py::validate_shape_attributes_config``
  -> 属性配置文件形如 ``{"label": {"属性名": ["选项A","选项B"]}}``，
     可选 ``__widget_types__`` 指定 combobox/radiobutton/lineedit/group_id。

所以要复现的"官方写法"是：

.. code-block:: json

   {"version": "4.3.1", "flags": {}, "checked": false,
    "shapes": [{"label": "object",
                "points": [[10.5, 20.25], [100.0, 20.0], [100.0, 80.0]],
                "attributes": {"interactive": "interactive"},
                "shape_type": "polygon", "group_id": null, "flags": {}}],
    "imagePath": "home__20261031_020757__000759_L.jpg",
    "imageData": null, "imageHeight": 256, "imageWidth": 448}
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .schema import (CATEGORIES, OBJECT_ATTRIBUTES, SCHEMA_VERSION, Polygon,
                     SampleAnnotation, SchemaError, validate_polygon)

#: 本机实测的官方版本号（写进每个 JSON 的 version 字段）。
#: 不是硬编码"最新版"，而是**安装时实际装到的版本**，升级要同步改这里。
XANY_FORMAT_VERSION = "4.3.1"

SHAPE_TYPE = "polygon"

#: X-AnyLabeling 里 category 放 label，属性值必须是"已定义选项之一"，
#: 且 selected_option 是选项字符串本身（读代码 attribute_selection_changed）。
#: 因此每个 object 属性都定义成 [未确认, 属性名] 两个选项，
#: 未确认时不写这个 key（= 不表态），而不是写 false。
ATTR_OPTION_YES = "yes"
ATTR_OPTION_UNKNOWN = "unknown"


class XAnyError(SchemaError):
    """X-AnyLabeling 转换失败。"""


@dataclass
class ImportReport:
    """导入/导出报告。字段不静默丢弃，全部计数。"""

    n_images: int = 0
    n_labeled: int = 0
    n_done: int = 0
    n_skipped: int = 0
    n_unlabeled: int = 0
    n_polygons: int = 0
    n_attributes: int = 0
    by_category: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unmapped_files: list[str] = field(default_factory=list)
    missing_json: list[str] = field(default_factory=list)
    missing_image: list[str] = field(default_factory=list)
    invalid_shapes: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_images": self.n_images,
            "n_labeled": self.n_labeled,
            "n_done": self.n_done,
            "n_skipped": self.n_skipped,
            "n_unlabeled": self.n_unlabeled,
            "n_polygons": self.n_polygons,
            "n_attributes": self.n_attributes,
            "by_category": dict(sorted(self.by_category.items())),
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "errors": self.errors[:200],
            "warnings": self.warnings[:200],
            "unmapped_files": self.unmapped_files[:200],
            "missing_json": self.missing_json[:200],
            "missing_image": self.missing_image[:200],
            "n_missing_image": len(self.missing_image),
            "invalid_shapes": self.invalid_shapes[:200],
            "n_invalid_shapes": len(self.invalid_shapes),
        }


def xany_image_name(sample_id: str) -> str:
    """把 sample_id 映射成 X-AnyLabeling 里用的图像文件名。

    必须是**单层目录内的唯一文件名**：X-AnyLabeling 是"一图一 JSON、同目录"的模型，
    10 个会话里有大量重复的帧号（每场都有 000759_L.jpg），
    所以必须把 world 和 session 编进文件名，不能靠 basename。

    规则：sample_id 里的 / 换成 __，非法字符换 _，再加 8 位哈希后缀防撞。
    """
    import re
    base = re.sub(r"[^A-Za-z0-9._-]", "_", sample_id.replace("/", "__"))
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8]
    return "%s__%s.jpg" % (base[:96], digest)

# 注：曾有过 sample_id_from_name()（从文件名反推身份），已删除。
# 身份只认 sidecar —— basename 反推会跨会话撞车，与本文件开头声明的口径冲突。


def attributes_config() -> dict[str, Any]:
    """生成官方"Shape Attributes"配置文件内容。

    只有 object 有属性；其它六类不出现在配置里，因此 UI 上也不会给它们弹属性面板。
    每个属性两个选项：unknown（未确认）/ yes（已确认），**unknown 必须排第一**（见下）。
    **没有 "no" 选项** —— 未选不等于否定，这与 schema 的"只记录已确认正例"一致。
    """
    # 顺序很关键：官方 update_attributes 在"该 shape 没有这个属性值"时会
    # **自动选中 options[0] 并写回磁盘**（label_widget.py:5331 / 5371）。
    # 所以 options[0] 必须是"未确认"这个无害值 ——
    # 若把 yes 放第一，用户**只是点开看一眼**就会被写成"已确认可交互/无碰撞"，
    # 那等于凭空制造正例。unknown 在前时，点开只会写入 unknown，
    # 而导入端把 unknown 当作"未确认"，不产生任何标签。
    opts = [ATTR_OPTION_UNKNOWN, ATTR_OPTION_YES]
    cfg: dict[str, Any] = {
        "object": {name: list(opts) for name in OBJECT_ATTRIBUTES},
    }
    return cfg


def _shape_from_polygon(poly: Polygon, *, label_map: dict[str, str] | None = None) -> dict[str, Any]:
    """把内部 Polygon 转成官方 shape dict。

    attributes 用 dict：{"interactive": "yes"}。
    未确认的属性**不写 key**（不是写 false/unknown），这样"没标"与"标了未确认"
    在往返时都不产生额外信息。
    """
    label = (label_map or {}).get(poly.category, poly.category)
    attrs: dict[str, str] = {}
    if poly.category == "object":
        for name in poly.attributes:
            if name in OBJECT_ATTRIBUTES:
                attrs[name] = ATTR_OPTION_YES
    return {
        "label": label,
        "score": None,
        "points": [[float(x), float(y)] for x, y in poly.points],
        "group_id": None,
        "difficult": False,
        "shape_type": SHAPE_TYPE,
        "flags": {},
        # description 是**用户写的**自由文本，导出时一律留空。
        # 不预填属性名：否则用户清空 attributes 后，description 里的残留
        # 会让属性"复活"，等于把"未确认"变成"已确认"。
        "description": "",
        "attributes": attrs,
        "kie_linking": [],
        "locked": False,
    }


def parse_description_attributes(text: Any, category: str) -> list[str]:
    """从「标签描述」里解析 object 属性。

    官方发行版 4.3.1 的属性面板没有暴露入口，但「标签描述」输入框可用，
    且实测 description 会被原样保存。所以给出这条人可读的通道：

        在 object 的标签描述里写 interactive 或 noncollidable，多个用逗号/空格分隔。

    规则：只认 OBJECT_ATTRIBUTES 里的词，大小写不敏感；其它文字忽略
    （描述是自由文本，不是契约字段，不能因为写了个别的词就报错）。
    非 object 类别一律返回空 —— 属性只对 object 有意义。
    """
    if category != "object" or not isinstance(text, str) or not text.strip():
        return []
    import re
    tokens = re.split(r"[,;\s]+", text.strip().lower())
    return [t for t in tokens if t in OBJECT_ATTRIBUTES]


def _polygon_from_shape(shape: dict[str, Any], *, label_map: dict[str, str] | None = None,
                        where: str = "") -> Polygon:
    """把官方 shape dict 转回内部 Polygon。严格校验，不静默降级。"""
    if not isinstance(shape, dict):
        raise XAnyError("%s: shape 不是对象" % where)
    label = shape.get("label")
    if not isinstance(label, str) or not label:
        raise XAnyError("%s: shape 缺少 label" % where)
    st = shape.get("shape_type")
    if st != SHAPE_TYPE:
        raise XAnyError("%s: shape_type=%r，只接受 polygon" % (where, st))
    reverse = {v: k for k, v in (label_map or {}).items()}
    cat = reverse.get(label, label)
    if cat not in CATEGORIES:
        raise XAnyError("%s: 未知类别 label=%r" % (where, label))
    pts = shape.get("points");
    if not isinstance(pts, (list, tuple)):
        raise XAnyError("%s: points 不是列表" % where)
    attrs_raw = shape.get("attributes") or {}
    if not isinstance(attrs_raw, dict):
        raise XAnyError("%s: attributes 必须是 dict（官方 Shape.attributes 是 dict）" % where)
    attrs: list[str] = []
    for k, v in attrs_raw.items():
        if cat != "object":
            raise XAnyError("%s: 只有 object 可以有属性，收到 %r" % (where, k))
        if k not in OBJECT_ATTRIBUTES:
            raise XAnyError("%s: 未知 object 属性 %r" % (where, k))
        # 只有 yes 才算"已确认"；unknown/其它值一律视为未确认，不产生负例
        if isinstance(v, str) and v.lower() == ATTR_OPTION_YES:
            attrs.append(k)
        elif isinstance(v, str) and v.lower() == ATTR_OPTION_UNKNOWN:
            pass
        elif isinstance(v, bool):
            # 官方 UI 若配成布尔，true 才算确认；false 只表示未确认
            if v:
                attrs.append(k)
        else:
            raise XAnyError("%s: 属性 %r 的值 %r 无法识别" % (where, k, v))
    # 第二通道：官方发行版没有属性面板，用户可以在「标签描述」里写
    # 逗号/空格分隔的属性名。实测 description 会被原样保存（不去不丢）。
    # 两条通道取并集；description 里认不出的词忽略（它是自由文本，不是契约字段）。
    desc_attrs = parse_description_attributes(shape.get("description"), cat)
    for a in desc_attrs:
        if a not in attrs:
            attrs.append(a)
    try:
        poly = Polygon(category=cat, points=tuple((float(p[0]), float(p[1])) for p in pts),
                       attributes=tuple(attrs))
    except (SchemaError, TypeError, ValueError, IndexError) as exc:
        raise XAnyError("%s: 多边形非法: %s" % (where, exc)) from exc
    return poly

def _sidecar_path(project_dir: Path) -> Path:
    return project_dir / "xany_map.json"


def _label_path_for(project_dir: Path, image_name: str) -> Path:
    """逐图 JSON 的路径。标准 labelme 布局：与图像同目录、同 basename。"""
    return Path(project_dir) / "images" / (Path(image_name).stem + ".json")


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    import os
    os.replace(tmp, path)


def export_project(
    records: Sequence[Any],
    labels: dict[str, SampleAnnotation],
    project_dir: Path,
    *,
    copy_images: bool = True,
    allow_existing: bool = False,
) -> dict[str, Any]:
    """生成 X-AnyLabeling 可直接打开的工程目录。

    目录结构（**写死**，文档同步）：

    * ``images/``            选中的帧，文件名 = xany_image_name(sample_id)
    * ``labels/``            逐图 JSON（与 images 同 basename）
    * ``shape_attributes.json``  官方"Shape Attributes"配置（只有 object）
    * ``xany_map.json``      权威 sidecar：文件名 <-> sample_id/world/session/frame_i/t
    * ``project.json``       本工程的元信息与计数

    **不覆盖已存在的 labels/ 里的 JSON**：X-AnyLabeling 里人工改过的文件是真相，
    除非显式 ``allow_existing=True``。
    """
    project_dir = Path(project_dir)
    # 采用标准 labelme 布局：JSON 与图像**同目录**。
    # X-AnyLabeling 在 label_widget.load_file 里默认找
    # `os.path.splitext(image)[0] + ".json"`（同一目录），
    # 只有显式 --output 才去别的目录找。同目录是"任何打开方式都成立"的布局。
    img_dir = project_dir / "images"
    lbl_dir = img_dir

    existing = list(lbl_dir.glob("*.json")) if lbl_dir.exists() else []
    if existing and not allow_existing:
        raise XAnyError(
            "目标 labels/ 已有 %d 个 JSON；拒绝覆盖。请换新目录，或显式 --allow-existing。"
            % len(existing))

    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    report = ImportReport(n_images=len(records))
    mapping: dict[str, Any] = {}

    for rec in records:
        sid = rec.sample_id
        ann = labels.get(sid)
        name = xany_image_name(sid)
        dst = img_dir / name
        src = Path(rec.image_path)
        if not src.exists():
            report.errors.append("%s: 源图不存在 %s" % (sid, src))
            continue
        if copy_images and not dst.exists():
            shutil.copy2(src, dst)

        size = (ann.image_size if ann and ann.image_size else None)
        if size is None:
            from PIL import Image as _Image
            try:
                with _Image.open(src) as im:
                    size = im.size
            except Exception as exc:
                report.errors.append("%s: 无法读取图像尺寸: %s" % (sid, exc))
                continue

        # 完成度：done -> checked=true；skipped -> "failed"（官方三态之一）；
        # unlabeled（含从未打开过）-> false。空 polygon 的 done 仍然是 true，
        # 因为"确认这一帧什么都没有"和"还没做"是不同结论。
        status = ann.status if ann else "unlabeled"
        checked: Any = False
        if status == "done":
            checked = True
            report.n_done += 1
        elif status == "skipped":
            checked = "failed"
            report.n_skipped += 1
        else:
            report.n_unlabeled += 1

        shapes = []
        if ann:
            for poly in ann.polygons:
                try:
                    probs = validate_polygon(poly, width=size[0], height=size[1])
                except Exception as exc:
                    report.errors.append("%s: 多边形校验崩溃: %s" % (sid, exc))
                    continue
                if probs:
                    report.errors.append("%s: 多边形非法（%s）: %s" % (sid, poly.category, "; ".join(probs)))
                    continue
                shapes.append(_shape_from_polygon(poly))
                report.n_polygons += 1
                report.by_category[poly.category] = report.by_category.get(poly.category, 0) + 1
                report.n_attributes += len(poly.attributes)

        doc = {
            "version": XANY_FORMAT_VERSION,
            "flags": {},
            "checked": checked,
            "shapes": shapes,
            # JSON 与图同目录，写裸文件名即可；官方按 dirname(json) 解析。
            "imagePath": name,
            "imageData": None,
            "imageHeight": int(size[1]),
            "imageWidth": int(size[0]),
        }
        _write_json_atomic(_label_path_for(project_dir, name), doc)
        if shapes or status != "unlabeled":
            report.n_labeled += 1

        mapping[name] = {
            "sample_id": sid,
            "world": rec.world,
            "session_id": rec.session_id,
            "frame_i": rec.frame_i,
            "t": rec.t,
            "source_image": str(src),
            "image_size": [int(size[0]), int(size[1])],
            "status": status,
            "schema_version": SCHEMA_VERSION,
            # note 没有官方 JSON 位置，按需求存进 sidecar（"不可直接放官方 JSON
            # 的字段存 sidecar"），回收时原样取回。
            "note": (ann.note if ann else ""),
        }

    # classes.txt：官方 CLI 的 --labels 接受"逗号列表或文件"，
    # 给文件后七类会出现在标签下拉里，且画布按类别稳定配色（实测有效）。
    (project_dir / "classes.txt").write_text(
        "".join(c + chr(10) for c in CATEGORIES), encoding="utf-8")
    _write_json_atomic(project_dir / "shape_attributes.json", attributes_config())
    _write_json_atomic(_sidecar_path(project_dir), {
        "xany_version": XANY_FORMAT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "categories": list(CATEGORIES),
        "object_attributes": list(OBJECT_ATTRIBUTES),
        "attribute_options": {"yes": ATTR_OPTION_YES, "unknown": ATTR_OPTION_UNKNOWN},
        "images": mapping,
    })

    meta = {
        "project_dir": str(project_dir),
        "xany_version": XANY_FORMAT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "categories": list(CATEGORIES),
        **report.as_dict(),
    }
    _write_json_atomic(project_dir / "project.json", meta)
    return meta

def load_sidecar(project_dir: Path) -> dict[str, Any]:
    p = _sidecar_path(Path(project_dir))
    if not p.exists():
        raise XAnyError("缺少 sidecar: %s（没有映射就无法可靠还原身份）" % p)
    return json.loads(p.read_text(encoding="utf-8"))


def import_project(
    project_dir: Path,
    *,
    require_all: bool = True,
    skip_invalid: bool = False,
) -> tuple[dict[str, SampleAnnotation], ImportReport]:
    """从 X-AnyLabeling 工程回收标注，返回 (labels, report)。

    **身份只认 sidecar**，不从文件名反推（basename 会跨会话撞车）。
    sidecar 里没有的 JSON 一律记为 unmapped，不猜。

    `require_all=True` 时，缺 JSON / 缺图像 / 缺 sidecar 直接抛错；
    设为 False 则只记进报告（用于"部分导入"的显式场景）。

    `skip_invalid=True` 时，单个**多边形**非法（面积过小、坐标越界）会被
    跳过并记进 `invalid_shapes`，而不是让整批回收失败。默认 False ——
    宁可整批失败也不要默默丢标注。人工标注里 10/3327 这种极小物体是正常的
    标注噪声，不是数据损坏，所以需要这个显式开关。
    """
    project_dir = Path(project_dir)
    sidecar = load_sidecar(project_dir)
    images = sidecar.get("images") or {}
    lbl_dir = project_dir / "images"
    if not lbl_dir.exists():
        raise XAnyError("缺少 images/ 目录: %s" % lbl_dir)

    report = ImportReport(n_images=len(images))
    labels: dict[str, SampleAnnotation] = {}
    # sidecar 里重复 sample_id 会让后一条静默覆盖前一条（丢帧）。
    # 必须在循环前显式检出，而不是让它悄悄发生。
    seen_sids: dict[str, str] = {}
    for name, info in images.items():
        s = info.get("sample_id")
        if isinstance(s, str) and s:
            if s in seen_sids:
                raise XAnyError(
                    "sidecar 里 sample_id 重复: %r（%s 与 %s）—— 会导致丢帧"
                    % (s, seen_sids[s], name))
            seen_sids[s] = name

    for name, info in images.items():
        sid = info.get("sample_id")
        if not isinstance(sid, str) or not sid:
            report.errors.append("sidecar 条目 %r 缺 sample_id" % name)
            continue
        # 图像本体也必须存在：只查 JSON 会漏掉"图丢了只剩标签"的情况
        img_path = Path(project_dir) / "images" / name
        if not img_path.exists():
            report.missing_image.append(name)
            if require_all:
                report.errors.append("%s: 缺少图像 %s" % (sid, name))
            continue
        jp = _label_path_for(project_dir, name)
        if not jp.exists():
            report.missing_json.append(name)
            if require_all:
                report.errors.append("%s: 缺少 JSON %s" % (sid, jp.name))
            continue
        try:
            doc = json.loads(jp.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise XAnyError("%s: JSON 解析失败: %s" % (jp.name, exc)) from exc

        where = jp.name
        # 身份校验：imagePath 必须与 sidecar 的文件名一致
        stated = doc.get("imagePath")
        if stated and os.path.basename(str(stated).replace("\\", "/")) != name:
            # JSON 与图同目录，imagePath 应当就是文件名本身。
            raise XAnyError("%s: imagePath=%r 与 sidecar 文件名 %r 不符"
                            % (where, stated, name))
        # 尺寸校验：与 sidecar 记录不符说明图文错配
        w = doc.get("imageWidth"); h = doc.get("imageHeight")
        exp = info.get("image_size")
        if exp and w is not None and h is not None:
            if [int(w), int(h)] != [int(exp[0]), int(exp[1])]:
                raise XAnyError("%s: 尺寸 %sx%s 与 sidecar %s 不符"
                                % (where, w, h, exp))

        checked = doc.get("checked", False)
        shapes = doc.get("shapes") or []
        polys: list[Polygon] = []
        for k, sh in enumerate(shapes):
            poly = _polygon_from_shape(sh, where="%s#shape%d" % (where, k))
            if exp:
                probs = validate_polygon(poly, width=int(exp[0]), height=int(exp[1]))
                if probs:
                    if skip_invalid:
                        report.invalid_shapes.append(
                            {"sample_id": sid, "index": k,
                             "category": poly.category, "problems": probs})
                        continue
                    raise XAnyError("%s#shape%d: 坐标非法: %s"
                                    % (where, k, "; ".join(probs)))
            polys.append(poly)
            report.n_polygons += 1
            report.by_category[poly.category] = report.by_category.get(poly.category, 0) + 1
            report.n_attributes += len(poly.attributes)

        # checked 三态还原成 status。关键："标了完成但一个多边形都没有" 仍是 done，
        # 不能因为 shapes 为空就退回 unlabeled —— 那正是"确认这一帧什么都没有"。
        if checked is True:
            status = "done"; report.n_done += 1
        elif checked == "failed":
            status = "skipped"; report.n_skipped += 1
        else:
            status = "unlabeled"; report.n_unlabeled += 1
            if polys:
                report.warnings.append(
                    "%s: checked=false 但仍有 %d 个多边形（已保留，状态记为 unlabeled）"
                    % (where, len(polys)))

        labels[sid] = SampleAnnotation(
            sample_id=sid,
            world=str(info.get("world") or ""),
            session_id=str(info.get("session_id") or ""),
            frame_i=int(info.get("frame_i", -1)),
            t=info.get("t"),
            image_path=str(info.get("source_image") or ""),
            status=status,
            polygons=polys,
            note=str(info.get("note") or ""),
            image_size=(int(exp[0]), int(exp[1])) if exp else None,
        )
        if polys or status != "unlabeled":
            report.n_labeled += 1

    # 反方向：labels/ 里有 JSON 但 sidecar 不认识 —— 绝不能静默丢弃
    known = {Path(n).stem for n in images}
    for jp in sorted(lbl_dir.glob("*.json")):
        if jp.stem not in known:
            report.unmapped_files.append(jp.name)

    if require_all and (report.missing_json or report.unmapped_files or report.errors):
        raise XAnyError(
            "导入不完整：缺 JSON %d、未映射 %d、错误 %d（加 --partial 可只报告不中断）"
            % (len(report.missing_json), len(report.unmapped_files), len(report.errors)))

    return labels, report


def write_labels_dir(labels: dict[str, SampleAnnotation], out_dir: Path,
                     *, annotator: str = "") -> Path:
    """把回收结果写成现有 AnnotationStore 能读的 labels.jsonl。

    默认写**新目录**；调用方负责先备份用户原始 labels。
    """
    from .store import AnnotationStore
    out_dir = Path(out_dir)
    store = AnnotationStore(out_dir, annotator=annotator)
    store.load()
    for sid in sorted(labels):
        ann = labels[sid]
        store.save(ann, image_size=ann.image_size)
    store.compact()
    return out_dir / "labels.jsonl"

def set_attributes(
    project_dir: Path,
    edits: Sequence[tuple[str, int, str]],
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """在**不打开 GUI** 的前提下，直接改工程里某个 shape 的物品属性。

    为什么需要这个命令：官方 4.3.1 发行版的"上传"菜单里没有"属性文件"入口，
    属性虽然能被读取/渲染（show_attributes: true），却没有 UI 可编辑。
    所以提供一个有据可查的替代路径，而不是让用户去手改 JSON。

    edits: [(sample_id 或 图像文件名, 多边形索引, "interactive"|"noncollidable"|"")]
    空字符串表示把该属性清掉（回到"未确认"）。

    只动 ``attributes`` 字段，其它字节保持不变（读写都走同一个 JSON 结构）。
    默认写盘前会把原文件备份到 ``<name>.bak``；``dry_run=True`` 只报告不写。
    """
    project_dir = Path(project_dir)
    sidecar = load_sidecar(project_dir)
    images = sidecar.get("images") or {}
    by_name = {n: info for n, info in images.items()}
    by_sid = {info.get("sample_id"): n for n, info in images.items()}

    report: dict[str, Any] = {"changed": [], "errors": [], "dry_run": dry_run}
    touched: dict[Path, dict[str, Any]] = {}

    for key, idx, attr in edits:
        name = None
        if key in by_name:
            name = key
        elif key in by_sid:
            name = by_sid[key]
        if name is None:
            report["errors"].append("找不到样本: %r" % key)
            continue
        if attr and attr not in OBJECT_ATTRIBUTES:
            report["errors"].append("%s: 未知属性 %r" % (key, attr))
            continue
        jp = _label_path_for(project_dir, name)
        if not jp.exists():
            report["errors"].append("%s: 缺少 JSON %s" % (key, jp.name))
            continue
        doc = touched.get(jp) or json.loads(jp.read_text(encoding="utf-8"))
        touched[jp] = doc
        shapes = doc.get("shapes") or []
        if idx < 0 or idx >= len(shapes):
            report["errors"].append("%s: 多边形索引 %d 越界（共 %d 个）"
                                    % (key, idx, len(shapes)))
            continue
        sh = shapes[idx]
        if sh.get("label") != "object":
            report["errors"].append("%s#%d: 只有 object 可以有属性，该 shape 是 %r"
                                    % (key, idx, sh.get("label")))
            continue
        attrs = dict(sh.get("attributes") or {})
        before = dict(attrs)
        if attr:
            attrs[attr] = ATTR_OPTION_YES
        else:
            for a in OBJECT_ATTRIBUTES:
                attrs.pop(a, None)
        if attrs == before:
            continue
        sh["attributes"] = attrs
        report["changed"].append({"sample": key, "index": idx,
                                  "before": before, "after": attrs})

    if not dry_run:
        for jp, doc in touched.items():
            bak = jp.with_suffix(jp.suffix + ".bak")
            if not bak.exists():
                bak.write_bytes(jp.read_bytes())
            _write_json_atomic(jp, doc)
    report["n_files"] = len(touched)
    report["n_changed"] = len(report["changed"])
    return report


def list_attribute_targets(project_dir: Path) -> list[dict[str, Any]]:
    """列出所有可改属性的 object shape，供 set_attributes 用。"""
    project_dir = Path(project_dir)
    sidecar = load_sidecar(project_dir)
    out: list[dict[str, Any]] = []
    for name, info in sorted((sidecar.get("images") or {}).items()):
        jp = _label_path_for(project_dir, name)
        if not jp.exists():
            continue
        doc = json.loads(jp.read_text(encoding="utf-8"))
        for i, sh in enumerate(doc.get("shapes") or []):
            if sh.get("label") != "object":
                continue
            out.append({"sample_id": info.get("sample_id"), "image": name,
                        "index": i, "attributes": dict(sh.get("attributes") or {})})
    return out
