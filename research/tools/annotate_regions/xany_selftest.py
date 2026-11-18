# -*- coding: utf-8 -*-
"""X-AnyLabeling 往返自检：用临时目录造样本，导出 -> 模拟人工修改 -> 回收 -> 比对。

刻意覆盖任务书点名的边界：同名帧跨会话、全部七类、object 两属性、
unknown / 未标、skipped、done 但空 polygon、多边形被删除、非整数坐标。
不碰任何真实工程目录。
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .schema import OBJECT_ATTRIBUTES, Polygon, SampleAnnotation
from . import xany


class _Rec:
    """最小 SampleRecord 替身（只需要导出用到的字段）。"""

    def __init__(self, sample_id, world, session_id, frame_i, t, image_path):
        self.sample_id = sample_id
        self.world = world
        self.session_id = session_id
        self.frame_i = frame_i
        self.t = t
        self.image_path = Path(image_path)


def run_selftest() -> tuple[bool, list[str]]:
    from PIL import Image
    lines: list[str] = []
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        lines.append(("  OK   " if cond else "  FAIL ") + name + (("  " + detail) if detail and not cond else ""))
        if not cond:
            ok = False

    tmp = Path(tempfile.mkdtemp(prefix="xany_selftest_"))
    try:
        src = tmp / "src"
        src.mkdir()
        # 两个会话故意用同一个 frame_i=759，制造同名帧
        specs = [
            ("home/S1/000759", "home", "S1", 759, 1.0, (448, 256)),
            ("home/S2/000759", "home", "S2", 759, 2.0, (448, 256)),  # 同名帧跨会话
        ]
        recs = []
        for sid, w, s, fi, t, size in specs:
            p = src / (sid.replace("/", "_") + ".jpg")
            Image.new("RGB", size, (30, 40, 50)).save(p)
            recs.append(_Rec(sid, w, s, fi, t, p))

        # 七类 + 属性 + 非整数坐标 + done 但空 polygon
        labels: dict[str, SampleAnnotation] = {}
        labels["home/S1/000759"] = SampleAnnotation(
            sample_id="home/S1/000759", world="home", session_id="S1",
            frame_i=759, t=1.0, image_path=str(recs[0].image_path), status="done",
            image_size=(448, 256),
            polygons=[
                Polygon("floor", ((10.25, 100.5), (430.75, 110.125), (420.5, 250.0))),
                Polygon("wall", ((1.5, 1.25), (200.0, 2.5), (199.5, 60.75))),
                Polygon("ceiling", ((5.5, 3.5), (300.0, 4.25), (299.0, 40.0))),
                Polygon("sky", ((350.0, 5.0), (445.5, 6.0), (444.0, 50.25))),
                Polygon("self_body", ((0.5, 200.0), (60.0, 205.5), (58.0, 255.0))),
                Polygon("unknown", ((100.0, 150.0), (150.5, 151.0), (149.0, 200.0))),
                Polygon("object", ((300.0, 120.0), (340.5, 121.0), (338.0, 160.0)),
                        attributes=("interactive",)),
                Polygon("object", ((250.0, 130.0), (270.5, 131.0), (268.0, 170.0)),
                        attributes=("noncollidable",)),
                Polygon("object", ((200.0, 140.0), (210.5, 141.0), (208.0, 180.0)),
                        attributes=tuple(OBJECT_ATTRIBUTES)),
            ])
        labels["home/S2/000759"] = SampleAnnotation(
            sample_id="home/S2/000759", world="home", session_id="S2",
            frame_i=759, t=2.0, image_path=str(recs[1].image_path), status="done",
            image_size=(448, 256), polygons=[])   # done 但空 polygon

        proj = tmp / "proj"
        meta = xany.export_project(recs, labels, proj)
        check("导出的样本数 = 2", meta["n_images"] == 2, str(meta["n_images"]))
        check("导出多边形数 = 9", meta["n_polygons"] == 9, str(meta["n_polygons"]))
        check("导出属性数 = 4", meta["n_attributes"] == 4, str(meta["n_attributes"]))
        by = meta["by_category"]
        check("七类齐全", all(c in by for c in
              ("floor", "wall", "object", "unknown", "ceiling", "self_body", "sky")), str(by))
        check("object 3 个", by.get("object") == 3, str(by.get("object")))

        # 同名帧必须映射到不同文件
        names = list(json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))["images"])
        check("同名帧映射到不同文件", len(set(names)) == 2, str(names))

        # 官方格式字段核对
        doc0 = json.loads((proj / "images" / (Path(names[0]).stem + ".json")).read_text(encoding="utf-8"))
        for f in ("version", "flags", "checked", "shapes", "imagePath",
                  "imageData", "imageHeight", "imageWidth"):
            check("官方字段存在: " + f, f in doc0)
        check("version = 4.3.1", doc0["version"] == "4.3.1", str(doc0["version"]))

        # 模拟人工修改：删掉第一个多边形、把 object 属性改成 yes、把 checked 改 false
        p0 = proj / "images" / (Path(names[0]).stem + ".json")
        d = json.loads(p0.read_text(encoding="utf-8"))
        before = len(d["shapes"])
        d["shapes"] = [s for s in d["shapes"] if s["label"] != "sky"]
        for s in d["shapes"]:
            if s["label"] == "object":
                s["attributes"]["interactive"] = "yes"
        p0.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

        # 模拟标记 skipped（官方 checked="failed"）
        p1 = proj / "images" / (Path(names[1]).stem + ".json")
        d1 = json.loads(p1.read_text(encoding="utf-8"))
        d1["checked"] = "failed"
        p1.write_text(json.dumps(d1, ensure_ascii=False), encoding="utf-8")

        back, rep = xany.import_project(proj)
        check("回收样本数 = 2", len(back) == 2, str(len(back)))
        a0 = back["home/S1/000759"]
        check("删除的多边形确实消失", len(a0.polygons) == before - 1,
              "%d -> %d" % (before, len(a0.polygons)))
        check("sky 已被删除", all(p.category != "sky" for p in a0.polygons))
        check("非整数坐标保持", any(abs(x - 10.25) < 1e-9 for p in a0.polygons
                                   for x, _ in p.points))
        objs = [p for p in a0.polygons if p.category == "object"]
        check("三个 object 都有 interactive",
              all("interactive" in p.attributes for p in objs), str([p.attributes for p in objs]))
        n_noncol = sum(1 for p in objs if "noncollidable" in p.attributes)
        check("noncollidable 只来自原始标注(2)", n_noncol == 2, str(n_noncol))
        a1 = back["home/S2/000759"]
        check("checked=failed 还原成 skipped", a1.status == "skipped", a1.status)
        check("skipped 帧多边形仍为空", a1.polygons == [])

        # 空 polygon 但 done 的第二轮（把 checked 改回 true）
        d1["checked"] = True
        p1.write_text(json.dumps(d1, ensure_ascii=False), encoding="utf-8")
        back2, _ = xany.import_project(proj)
        check("done+空polygon 不会退化成 unlabeled",
              back2["home/S2/000759"].status == "done", back2["home/S2/000759"].status)
        check("done+空polygon 的 polygons 为空", back2["home/S2/000759"].polygons == [])

        # 未标（checked=false 且无 shapes）
        d1["checked"] = False
        p1.write_text(json.dumps(d1, ensure_ascii=False), encoding="utf-8")
        back3, _ = xany.import_project(proj)
        check("checked=false 还原成 unlabeled",
              back3["home/S2/000759"].status == "unlabeled", back3["home/S2/000759"].status)

        # 拒绝覆盖
        try:
            xany.export_project(recs, labels, proj)
            check("重复导出被拒绝", False)
        except xany.XAnyError:
            check("重复导出被拒绝", True)

        # 未知类别必须报错
        bad = json.loads(p0.read_text(encoding="utf-8"))
        bad["shapes"].append({"label": "obstacle", "points": [[1, 1], [9, 1], [9, 9]],
                              "shape_type": "polygon", "attributes": {}})
        p0.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
        try:
            xany.import_project(proj)
            check("未知类别 obstacle 被拒绝", False)
        except xany.XAnyError as exc:
            check("未知类别 obstacle 被拒绝", "obstacle" in str(exc), str(exc)[:80])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    lines.append("")
    lines.append("SELFTEST " + ("PASS" if ok else "FAIL"))
    return ok, lines


