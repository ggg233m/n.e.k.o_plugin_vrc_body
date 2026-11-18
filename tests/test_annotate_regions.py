# -*- coding: utf-8 -*-
"""可见区域标注工具的行为测试。

覆盖任务书要求的六项：manifest 解析、路径解析、安全不覆盖源数据、
标注 JSON round-trip、polygon 坐标边界/验证、恢复/增量保存、world/category 汇总。
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "research" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from annotate_regions import export as export_mod  # noqa: E402
from annotate_regions.manifest import (ManifestError, load_manifest,  # noqa: E402
                                       stratified_even_sample, summarize_worlds)
from annotate_regions.schema import (CATEGORIES, MASK_INDEX, Polygon,  # noqa: E402
                                     OBJECT_ATTRIBUTES, SampleAnnotation, SchemaError,
                                     polygon_area, validate_polygon)
from annotate_regions.store import AnnotationStore  # noqa: E402


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))


class ManifestParseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self._tmpdir());
        (self.tmp / "img").mkdir(parents=True, exist_ok=True)
        for name in ("a.jpg", "b.jpg"):
            Image.new("RGB", (64, 32), (10, 20, 30)).save(self.tmp / "img" / name)

    def _tmpdir(self):
        import tempfile
        return tempfile.mkdtemp(prefix="ann_test_")

    def test_jsonl_basic(self):
        m = self.tmp / "m.jsonl"
        _write_jsonl(m, [
            {"sample_id": "s1", "world": "home", "session_id": "sess1",
             "frame_i": 10, "t": 1.5, "image_path": "img/a.jpg"},
            {"sample_id": "s2", "world": "home", "session_id": "sess1",
             "frame_i": 20, "t": 2.5, "image_path": "img/b.jpg"},
        ])
        recs, meta = load_manifest(m)
        self.assertEqual([r.sample_id for r in recs], ["s1", "s2"])
        self.assertEqual(recs[0].world, "home")
        self.assertEqual(recs[1].frame_i, 20)
        self.assertAlmostEqual(recs[0].t, 1.5)
        self.assertTrue(recs[0].image_path.exists())
        self.assertEqual(meta["root"], str(m.parent))

    def test_duplicate_sample_id_rejected(self):
        m = self.tmp / "dup.jsonl"
        _write_jsonl(m, [
            {"sample_id": "x", "image_path": "img/a.jpg"},
            {"sample_id": "x", "image_path": "img/b.jpg"},
        ])
        with self.assertRaises(ManifestError):
            load_manifest(m)

    def test_missing_required_field(self):
        m = self.tmp / "bad.jsonl"
        _write_jsonl(m, [{"world": "home", "image_path": "img/a.jpg"}])
        with self.assertRaises(ManifestError):
            load_manifest(m)

    def test_json_object_with_root(self):
        m = self.tmp / "m.json"
        m.write_text(json.dumps({"root": str(self.tmp), "samples": [
            {"sample_id": "s1", "world": "w1", "image_path": "img/a.jpg"}]}), encoding="utf-8")
        recs, meta = load_manifest(m)
        self.assertEqual(len(recs), 1)
        self.assertTrue(recs[0].image_path.exists())

    def test_limit_and_world_filter(self):
        m = self.tmp / "m2.jsonl"
        _write_jsonl(m, [
            {"sample_id": "a", "world": "w1", "image_path": "img/a.jpg"},
            {"sample_id": "b", "world": "w2", "image_path": "img/b.jpg"},
        ])
        recs, _ = load_manifest(m, world="w2")
        self.assertEqual([r.sample_id for r in recs], ["b"])
        recs, _ = load_manifest(m, limit=1)
        self.assertEqual(len(recs), 1)

    def test_alias_fields_from_policy_obs(self):
        """兼容仓库现有 policy_obs.jsonl 的字段写法（含派生 sample_id）。"""
        from annotate_regions.manifest import derive_sample_id
        m = self.tmp / "obs.jsonl"
        _write_jsonl(m, [{"sample_id": derive_sample_id("home", "20261031_020757", 759),
                          "i": 759, "t": 32.53, "img_L": "img/a.jpg",
                          "sid": "20261031_020757", "world": "home"}])
        recs, _ = load_manifest(m)
        self.assertEqual(recs[0].frame_i, 759)
        self.assertEqual(recs[0].session_id, "20261031_020757")
        self.assertEqual(recs[0].image_path.name, "a.jpg")
        self.assertTrue(recs[0].image_path.exists())
        self.assertEqual(recs[0].sample_id, "home/20261031_020757/000759")

    def test_sample_id_derivation_is_deterministic(self):
        """同一输入必须永远得到同一 ID，否则重跑导入会丢掉上一轮标注。"""
        from annotate_regions.manifest import derive_sample_id
        a = derive_sample_id("home", "s1", 42)
        b = derive_sample_id("home", "s1", 42)
        self.assertEqual(a, b)
        self.assertEqual(a, "home/s1/000042")
        self.assertNotEqual(a, derive_sample_id("home", "s1", 43))

    def test_missing_sample_id_is_error_not_guessed(self):
        """loader 不许替用户编 sample_id —— 必须显式走 import。"""
        m = self.tmp / "nosid.jsonl"
        _write_jsonl(m, [{"i": 1, "img_L": "img/a.jpg", "world": "home"}])
        with self.assertRaises(ManifestError):
            load_manifest(m)

    def test_stratified_sample_is_deterministic_and_even(self):
        rows = []
        for world in ("home", "water"):
            for i in range(20):
                rows.append(type("R", (), {
                    "world": world, "t": float(i * 2), "frame_i": i,
                    "sample_id": f"{world}/{i}",
                })())
        a = stratified_even_sample(rows, per_world=3, min_gap_s=5.0)
        b = stratified_even_sample(rows, per_world=3, min_gap_s=5.0)
        self.assertEqual([r.sample_id for r in a], [r.sample_id for r in b])
        self.assertEqual(summarize_worlds(a), {"home": 3, "water": 3})


class PathResolutionTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp(prefix="ann_path_"));
        (self.tmp / "sub").mkdir()
        Image.new("RGB", (8, 8)).save(self.tmp / "sub" / "p.jpg")

    def test_absolute_path_kept(self):
        m = self.tmp / "m.jsonl"
        abs_img = str((self.tmp / "sub" / "p.jpg").resolve())
        _write_jsonl(m, [{"sample_id": "s", "image_path": abs_img}])
        recs, _ = load_manifest(m)
        self.assertTrue(recs[0].image_path.is_absolute())
        self.assertEqual(recs[0].image_path.resolve(), Path(abs_img).resolve())

    def test_relative_to_manifest_dir(self):
        m = self.tmp / "m.jsonl"
        _write_jsonl(m, [{"sample_id": "s", "image_path": "sub/p.jpg"}])
        recs, _ = load_manifest(m)
        self.assertTrue(recs[0].image_path.exists())

    def test_missing_image_reported_not_guessed(self):
        m = self.tmp / "m.jsonl"
        _write_jsonl(m, [{"sample_id": "s", "image_path": "nope/missing.jpg"}])
        recs, _ = load_manifest(m)
        self.assertFalse(recs[0].image_path.exists())
        from annotate_regions.manifest import check_images_exist
        bad = check_images_exist(recs)
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0][0], "s")


class PolygonValidationTest(unittest.TestCase):
    def test_area(self):
        sq = ((0, 0), (10, 0), (10, 10), (0, 10))
        self.assertAlmostEqual(polygon_area(sq), 100.0)

    def test_valid_polygon(self):
        p = Polygon("floor", ((10, 10), (100, 10), (100, 100)))
        self.assertEqual(validate_polygon(p, width=448, height=256), [])

    def test_out_of_bounds_detected(self):
        p = Polygon("floor", ((0, 0), (999, 0), (999, 999)))
        probs = validate_polygon(p, width=448, height=256)
        self.assertTrue(any("超出" in x for x in probs))

    def test_too_few_points(self):
        p = Polygon("floor", ((0, 0), (10, 10)))
        probs = validate_polygon(p, width=448, height=256)
        self.assertTrue(any("顶点数" in x for x in probs))

    def test_tiny_area_rejected(self):
        p = Polygon("floor", ((0, 0), (1, 0), (0, 1)))
        probs = validate_polygon(p, width=448, height=256)
        self.assertTrue(any("面积" in x for x in probs))

    def test_unknown_category_rejected(self):
        p = Polygon("obstacle", ((0, 0), (100, 0), (100, 100)))
        probs = validate_polygon(p, width=448, height=256)
        self.assertTrue(any("未知类别" in x for x in probs))

    def test_no_obstacle_category_by_contract(self):
        """obstacle 不是合法类别：仓库没有通行真值。"""
        self.assertNotIn("obstacle", CATEGORIES)
        self.assertIn("unknown", CATEGORIES)
        self.assertIn("ceiling", CATEGORIES)
        self.assertIn("self_body", CATEGORIES)
        self.assertIn("sky", CATEGORIES)

    def test_new_categories_preserve_existing_mask_indices(self):
        self.assertEqual({name: MASK_INDEX[name] for name in
                          ("floor", "wall", "object", "unknown")},
                         {"floor": 1, "wall": 2, "object": 3, "unknown": 4})
        self.assertEqual(MASK_INDEX["ceiling"], 5)
        self.assertEqual(MASK_INDEX["self_body"], 6)
        self.assertEqual(MASK_INDEX["sky"], 7)

    def test_unknown_has_nonzero_mask_index(self):
        """unknown 不能是 0，否则与"未标注"混成一类。"""
        self.assertNotEqual(MASK_INDEX["unknown"], 0)
        for c in CATEGORIES:
            self.assertGreater(MASK_INDEX[c], 0)

    def test_nan_rejected(self):
        with self.assertRaises(SchemaError):
            Polygon.from_dict({"category": "floor",
                               "points": [[0, 0], [float("nan"), 1], [1, 1]]})

    def test_object_attributes_roundtrip_and_scope(self):
        poly = Polygon.from_dict({"category": "object", "points": [[0, 0], [10, 0], [10, 10]],
                                  "attributes": ["interactive", "noncollidable"]})
        self.assertEqual(poly.attributes, OBJECT_ATTRIBUTES)
        self.assertEqual(Polygon.from_dict(poly.to_dict()).attributes, OBJECT_ATTRIBUTES)
        with self.assertRaises(SchemaError):
            Polygon.from_dict({"category": "wall", "points": [[0, 0], [10, 0], [10, 10]],
                               "attributes": ["interactive"]})

    def test_unmarked_object_attributes_remain_unknown(self):
        masks = {name: np.zeros((8, 8), dtype=np.uint8)
                 for name in OBJECT_ATTRIBUTES}
        got = export_mod.mask_to_patch_attributes(masks, grid_h=2, grid_w=2)
        self.assertTrue((got == -1).all())


class RoundTripTest(unittest.TestCase):
    def test_annotation_roundtrip(self):
        a = SampleAnnotation(sample_id="s1", world="home", session_id="sess",
                             frame_i=3, t=1.25, image_path="/x/y.jpg",
                             status="done",
                             polygons=[Polygon("floor", ((1.5, 2.5), (10, 10), (20, 30)))],
                             note="ok")
        d = a.to_dict(annotator="alice", image_size=(448, 256))
        self.assertEqual(d["schema_version"], "visible_regions_v2")
        self.assertEqual(d["annotator"], "alice")
        self.assertEqual(d["image_size"], [448, 256])
        b = SampleAnnotation.from_dict(d)
        self.assertEqual(b.sample_id, a.sample_id)
        self.assertEqual(b.status, "done")
        self.assertEqual(len(b.polygons), 1)
        self.assertEqual(b.polygons[0].category, "floor")
        self.assertAlmostEqual(b.polygons[0].points[0][0], 1.5)

    def test_json_roundtrip_through_text(self):
        a = SampleAnnotation(sample_id="s", status="skipped")
        text = json.dumps(a.to_dict(), ensure_ascii=False)
        b = SampleAnnotation.from_dict(json.loads(text))
        self.assertEqual(b.status, "skipped")
        self.assertEqual(b.polygons, [])


class SafeOutputTest(unittest.TestCase):
    """关键安全性：标注绝不写回源数据目录。"""

    def setUp(self):
        import tempfile
        self.base = Path(tempfile.mkdtemp(prefix="ann_safe_"));
        self.src = self.base / "dataset"
        self.src.mkdir()
        Image.new("RGB", (32, 16)).save(self.src / "f.jpg")
        self.manifest = self.src / "m.jsonl"
        _write_jsonl(self.manifest, [{"sample_id": "s1",
                                      "image_path": "f.jpg", "world": "w"}])
        self.before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns)
                       for p in self.src.iterdir()}

    def test_annotations_go_to_out_dir_only(self):
        out = self.base / "annotations"
        store = AnnotationStore(out, annotator="tester")
        store.load()
        store.save(SampleAnnotation(sample_id="s1", status="done",
                                    polygons=[Polygon("floor", ((1, 1), (20, 1), (20, 10)))]),
                   image_size=(32, 16))
        store.write_meta(manifest_path=str(self.manifest))
        self.assertTrue((out / "labels.jsonl").exists())
        self.assertTrue((out / "annotations.json").exists())
        after = {p.name: (p.stat().st_size, p.stat().st_mtime_ns)
                 for p in self.src.iterdir()}
        self.assertEqual(before_keys := set(after), set(self.before) | {"labels.jsonl"}
                              - {"labels.jsonl"} if False else set(self.before))
        for name, stat in self.before.items():
            self.assertEqual(after[name], stat, "源目录文件被改动了: %s" % name)

    def test_export_does_not_touch_labels(self):
        out = self.base / "annotations"
        store = AnnotationStore(out)
        store.save(SampleAnnotation(sample_id="s1", status="done",
                                    polygons=[Polygon("floor", ((1, 1), (20, 1), (20, 10)))]),
                   image_size=(32, 16))
        before = (out / "labels.jsonl").read_bytes()
        recs, _ = load_manifest(self.manifest)
        labels = store.load()
        export_mod.export_dir(labels, recs, self.base / "exported")
        after = (out / "labels.jsonl").read_bytes()
        self.assertEqual(before, after)


class IncrementalSaveTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.out = Path(tempfile.mkdtemp(prefix="ann_inc_")) / "ann"

    def test_append_and_last_write_wins(self):
        store = AnnotationStore(self.out)
        store.load()
        store.save(SampleAnnotation(sample_id="s1", status="unlabeled"));
        store.save(SampleAnnotation(sample_id="s1", status="done",
                                    polygons=[Polygon("wall", ((0, 0), (9, 0), (9, 9)))]),
                   image_size=(64, 32))
        reloaded = AnnotationStore(self.out)
        got = reloaded.load()["s1"]
        self.assertEqual(got.status, "done")
        self.assertEqual(len(got.polygons), 1)
        self.assertEqual(got.polygons[0].category, "wall")

    def test_resume_across_instances(self):
        s1 = AnnotationStore(self.out); s1.load()
        s1.save(SampleAnnotation(sample_id="a", status="done"));
        s1.save(SampleAnnotation(sample_id="b", status="skipped"));
        s2 = AnnotationStore(self.out); s2.load()
        self.assertEqual(s2.get("a").status, "done")
        self.assertEqual(s2.get("b").status, "skipped")

    def test_corrupt_line_does_not_break_load(self):
        self.out.mkdir(parents=True, exist_ok=True)
        good = json.dumps({"sample_id": "ok", "status": "done"})
        (self.out / "labels.jsonl").write_text(
            good + chr(10) + "{not json" + chr(10) + chr(10), encoding="utf-8")
        store = AnnotationStore(self.out)
        latest = store.load()
        self.assertIn("ok", latest)

    def test_compact_dedupes(self):
        store = AnnotationStore(self.out); store.load()
        for _ in range(3):
            store.save(SampleAnnotation(sample_id="x", status="done"))
        n = store.compact()
        self.assertEqual(n, 1)
        lines = [l for l in (self.out / "labels.jsonl").read_text(
            encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(lines), 1)


class SummaryTest(unittest.TestCase):
    def test_world_summary(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="ann_sum_"));
        for n in ("a", "b", "c"):
            Image.new("RGB", (8, 8)).save(tmp / (n + ".jpg"))
        m = tmp / "m.jsonl"
        _write_jsonl(m, [
            {"sample_id": "1", "world": "home", "image_path": "a.jpg"},
            {"sample_id": "2", "world": "home", "image_path": "b.jpg"},
            {"sample_id": "3", "world": "water", "image_path": "c.jpg"},
        ])
        recs, _ = load_manifest(m)
        self.assertEqual(summarize_worlds(recs), {"home": 2, "water": 1})

    def test_store_counts(self):
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="ann_cnt_"));
        out = tmp / "ann"
        for n in ("a", "b", "c"):
            Image.new("RGB", (8, 8)).save(tmp / (n + ".jpg"))
        m = tmp / "m.jsonl"
        _write_jsonl(m, [
            {"sample_id": "1", "world": "home", "image_path": "a.jpg"},
            {"sample_id": "2", "world": "home", "image_path": "b.jpg"},
            {"sample_id": "3", "world": "water", "image_path": "c.jpg"},
        ])
        recs, _ = load_manifest(m)
        store = AnnotationStore(out); store.load()
        store.save(SampleAnnotation(sample_id="1", status="done",
                                    polygons=[Polygon("floor", ((0, 0), (5, 0), (5, 5)))]))
        store.save(SampleAnnotation(sample_id="2", status="skipped"))
        c = store.counts(recs)
        self.assertEqual((c.total, c.done, c.skipped, c.unlabeled), (3, 1, 1, 1))
        self.assertEqual(c.polygons, 1)


class HitTestTest(unittest.TestCase):
    def test_point_in_polygon(self):
        from annotate_regions.gui import _point_in_polygon
        sq = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
        self.assertTrue(_point_in_polygon(5, 5, sq))
        self.assertFalse(_point_in_polygon(15, 5, sq))
        self.assertFalse(_point_in_polygon(-1, 5, sq))

    def test_point_in_concave_polygon(self):
        from annotate_regions.gui import _point_in_polygon
        # L 形：右上一个缺口必须判定为外部
        Lshape = ((0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0),
                  (4.0, 10.0), (0.0, 10.0))
        self.assertTrue(_point_in_polygon(2, 2, Lshape))
        self.assertTrue(_point_in_polygon(2, 8, Lshape))
        self.assertFalse(_point_in_polygon(8, 8, Lshape))

    def test_degenerate_polygon_never_hits(self):
        from annotate_regions.gui import _point_in_polygon
        self.assertFalse(_point_in_polygon(0, 0, ((0.0, 0.0), (1.0, 1.0))))


class GuiAttributeSelectionTest(unittest.TestCase):
    class BoolVar:
        def __init__(self, value=False):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    def _annotator(self, polygon):
        from annotate_regions.gui import RegionAnnotator
        ui = RegionAnnotator.__new__(RegionAnnotator)
        ui.polygons = [polygon]
        ui.selected = 0
        ui.attribute_vars = {name: self.BoolVar() for name in OBJECT_ATTRIBUTES}
        ui.undo = []
        ui.redo = []
        ui.pending = []
        ui.category = "object"
        ui._img = Image.new("RGB", (64, 32))
        ui.canvas_to_image = lambda x, y: (x, y)
        ui.dirty = False
        ui.render = lambda: None
        return ui

    def test_selecting_polygon_syncs_attribute_checkboxes(self):
        ui = self._annotator(Polygon("object", ((0, 0), (10, 0), (10, 10)),
                                     attributes=("interactive",)))
        ui._show_selected_attributes()
        self.assertTrue(ui.attribute_vars["interactive"].get())
        self.assertFalse(ui.attribute_vars["noncollidable"].get())

    def test_toggling_selected_polygon_attribute_updates_polygon(self):
        ui = self._annotator(Polygon("object", ((0, 0), (10, 0), (10, 10))))
        ui.attribute_vars["noncollidable"].set(True)
        ui._on_attribute_toggle("noncollidable")
        self.assertEqual(ui.polygons[0].attributes, ("noncollidable",))
        self.assertTrue(ui.dirty)
        self.assertEqual(len(ui.undo), 1)

    def test_clicking_different_polygons_refreshes_both_attributes(self):
        from types import SimpleNamespace
        ui = self._annotator(Polygon("object", ((0, 0), (10, 0), (10, 10), (0, 10)),
                                     attributes=("interactive",)))
        ui.polygons.append(Polygon("object", ((20, 0), (30, 0), (30, 10), (20, 10)),
                                   attributes=("noncollidable",)))
        ui.on_click(SimpleNamespace(x=5, y=5))
        self.assertTrue(ui.attribute_vars["interactive"].get())
        self.assertFalse(ui.attribute_vars["noncollidable"].get())
        ui.on_click(SimpleNamespace(x=25, y=5))
        self.assertFalse(ui.attribute_vars["interactive"].get())
        self.assertTrue(ui.attribute_vars["noncollidable"].get())
        self.assertFalse(ui.dirty)

    def test_new_polygon_keeps_preselected_attributes_while_adding_vertices(self):
        from types import SimpleNamespace
        ui = self._annotator(Polygon("object", ((0, 0), (10, 0), (10, 10))))
        ui.polygons = []
        ui.selected = None
        ui.attribute_vars["interactive"].set(True)
        for x, y in ((20, 0), (30, 0), (30, 10)):
            ui.on_click(SimpleNamespace(x=x, y=y))
        ui.on_close_poly()
        self.assertEqual(ui.polygons[0].attributes, ("interactive",))
        self.assertFalse(ui.attribute_vars["interactive"].get())

    def test_leaving_selection_does_not_copy_attributes_to_new_polygon(self):
        from types import SimpleNamespace
        ui = self._annotator(Polygon("object", ((0, 0), (10, 0), (10, 10)),
                                     attributes=("noncollidable",)))
        ui._show_selected_attributes()
        ui.on_click(SimpleNamespace(x=40, y=20))
        self.assertIsNone(ui.selected)
        self.assertFalse(ui.attribute_vars["noncollidable"].get())

    def test_attribute_edit_survives_save_and_undo_redo(self):
        import tempfile
        ui = self._annotator(Polygon("object", ((0, 0), (10, 0), (10, 10))))
        ui.attribute_vars["noncollidable"].set(True)
        ui._on_attribute_toggle("noncollidable")
        ui.undo_step()
        self.assertEqual(ui.polygons[0].attributes, ())
        self.assertFalse(ui.attribute_vars["noncollidable"].get())
        ui.redo_step()
        self.assertEqual(ui.polygons[0].attributes, ("noncollidable",))
        with tempfile.TemporaryDirectory() as tmp:
            store = AnnotationStore(Path(tmp))
            store.save(SampleAnnotation(sample_id="edited", polygons=ui.polygons))
            saved = AnnotationStore(Path(tmp)).load()["edited"]
        self.assertEqual(saved.polygons[0].attributes, ("noncollidable",))


class ExportTest(unittest.TestCase):
    def test_mask_and_patch(self):
        poly = Polygon("floor", ((0, 0), (223, 0), (223, 127), (0, 127)))
        m = export_mod.rasterize_mask([poly], 448, 256)
        self.assertEqual(m.shape, (256, 448))
        self.assertEqual(int((m == MASK_INDEX["floor"]).sum()), 224 * 128)
        self.assertEqual(int((m == 0).sum()), 448 * 256 - 224 * 128)
        pl = export_mod.mask_to_patch_labels(m, grid_h=8, grid_w=14)
        self.assertEqual(pl.shape, (8, 14))
        self.assertTrue((pl >= -1).all())
        self.assertEqual(int((pl == 0).sum()), 4 * 7)

    def test_exported_object_attributes_are_positive_only(self):
        poly = Polygon("object", ((0, 0), (15, 0), (15, 15), (0, 15)),
                       attributes=("interactive",))
        masks = export_mod.rasterize_attribute_masks([poly], 32, 32)
        labels = export_mod.mask_to_patch_attributes(masks, grid_h=2, grid_w=2)
        self.assertEqual(int((labels[0] == 1).sum()), 1)
        self.assertTrue((labels[0, 1, :] == -1).all())
        self.assertTrue((labels[1] == -1).all())

    def test_unlabeled_patch_is_minus_one(self):
        m = np.zeros((256, 448), np.uint8)
        pl = export_mod.mask_to_patch_labels(m, grid_h=8, grid_w=14)
        self.assertTrue((pl == -1).all())

    def test_empty_annotation_exports_using_stored_image_size(self):
        """空标注是合法的（这一帧确实什么都没标），导出不能因此静默跳过。"""
        import tempfile
        from annotate_regions.manifest import load_manifest
        tmp = Path(tempfile.mkdtemp(prefix="ann_empty_"))
        Image.new("RGB", (64, 32)).save(tmp / "a.jpg")
        m = tmp / "m.jsonl"
        _write_jsonl(m, [{"sample_id": "s1", "world": "w", "image_path": "a.jpg"}])
        recs, _ = load_manifest(m)
        store = AnnotationStore(tmp / "ann")
        store.save(SampleAnnotation(sample_id="s1", status="done", polygons=[],
                                    image_size=(64, 32)))
        summary = export_mod.export_dir(store.load(), recs, tmp / "out")
        self.assertEqual(summary["n_exported"], 1)
        self.assertEqual(summary["n_skipped"], 0)
        self.assertEqual(summary["samples"][0]["labeled_patches"], 0)
        with np.load(tmp / "out" / "patch_labels.npz") as exported:
            self.assertEqual(exported["patch_attributes"].shape, (1, 2, 8, 14))
            self.assertTrue((exported["patch_attributes"] == -1).all())
            self.assertEqual(exported["attribute_names"].tolist(),
                             ["interactive", "noncollidable"])

    def test_image_size_roundtrips(self):
        a = SampleAnnotation(sample_id="s", status="done", image_size=(448, 256))
        b = SampleAnnotation.from_dict(a.to_dict())
        self.assertEqual(b.image_size, (448, 256))

    def test_sample_id_with_slashes_produces_flat_filename(self):
        """sample_id 含 "/" 时不能在导出目录里造子目录（实测踩到过）。"""
        tmp = Path(__import__("tempfile").mkdtemp(prefix="ann_slash_"))
        Image.new("RGB", (64, 32)).save(tmp / "a.jpg")
        m = tmp / "m.jsonl"
        _write_jsonl(m, [{"sample_id": "home/sess/000759", "world": "home",
                          "image_path": "a.jpg"}])
        recs, _ = load_manifest(m)
        store = AnnotationStore(tmp / "ann")
        store.save(SampleAnnotation(sample_id="home/sess/000759", status="done",
                                    polygons=[], image_size=(64, 32)))
        summary = export_mod.export_dir(store.load(), recs, tmp / "out")
        self.assertEqual(summary["n_exported"], 1)
        name = summary["samples"][0]["mask_file"]
        self.assertNotIn("/", name)
        self.assertNotIn("\\", name)
        self.assertTrue((tmp / "out" / "masks" / name).exists())
        self.assertFalse((tmp / "out" / "masks" / "home").exists())

    def test_safe_filename_is_stable(self):
        a = export_mod.safe_filename("home/s1/000001")
        b = export_mod.safe_filename("home/s1/000001")
        self.assertEqual(a, b)
        self.assertNotEqual(a, export_mod.safe_filename("home_s1_000001"))

    def test_grid_override_is_honoured(self):
        m = np.zeros((256, 448), np.uint8)
        pl = export_mod.mask_to_patch_labels(m, grid_h=16, grid_w=28)
        self.assertEqual(pl.shape, (16, 28))




class XAnyRoundTripTest(unittest.TestCase):
    """X-AnyLabeling 双向转换：身份、属性、缺失语义、删除语义。"""

    def setUp(self):
        import tempfile
        from annotate_regions import xany
        from annotate_regions.manifest import SampleRecord
        self.xany = xany
        self.SampleRecord = SampleRecord
        self.tmp = Path(tempfile.mkdtemp(prefix="ann_xany_"))
        self.src = self.tmp / "src"
        self.src.mkdir()
        self.recs = []
        # 两个会话用同一个 frame_i，制造同名帧
        for sid, world, sess in (("w/S1/000759", "w", "S1"),
                                 ("w/S2/000759", "w", "S2")):
            p = self.src / (sid.replace("/", "_") + ".jpg")
            Image.new("RGB", (448, 256), (20, 30, 40)).save(p)
            self.recs.append(SampleRecord(sample_id=sid, world=world, session_id=sess,
                                          frame_i=759, t=1.0, image_path=p, raw={}))

    def _labels(self):
        from annotate_regions.schema import Polygon, SampleAnnotation
        return {
            "w/S1/000759": SampleAnnotation(
                sample_id="w/S1/000759", world="w", session_id="S1", frame_i=759,
                t=1.0, image_path=str(self.recs[0].image_path), status="done",
                image_size=(448, 256),
                polygons=[
                    Polygon("floor", ((10.25, 100.5), (430.75, 110.125), (420.5, 250.0))),
                    Polygon("object", ((300.0, 120.0), (340.5, 121.0), (338.0, 160.0)),
                            attributes=("interactive",)),
                    Polygon("object", ((250.0, 130.0), (270.5, 131.0), (268.0, 170.0)),
                            attributes=("noncollidable",)),
                ]),
            "w/S2/000759": SampleAnnotation(
                sample_id="w/S2/000759", world="w", session_id="S2", frame_i=759,
                t=2.0, image_path=str(self.recs[1].image_path), status="done",
                image_size=(448, 256), polygons=[]),
        }

    def test_export_creates_official_fields(self):
        proj = self.tmp / "proj"
        meta = self.xany.export_project(self.recs, self._labels(), proj)
        self.assertEqual(meta["n_images"], 2)
        self.assertEqual(meta["n_polygons"], 3)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        names = list(side["images"])
        self.assertEqual(len(names), 2)
        self.assertEqual(len(set(names)), 2, "同名帧必须映射到不同文件名")
        doc = json.loads((proj / "images" / (Path(names[0]).stem + ".json"))
                         .read_text(encoding="utf-8"))
        for f in ("version", "flags", "checked", "shapes", "imagePath",
                  "imageData", "imageHeight", "imageWidth"):
            self.assertIn(f, doc)
        self.assertEqual(doc["imageHeight"], 256)
        self.assertEqual(doc["imageWidth"], 448)
        # imagePath 必须能被官方按 dirname(json) 解析
        self.assertEqual(str(doc["imagePath"]), names[0])

    def test_roundtrip_preserves_geometry_and_status(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        back, rep = self.xany.import_project(proj)
        self.assertEqual(len(back), 2)
        a = back["w/S1/000759"]
        self.assertEqual(len(a.polygons), 3)
        self.assertEqual(a.polygons[0].category, "floor")
        self.assertAlmostEqual(a.polygons[0].points[0][0], 10.25)
        self.assertAlmostEqual(a.polygons[0].points[1][1], 110.125)
        # done + 空 polygon 不能退化
        self.assertEqual(back["w/S2/000759"].status, "done")
        self.assertEqual(back["w/S2/000759"].polygons, [])

    def test_attributes_only_yes_counts(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        back, _ = self.xany.import_project(proj)
        objs = [p for p in back["w/S1/000759"].polygons if p.category == "object"]
        self.assertEqual(len(objs), 2)
        self.assertEqual(sorted(objs[0].attributes + objs[1].attributes),
                         ["interactive", "noncollidable"])

    def test_unknown_value_is_not_negative_label(self):
        """属性写 unknown 只表示未确认，不能变成"不可交互/有碰撞"的负例。"""
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        jp = proj / "images" / (Path(name).stem + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        for s in d["shapes"]:
            if s["label"] == "object":
                s["attributes"]["noncollidable"] = "unknown"
        jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        back, _ = self.xany.import_project(proj)
        objs = [p for p in back["w/S1/000759"].polygons if p.category == "object"]
        self.assertTrue(all("noncollidable" not in p.attributes for p in objs))

    def test_checked_tristate(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        for name in side["images"]:
            jp = proj / "images" / (Path(name).stem + ".json")
            d = json.loads(jp.read_text(encoding="utf-8"))
            d["checked"] = "failed"
            jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        back, rep = self.xany.import_project(proj)
        self.assertEqual(back["w/S1/000759"].status, "skipped")
        self.assertEqual(back["w/S2/000759"].status, "skipped")
        self.assertEqual(rep.n_skipped, 2)

    def test_deleted_polygons_disappear(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        jp = proj / "images" / (Path(name).stem + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        d["shapes"] = []
        d["checked"] = True
        jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        back, _ = self.xany.import_project(proj)
        self.assertEqual(back["w/S1/000759"].polygons, [])
        self.assertEqual(back["w/S1/000759"].status, "done")

    def test_refuses_to_overwrite_existing_labels(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        with self.assertRaises(self.xany.XAnyError):
            self.xany.export_project(self.recs, self._labels(), proj)

    def test_unknown_category_rejected(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        jp = proj / "images" / (Path(name).stem + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        d["shapes"].append({"label": "obstacle", "points": [[1, 1], [9, 1], [9, 9]],
                            "shape_type": "polygon", "attributes": {}})
        jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(self.xany.XAnyError):
            self.xany.import_project(proj)

    def test_attribute_on_non_object_rejected(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        jp = proj / "images" / (Path(name).stem + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        d["shapes"][0]["attributes"] = {"interactive": "yes"}
        jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(self.xany.XAnyError):
            self.xany.import_project(proj)

    def test_identity_mismatch_rejected(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        jp = proj / "images" / (Path(name).stem + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        d["imagePath"] = "../images/someone_else.jpg"
        jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(self.xany.XAnyError):
            self.xany.import_project(proj)

    def test_unmapped_json_reported(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        (proj / "images" / "stray.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(self.xany.XAnyError):
            self.xany.import_project(proj)
        labels, rep = self.xany.import_project(proj, require_all=False)
        self.assertIn("stray.json", rep.unmapped_files)

    def test_missing_sidecar_is_error(self):
        empty = self.tmp / "empty"
        (empty / "images").mkdir(parents=True)
        with self.assertRaises(self.xany.XAnyError):
            self.xany.import_project(empty)

    def test_sidecar_maps_back_to_original_image(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        back, _ = self.xany.import_project(proj)
        self.assertEqual(Path(back["w/S1/000759"].image_path),
                         self.recs[0].image_path)
        self.assertEqual(back["w/S1/000759"].world, "w")
        self.assertEqual(back["w/S1/000759"].session_id, "S1")
        self.assertEqual(back["w/S1/000759"].frame_i, 759)

    def test_set_attributes_adds_and_clears(self):
        """对象属性可经命令行增删，且只动 attributes 字段。"""
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        targets = self.xany.list_attribute_targets(proj)
        self.assertTrue(targets)
        # 挑一个当前没有该属性的 object（第一个可能已经有 interactive）
        t0 = next(t for t in targets if "interactive" not in t["attributes"])
        rep = self.xany.set_attributes(proj, [(t0["sample_id"], t0["index"], "interactive")])
        self.assertEqual(rep["n_changed"], 1)
        after = [t for t in self.xany.list_attribute_targets(proj)
                 if t["sample_id"] == t0["sample_id"] and t["index"] == t0["index"]][0]
        self.assertEqual(after["attributes"].get("interactive"), "yes")
        # 清空 -> 回到未确认
        rep2 = self.xany.set_attributes(proj, [(t0["sample_id"], t0["index"], "")])
        after2 = [t for t in self.xany.list_attribute_targets(proj)
                  if t["sample_id"] == t0["sample_id"] and t["index"] == t0["index"]][0]
        self.assertNotIn("interactive", after2["attributes"])

    def test_set_attributes_dry_run_does_not_write(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        t0 = next(t for t in self.xany.list_attribute_targets(proj)
                  if "interactive" not in t["attributes"])
        jp = proj / "images" / (Path(t0["image"]).stem + ".json")
        before = jp.read_bytes()
        rep = self.xany.set_attributes(proj, [(t0["sample_id"], t0["index"], "interactive")],
                                       dry_run=True)
        self.assertEqual(rep["n_changed"], 1)
        self.assertEqual(jp.read_bytes(), before)

    def test_set_attributes_rejects_non_object(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        # 索引 0 是 floor
        rep = self.xany.set_attributes(proj, [("w/S1/000759", 0, "interactive")])
        self.assertEqual(rep["n_changed"], 0)
        self.assertTrue(rep["errors"])

    def test_description_channel_parses_attributes(self):
        """发行版没有属性面板，用户可在「标签描述」里写属性名。"""
        self.assertEqual(
            self.xany.parse_description_attributes("interactive, noncollidable", "object"),
            ["interactive", "noncollidable"])
        self.assertEqual(self.xany.parse_description_attributes("Interactive", "object"),
                         ["interactive"])
        self.assertEqual(self.xany.parse_description_attributes("interactive", "floor"), [])
        self.assertEqual(self.xany.parse_description_attributes("随便写的", "object"), [])
        self.assertEqual(self.xany.parse_description_attributes(None, "object"), [])

    def test_description_attributes_roundtrip_through_project(self):
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        jp = proj / "images" / (Path(name).stem + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        # 模拟用户只在「标签描述」里手写属性，attributes 保持空
        for s in d["shapes"]:
            if s["label"] == "object":
                s["attributes"] = {}
                s["description"] = "noncollidable"
        jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        back, _ = self.xany.import_project(proj)
        objs = [p for p in back["w/S1/000759"].polygons if p.category == "object"]
        self.assertTrue(objs)
        self.assertTrue(all("noncollidable" in p.attributes for p in objs))

    def test_clearing_attributes_is_not_resurrected_by_description(self):
        """导出不预填 description；用户清空 attributes 后不能再被描述"复活"。"""
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        jp = proj / "images" / (Path(name).stem + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        for s in d["shapes"]:
            if s["label"] == "object":
                s["attributes"] = {}
                s["description"] = ""
        jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        back, _ = self.xany.import_project(proj)
        objs = [p for p in back["w/S1/000759"].polygons if p.category == "object"]
        self.assertTrue(all(p.attributes == () for p in objs))
    def test_note_roundtrips_via_sidecar(self):
        """note 没有官方 JSON 位置，必须存 sidecar 并原样取回。"""
        labels = self._labels()
        labels["w/S1/000759"].note = "KEEPME"
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, labels, proj)
        back, _ = self.xany.import_project(proj)
        self.assertEqual(back["w/S1/000759"].note, "KEEPME")

    def test_missing_image_is_reported(self):
        """只查 JSON 不够：图丢了必须报出来。"""
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        (proj / "images" / name).unlink()
        with self.assertRaises(self.xany.XAnyError):
            self.xany.import_project(proj)
        _, rep = self.xany.import_project(proj, require_all=False)
        self.assertIn(name, rep.missing_image)

    def test_duplicate_sample_id_in_sidecar_rejected(self):
        """sidecar 里重复 sample_id 会静默丢帧，必须显式报错。"""
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        sp = proj / "xany_map.json"
        side = json.loads(sp.read_text(encoding="utf-8"))
        names = list(side["images"])
        side["images"][names[1]]["sample_id"] = side["images"][names[0]]["sample_id"]
        sp.write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(self.xany.XAnyError):
            self.xany.import_project(proj)
    def test_attributes_config_only_object(self):
        cfg = self.xany.attributes_config()
        self.assertEqual(set(cfg), {"object"})
        for name in ("interactive", "noncollidable"):
            self.assertIn(name, cfg["object"])
            self.assertIn("yes", cfg["object"][name])
            self.assertNotIn("no", cfg["object"][name])

    def test_unknown_option_is_first_so_panel_default_is_harmless(self):
        """官方点开属性面板会自动把 options[0] 写进 shape。

        必须是 unknown：否则"看一眼"就会变成 positive label。
        """
        cfg = self.xany.attributes_config()
        for name in ("interactive", "noncollidable"):
            self.assertEqual(cfg["object"][name][0], "unknown")
            self.assertEqual(cfg["object"][name][1], "yes")

    def test_panel_written_unknown_does_not_become_label(self):
        """模拟官方面板写回 unknown，回收后不应产生任何属性。"""
        proj = self.tmp / "proj"
        self.xany.export_project(self.recs, self._labels(), proj)
        side = json.loads((proj / "xany_map.json").read_text(encoding="utf-8"))
        name = list(side["images"])[0]
        jp = proj / "images" / (Path(name).stem + ".json")
        d = json.loads(jp.read_text(encoding="utf-8"))
        for s in d["shapes"]:
            if s["label"] == "object":
                s["attributes"] = {"interactive": "unknown",
                                   "noncollidable": "unknown"}
        jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        back, _ = self.xany.import_project(proj)
        objs = [p for p in back["w/S1/000759"].polygons if p.category == "object"]
        self.assertTrue(all(p.attributes == () for p in objs))
    def test_cli_selftest_passes(self):
        from annotate_regions.xany_selftest import run_selftest
        ok, lines = run_selftest()
        self.assertTrue(ok, chr(10).join(lines[-6:]))


if __name__ == "__main__":
    unittest.main()