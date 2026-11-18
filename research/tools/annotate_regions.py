# -*- coding: utf-8 -*-
"""可见区域人工标注工具的 CLI。

子命令：

* gui     启动标注界面
* check   校验 manifest + 图像可解码（不改任何东西）
* stats   按 world / category 统计覆盖率
* export  把标注栅格化成 mask / patch 标签（独立可重复步骤）
* compact 压缩 labels.jsonl（每样本一条）

所有子命令都只读 manifest 与图像，只写 --out 指定的目录。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "research" / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "research" / "tools"))

from annotate_regions import export as export_mod  # noqa: E402
from annotate_regions.manifest import (check_images_exist, derive_sample_id,  # noqa: E402
                                       load_manifest, stratified_even_sample,
                                       summarize_worlds)
from annotate_regions.schema import CATEGORIES  # noqa: E402
from annotate_regions import xany  # noqa: E402
from annotate_regions.store import AnnotationStore  # noqa: E402


def _load(args):
    records, meta = load_manifest(Path(args.manifest),
                                  limit=args.limit, world=args.world)
    return records, meta


def cmd_check(args) -> int:
    records, meta = _load(args)
    print("manifest: %s" % args.manifest)
    print("root: %s" % meta.get("root"))
    print("samples: %d" % len(records))
    print("worlds: %s" % json.dumps(summarize_worlds(records), ensure_ascii=False))
    bad = check_images_exist(records)
    decode_fail = []
    if args.decode:
        from PIL import Image
        for r in records:
            if not r.image_path.exists():
                continue
            try:
                im = Image.open(r.image_path)
                im.load()
            except Exception as exc:
                decode_fail.append((r.sample_id, str(exc)));
    if bad:
        print("\n[失败] 引用的图像缺失 %d 条:" % len(bad))
        for sid, why in bad[:20]:
            print("  %s  %s" % (sid, why))
    if decode_fail:
        print("\n[失败] 图像无法解码 %d 条:" % len(decode_fail))
        for sid, why in decode_fail[:20]:
            print("  %s  %s" % (sid, why))
    if not bad and not decode_fail:
        print("\n[通过] 全部样本引用有效%s" % ("、可解码" if args.decode else ""))
    return 0 if (not bad and not decode_fail) else 1


def cmd_stats(args) -> int:
    records, _ = _load(args)
    store = AnnotationStore(Path(args.out), annotator=args.annotator)
    store.load()
    counts = store.counts(records)
    print("输出目录: %s" % args.out)
    print("样本总数: %d  已完成: %d  已跳过: %d  未标注: %d  多边形总数: %d"
          % (counts.total, counts.done, counts.skipped, counts.unlabeled, counts.polygons))
    by_world: dict[str, dict[str, int]] = {}
    by_cat = {c: 0 for c in CATEGORIES}
    for r in records:
        slot = by_world.setdefault(r.world or "(none)",
                                   {"total": 0, "done": 0, "skipped": 0,
                                    "unlabeled": 0, "polys": 0})
        slot["total"] += 1
        ann = store.get(r.sample_id)
        if ann is None or ann.status == "unlabeled":
            slot["unlabeled"] += 1
        elif ann.status == "skipped":
            slot["skipped"] += 1
        else:
            slot["done"] += 1
            slot["polys"] += len(ann.polygons)
            for p in ann.polygons:
                by_cat[p.category] = by_cat.get(p.category, 0) + 1
    print("\n%-28s %6s %6s %8s %10s %6s" % ("world", "total", "done", "skipped",
                                             "unlabeled", "polys"))
    for w, s in sorted(by_world.items()):
        print("%-28s %6d %6d %8d %10d %6d" % (w, s["total"], s["done"],
                                               s["skipped"], s["unlabeled"], s["polys"]))
    print("\n按类别多边形数: %s" % json.dumps(by_cat, ensure_ascii=False))
    if counts.total:
        print("完成率: %.1f%%" % (100.0 * counts.done / counts.total))
    return 0


def cmd_export(args) -> int:
    records, _ = _load(args)
    store = AnnotationStore(Path(args.out), annotator=args.annotator)
    labels = store.load()
    summary = export_mod.export_dir(
        labels, records, Path(args.export_dir),
        grid_h=args.grid_h, grid_w=args.grid_w,
        write_masks=not args.no_masks)
    print("导出目录: %s" % args.export_dir)
    print("网格: %dx%d  已导出: %d  跳过(未标注/无尺寸): %d"
          % (args.grid_h, args.grid_w, summary["n_exported"], summary["n_skipped"]))
    if args.grid_h == 8 and args.grid_w == 14:
        print("注意: 8x14 只是 GameScaling-0.8B-S3 @448x256 的**实测**网格；")
        print("      换模型/换分辨率必须用 --grid-h/--grid-w 重新指定。")
    return 0


def cmd_import(args) -> int:
    """把仓库现有的 policy_obs.jsonl 转成本工具的 manifest（只写 --export-manifest）。

    为什么需要这一步：policy_obs.jsonl 没有 sample_id，只有 (world, sid, i, img_L)。
    我们**不**让 loader 去猜 ID —— 猜的规则一变，上一轮的人工标注就全对不上了。
    所以 ID 由 derive_sample_id 确定性生成，并且只在显式 import 时发生。
    """
    src = Path(args.source)
    if not src.is_dir():
        print("源会话目录不存在: %s" % src)
        return 1
    rows = []
    for sess in sorted(p for p in src.iterdir() if p.is_dir()):
        obs = sess / "policy_obs.jsonl"
        if not obs.exists():
            continue
        for line in obs.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            world = str(o.get("world") or "")
            sid = str(o.get("sid") or sess.name)
            fi = int(o.get("i", -1))
            img_rel = o.get("img_L")
            if not img_rel:
                continue
            rows.append({
                "sample_id": derive_sample_id(world, sid, fi),
                "world": world,
                "session_id": sid,
                "frame_i": fi,
                "t": o.get("t"),
                "image_path": str((sess / img_rel).resolve()),
            })
    out = Path(args.export_manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))
    print("导入 %d 条样本 -> %s" % (len(rows), out))
    print("sample_id 规则: <world>/<session>/<frame_i 六位>，确定性、可重复")
    return 0


def cmd_sample(args) -> int:
    """按 world 分层、按时间均匀抽样，只写新的 manifest。"""
    records, meta = load_manifest(Path(args.manifest))
    selected = stratified_even_sample(
        records,
        per_world=args.per_world,
        min_gap_s=args.min_gap_s,
    )
    worlds = summarize_worlds(selected)
    out = Path(args.export_manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for record in selected:
            f.write(json.dumps(record.to_context(), ensure_ascii=False) + chr(10))
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    meta_path.write_text(json.dumps({
        "source_manifest": str(Path(args.manifest).resolve()),
        "method": "stratified_even_by_world",
        "per_world": args.per_world,
        "min_gap_s": args.min_gap_s,
        "sample_count": len(selected),
        "world_counts": worlds,
    }, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print("抽样 %d 条样本 -> %s" % (len(selected), out))
    print("按世界数量: %s" % json.dumps(worlds, ensure_ascii=False))
    print("抽样规则: 每世界 %d 条，时间均匀，最小间隔 %.3f 秒" % (args.per_world, args.min_gap_s))
    print("规则元数据: %s" % meta_path)
    return 0


def cmd_to_xany(args) -> int:
    """内部 labels -> X-AnyLabeling 工程（含 images/、labels/、属性配置、sidecar）。"""
    records, _ = _load(args)
    store = AnnotationStore(Path(args.out), annotator=args.annotator)
    labels = store.load()
    meta = xany.export_project(
        records, labels, Path(args.project),
        copy_images=not args.no_images,
        allow_existing=args.allow_existing)
    print("工程目录: %s" % args.project)
    print("X-AnyLabeling 版本: %s" % meta["xany_version"])
    print("样本 %d | 已标 %d (done %d / skipped %d / unlabeled %d)"
          % (meta["n_images"], meta["n_labeled"], meta["n_done"],
             meta["n_skipped"], meta["n_unlabeled"]))
    print("多边形 %d | 属性 %d" % (meta["n_polygons"], meta["n_attributes"]))
    print("按类别: %s" % json.dumps(meta["by_category"], ensure_ascii=False))
    if meta["n_errors"]:
        print("\n[错误] %d 条:" % meta["n_errors"])
        for e in meta["errors"][:20]:
            print("  " + e)
        return 1
    print("\n[通过] 工程已生成。打开方式见 Docs 的 X-AnyLabeling 接入指南")
    return 0


def cmd_from_xany(args) -> int:
    """X-AnyLabeling 工程 -> 现有 labels.jsonl（默认写新目录，不覆盖用户工作）。"""
    labels, report = xany.import_project(
        Path(args.project), require_all=not args.partial,
        skip_invalid=args.skip_invalid)
    out = Path(args.out)
    if out.exists() and (out / "labels.jsonl").exists() and not args.allow_existing:
        print("目标已有 labels.jsonl；拒绝覆盖。换新目录或加 --allow-existing。")
        print("  %s" % (out / "labels.jsonl"))
        return 1
    path = xany.write_labels_dir(labels, out, annotator=args.annotator)
    d = report.as_dict()
    print("回收 -> %s" % path)
    print("样本 %d | 已标 %d (done %d / skipped %d / unlabeled %d)"
          % (d["n_images"], d["n_labeled"], d["n_done"], d["n_skipped"], d["n_unlabeled"]))
    print("多边形 %d | 属性 %d" % (d["n_polygons"], d["n_attributes"]))
    print("按类别: %s" % json.dumps(d["by_category"], ensure_ascii=False))
    for w in d["warnings"][:20]:
        print("[警告] " + w)
    if d["unmapped_files"]:
        print("[未映射] %d 个 JSON 不在 sidecar 里:" % len(d["unmapped_files"]))
        for n in d["unmapped_files"][:10]:
            print("  " + n)
    if d["missing_json"]:
        print("[缺 JSON] %d 个 sidecar 图像没有对应 JSON:" % len(d["missing_json"]))
    if d["n_errors"]:
        for e in d["errors"][:20]:
            print("[错误] " + e)
        return 1
    return 0


def cmd_xany_selftest(args) -> int:
    """不动真实工程的往返自检：造临时样本 -> 导出 -> 改 -> 回收 -> 比对。"""
    from annotate_regions.xany_selftest import run_selftest
    ok, lines = run_selftest()
    for line in lines:
        print(line)
    return 0 if ok else 1


def cmd_xany_objects(args) -> int:
    """列出工程里所有 object shape（属性编辑的合法目标）。"""
    rows = xany.list_attribute_targets(Path(args.project))
    print("工程: %s  可编辑 object shape: %d 个" % (args.project, len(rows)))
    for r in rows:
        attrs = r["attributes"] or {}
        print("  %-52s #%-2d  %s" % (r["sample_id"], r["index"],
                                     json.dumps(attrs, ensure_ascii=False)))
    if not rows:
        print("（没有 object 多边形；属性只能加在 object 上）")
    return 0


def cmd_xany_setattr(args) -> int:
    """不开 GUI 直接改某 shape 的物品属性（官方发行版没有属性文件入口）。"""
    edits = []
    for spec in args.set:
        # 格式: "<sample_id>#<index>" 或 "<sample_id>#<index>=<attr>"
        attr = ""
        if "=" in spec:
            spec, attr = spec.split("=", 1)
        if "#" not in spec:
            print("格式错误: %r（应为 sample_id#index[=attr]）" % spec)
            return 1
        key, idx = spec.rsplit("#", 1)
        try:
            edits.append((key, int(idx), attr))
        except ValueError:
            print("索引不是整数: %r" % idx)
            return 1
    rep = xany.set_attributes(Path(args.project), edits, dry_run=args.dry_run)
    print("工程: %s%s" % (args.project, "（dry-run，未写盘）" if args.dry_run else ""))
    print("改动: %d 处，涉及 %d 个文件" % (rep["n_changed"], rep["n_files"]))
    for c in rep["changed"]:
        print("  %s #%d  %s -> %s" % (c["sample"], c["index"],
                                     json.dumps(c["before"], ensure_ascii=False),
                                     json.dumps(c["after"], ensure_ascii=False)))
    for e in rep["errors"]:
        print("[错误] " + e)
    return 1 if rep["errors"] else 0


def cmd_compact(args) -> int:
    store = AnnotationStore(Path(args.out), annotator=args.annotator)
    n = store.compact()
    print("压缩完成: %d 条样本" % n)
    return 0


def cmd_gui(args) -> int:
    records, _ = _load(args)
    if not records:
        print("manifest 里没有样本");
        return 1
    bad = check_images_exist(records)
    if bad:
        print("有 %d 条图像缺失，先跑 check：" % len(bad))
        for sid, why in bad[:5]:
            print("  %s  %s" % (sid, why))
        return 1
    store = AnnotationStore(Path(args.out), annotator=args.annotator)
    store.load()
    store.write_meta(manifest_path=args.manifest)
    from annotate_regions.gui import run_gui
    run_gui(records, store)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="annotate_regions",
        description="VRChat 录制帧可见区域人工标注（离线，只读源数据）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--manifest", required=True, help="样本 manifest (.jsonl 或 .json)")
        p.add_argument("--out", required=True, help="标注输出目录（与源数据分离）")
        p.add_argument("--annotator", default="", help="标注者名字，写进标注记录")
        p.add_argument("--limit", type=int, default=None, help="只取前 N 条（调试用）")
        p.add_argument("--world", default=None, help="只处理某个 world")

    p = sub.add_parser("gui", help="启动标注界面"); common(p)
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser("check", help="校验 manifest 与图像"); common(p)
    p.add_argument("--decode", action="store_true", help="额外验证每张图能解码");
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("stats", help="按 world/category 统计覆盖率"); common(p)
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("export", help="导出 mask 与 patch 标签"); common(p)
    p.add_argument("--export-dir", required=True, help="导出目录（独立于标注目录）")
    p.add_argument("--grid-h", type=int, default=8,
                   help="patch 网格高；默认 8 = S3@448x256 实测值")
    p.add_argument("--grid-w", type=int, default=14,
                   help="patch 网格宽；默认 14 = S3@448x256 实测值")
    p.add_argument("--no-masks", action="store_true", help="只导出 patch 标签，不写 PNG");
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("import", help="把现有 policy_obs.jsonl 转成 manifest")
    p.add_argument("--source", required=True,
                   help="含若干会话子目录的数据集根，如 .../m0_policy_448_v7trav")
    p.add_argument("--export-manifest", required=True, help="写出的 manifest 路径")
    p.set_defaults(func=cmd_import)

    p = sub.add_parser("sample", help="按 world 分层、按时间均匀抽样 manifest")
    p.add_argument("--manifest", required=True, help="完整 manifest (.jsonl 或 .json)")
    p.add_argument("--export-manifest", required=True, help="输出抽样 manifest")
    p.add_argument("--per-world", type=int, default=30, help="每个 world 抽样数量，默认 30")
    p.add_argument("--min-gap-s", type=float, default=5.0, help="同一 world 样本最小时间间隔，默认 5 秒")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("to-xany", help="内部 labels -> X-AnyLabeling 工程"); common(p)
    p.add_argument("--project", required=True, help="要生成的工程目录（不存在或为空）")
    p.add_argument("--no-images", action="store_true", help="只写 JSON，不复制图像")
    p.add_argument("--allow-existing", action="store_true",
                   help="允许写入已有 JSON 的 labels/（默认拒绝，防止覆盖人工修改）")
    p.set_defaults(func=cmd_to_xany)

    p = sub.add_parser("from-xany", help="X-AnyLabeling 工程 -> labels.jsonl");
    p.add_argument("--project", required=True, help="X-AnyLabeling 工程目录")
    p.add_argument("--out", required=True, help="回收输出目录（建议新目录）")
    p.add_argument("--annotator", default="", help="写进标注记录")
    p.add_argument("--partial", action="store_true",
                   help="允许缺 JSON / 未映射文件，只报告不中断")
    p.add_argument("--skip-invalid", action="store_true",
                   help="跳过非法多边形（面积过小/越界）并记进报告，而不是整批失败")
    p.add_argument("--allow-existing", action="store_true",
                   help="允许覆盖已有的 labels.jsonl")
    p.set_defaults(func=cmd_from_xany)

    p = sub.add_parser("xany-selftest", help="X-AnyLabeling 往返自检（不碰真实工程）")
    p.set_defaults(func=cmd_xany_selftest)

    p = sub.add_parser("xany-objects", help="列出工程里可加属性的 object shape")
    p.add_argument("--project", required=True)
    p.set_defaults(func=cmd_xany_objects)

    p = sub.add_parser("xany-setattr", help="不开 GUI 直接改物体属性")
    p.add_argument("--project", required=True)
    p.add_argument("--set", action="append", required=True,
                   help="sample_id#index=interactive|noncollidable；= 后留空表示清空")
    p.add_argument("--dry-run", action="store_true", help="只报告不写盘")
    p.set_defaults(func=cmd_xany_setattr)

    p = sub.add_parser("compact", help="压缩 labels.jsonl"); common(p)
    p.set_defaults(func=cmd_compact)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())