# -*- coding: utf-8 -*-
"""tkinter 标注界面。

坐标契约（最容易出错的地方，单独说明）：

* 画布上显示的是**缩放后**的图像，鼠标事件给的是**画布坐标**；
* 所有落盘的多边形一律是**原图像素坐标**；
* 换算只走 canvas_to_image() / image_to_canvas() 两个函数，
  其它地方不许出现裸除法 —— 缩放/平移写错会让标注整体偏移而且很难发现。
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable

from PIL import Image, ImageTk

from .schema import (CATEGORIES, MASK_INDEX, OBJECT_ATTRIBUTES, Polygon, SampleAnnotation,
                     clamp_point, polygon_area)
from .store import AnnotationStore

CAT_COLORS = {"floor": "#33cc66", "wall": "#e64545",
              "object": "#3d8bff", "unknown": "#b0b0b0",
              "ceiling": "#d1a6ff", "self_body": "#ffb347",
              "sky": "#48c9d8"}

HELP_TEXT = (
    "左键 加点  右键/回车 闭合多边形\n"
    "1-7 切类别: floor/wall/object/unknown/ceiling/self_body/sky\n"
    "点选 object 多边形可查看/编辑属性；未选中时属性用于下一个 object\n"
    "属性：已确认可交互 / 实测无碰撞（未验证就留空）\n"
    "D 完成并保存    S 跳过本帧    U 撤销上一步\n"
    "Ctrl+Z 撤销   Ctrl+Y 重做   Del 删除选中多边形\n"
    "A/Left 上一帧  F/Right 下一帧\n"
    "滚轮 缩放  中键拖动 平移   R 适配窗口"
)


def _point_in_polygon(px: float, py: float, points) -> bool:
    """射线法判断点是否在多边形内（凸凹都适用，不需要额外依赖）。"""
    n = len(points)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = points[i]
        xj, yj = points[j]
        if ((yi > py) != (yj > py)):
            denom = (yj - yi)
            if denom != 0:
                x_cross = (xj - xi) * (py - yi) / denom + xi
                if px < x_cross:
                    inside = not inside
        j = i
    return inside


class RegionAnnotator:
    def __init__(self, root: tk.Tk, records, store: AnnotationStore,
                 *, title: str = "可见区域标注") -> None:
        self.root = root
        self.records = list(records)
        self.store = store
        self.index = 0
        self.zoom = 1.0
        self.offset = [0.0, 0.0]
        self.polygons: list[Polygon] = []
        self.undo: list[list[Polygon]] = []
        self.redo: list[list[Polygon]] = []
        self.pending: list[tuple[float, float]] = []
        self.category = CATEGORIES[0]
        self.selected: int | None = None
        self.dirty = False
        self._img = None
        self._tkimg = None
        self._pan = None
        self._built = False
        self._fitted_once = False
        root.title(title)
        self._build()
        self.store.load()
        self.goto(0)

    # ---------- 界面 ----------
    def _build(self) -> None:
        bar = tk.Frame(self.root)
        bar.pack(side=tk.TOP, fill=tk.X)
        self.lbl_ctx = tk.Label(bar, anchor="w", font=("Consolas", 10))
        self.lbl_ctx.pack(side=tk.LEFT, padx=6)
        self.lbl_state = tk.Label(bar, anchor="e", font=("Consolas", 10))
        self.lbl_state.pack(side=tk.RIGHT, padx=6)

        catbar = tk.Frame(self.root)
        catbar.pack(side=tk.TOP, fill=tk.X)
        tk.Label(catbar, text="类别:").pack(side=tk.LEFT, padx=(6, 2))
        self.cat_buttons = {}
        for i, name in enumerate(CATEGORIES):
            b = tk.Button(catbar, text="%d %s" % (i + 1, name),
                          command=lambda n=name: self.set_category(n))
            b.pack(side=tk.LEFT, padx=2)
            self.cat_buttons[name] = b

        attrbar = tk.Frame(self.root)
        attrbar.pack(side=tk.TOP, fill=tk.X)
        tk.Label(attrbar, text="object 属性:").pack(side=tk.LEFT, padx=(6, 2))
        self.attribute_vars = {name: tk.BooleanVar(value=False)
                               for name in OBJECT_ATTRIBUTES}
        self.attribute_buttons = {}
        attr_labels = {"interactive": "已确认可交互",
                       "noncollidable": "实测无碰撞"}
        for name in OBJECT_ATTRIBUTES:
            b = tk.Checkbutton(attrbar, text=attr_labels[name],
                               variable=self.attribute_vars[name],
                               command=lambda n=name: self._on_attribute_toggle(n))
            b.pack(side=tk.LEFT, padx=4)
            self.attribute_buttons[name] = b

        self.canvas = tk.Canvas(self.root, bg="#101010",
                                width=900, height=560, highlightthickness=0)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        bottom = tk.Frame(self.root)
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Label(bottom, text=HELP_TEXT, justify=tk.LEFT,
                 font=("Consolas", 9), fg="#444").pack(side=tk.LEFT, padx=6)
        tk.Button(bottom, text="保存并下一帧 (D)", command=self.finish_and_next).pack(side=tk.RIGHT, padx=3)
        tk.Button(bottom, text="跳过 (S)", command=self.skip).pack(side=tk.RIGHT, padx=3)
        tk.Button(bottom, text="重做 (Ctrl+Y)", command=self.redo_step).pack(side=tk.RIGHT, padx=3)
        tk.Button(bottom, text="撤销 (Ctrl+Z)", command=self.undo_step).pack(side=tk.RIGHT, padx=3)

        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Button-3>", self.on_close_poly)
        self.canvas.bind("<Button-2>", self._pan_start)
        self.canvas.bind("<B2-Motion>", self._pan_move)
        self.canvas.bind("<ButtonRelease-2>", self._pan_end)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        for key in ("1", "2", "3", "4", "5", "6", "7"):
            self.root.bind(key, lambda e, i=int(key) - 1: self.set_category(CATEGORIES[i]))
        self.root.bind("d", lambda e: self.finish_and_next())
        self.root.bind("s", lambda e: self.skip())
        self.root.bind("u", lambda e: self.undo_step())
        self.root.bind("<Control-z>", lambda e: self.undo_step())
        self.root.bind("<Control-y>", lambda e: self.redo_step())
        self.root.bind("<Return>", lambda e: self.on_close_poly(e))
        self.root.bind("<Delete>", lambda e: self.delete_selected())
        self.root.bind("<Right>", lambda e: self.goto(self.index + 1))
        self.root.bind("<Left>", lambda e: self.goto(self.index - 1))
        self.root.bind("f", lambda e: self.goto(self.index + 1))
        self.root.bind("a", lambda e: self.goto(self.index - 1))
        self.root.bind("r", lambda e: self.fit_view())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._built = True

    # ---------- 坐标换算（唯一来源）----------
    def _content_box(self):
        """图像在画布上的显示矩形 (x0, y0, x1, y1)。"""
        if not self._img:
            return (0.0, 0.0, 1.0, 1.0)
        w = self._img.width * self.zoom
        h = self._img.height * self.zoom
        return (self.offset[0], self.offset[1],
                self.offset[0] + w, self.offset[1] + h)

    def canvas_to_image(self, cx: float, cy: float):
        """画布坐标 -> 原图像素坐标。越界不夹取，交由调用方决定。"""
        if not self._img or self.zoom <= 0:
            return (0.0, 0.0)
        return ((cx - self.offset[0]) / self.zoom, (cy - self.offset[1]) / self.zoom)

    def image_to_canvas(self, ix: float, iy: float):
        """原图像素坐标 -> 画布坐标。"""
        return (ix * self.zoom + self.offset[0], iy * self.zoom + self.offset[1])

    def fit_view(self) -> None:
        if not self._img:
            return
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        # 窗口还没完成布局时 winfo_width 会返回 1，直接除会得到 0.002 这种
        # 荒谬缩放（实测踩到：图像被缩成 1px，看上去像"没显示"）。
        # 这种情况退回请求尺寸或图像原始尺寸，等 <Configure> 再真正适配。
        if cw <= 2 or ch <= 2:
            cw = max(self.canvas.winfo_reqwidth(), self._img.width)
            ch = max(self.canvas.winfo_reqheight(), self._img.height)
        self.zoom = min(cw / self._img.width, ch / self._img.height)
        self.zoom = max(self.zoom, 0.05)
        self.offset = [(cw - self._img.width * self.zoom) / 2.0,
                       (ch - self._img.height * self.zoom) / 2.0]
        self.render()

    # ---------- 导航 ----------
    def goto(self, idx: int) -> None:
        if not self.records:
            return
        idx = max(0, min(len(self.records) - 1, idx))
        if idx != self.index or self._img is None:
            self.index = idx
            self._load_current()
        self.render()

    def _load_current(self) -> None:
        rec = self.records[self.index]
        self.pending = []
        self.undo = []; self.redo = []
        self.selected = None
        self._clear_attribute_vars()
        self.dirty = False
        ann = self.store.get(rec.sample_id)
        self.polygons = list(ann.polygons) if ann else []
        self.status = ann.status if ann else "unlabeled"
        try:
            im = Image.open(rec.image_path)
            im.load()
            self._img = im.convert("RGB")
        except Exception as exc:
            self._img = None
            messagebox.showerror("无法打开图像", str(exc));
        self.fit_view()

    def _on_canvas_resize(self, event) -> None:
        """首次拿到真实画布尺寸时重新适配；之后只重绘，不打断用户缩放。"""
        if self._img is not None and not self._fitted_once:
            self._fitted_once = True
            self.fit_view()
        else:
            self.render()

    # ---------- 绘制 ----------
    def render(self) -> None:
        if not self._built:
            return
        c = self.canvas
        c.delete("all")
        if self._img is None:
            c.create_text(20, 20, anchor="nw", fill="#eee",
                          text="(没有图像)");
            self._update_labels()
            return
        w = max(1, int(self._img.width * self.zoom))
        h = max(1, int(self._img.height * self.zoom))
        self._tkimg = ImageTk.PhotoImage(self._img.resize((w, h)))
        x0, y0, _, _ = self._content_box()
        c.create_image(x0, y0, anchor="nw", image=self._tkimg)
        for i, poly in enumerate(self.polygons):
            pts = [self.image_to_canvas(x, y) for x, y in poly.points]
            flat = [v for p in pts for v in p]
            col = CAT_COLORS.get(poly.category, "#ffffff")
            width = 3 if i == self.selected else 2
            if len(flat) >= 6:
                c.create_polygon(flat, outline=col, fill="", width=width)
            for p in pts:
                c.create_oval(p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2, fill=col, outline=col)
        if self.pending:
            pts = [self.image_to_canvas(x, y) for x, y in self.pending]
            flat = [v for p in pts for v in p]
            col = CAT_COLORS.get(self.category, "#ffffff")
            if len(flat) >= 4:
                c.create_line(flat, fill=col, width=2, dash=(4, 3))
            for p in pts:
                c.create_oval(p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3, fill=col, outline="")
        self._update_labels()

    def _update_labels(self) -> None:
        rec = self.records[self.index]
        tv = "None" if rec.t is None else "%.3f" % rec.t
        self.lbl_ctx.config(text="world=%s | session=%s | sample=%s | frame_i=%d | t=%s"
                            % (rec.world or "-", rec.session_id or "-",
                               rec.sample_id, rec.frame_i, tv))
        mark = "*未保存*" if self.dirty else self.status
        self.lbl_state.config(text="%d/%d  %s  %s  polys=%d  zoom=%.2f"
                              % (self.index + 1, len(self.records), mark,
                                 self.category, len(self.polygons), self.zoom))
        for name, btn in self.cat_buttons.items():
            btn.config(relief=(tk.SUNKEN if name == self.category else tk.RAISED))
        selected_object = (self.selected is not None and
                           0 <= self.selected < len(self.polygons) and
                           self.polygons[self.selected].category == "object")
        attr_state = (tk.NORMAL if selected_object or
                      (self.selected is None and self.category == "object")
                      else tk.DISABLED)
        for btn in self.attribute_buttons.values():
            btn.config(state=attr_state)

    # ---------- 交互 ----------
    def set_category(self, name: str) -> None:
        if name in CATEGORIES:
            self.category = name
            self.selected = None
            self._clear_attribute_vars()
            self.render()

    def on_click(self, event) -> None:
        if self._img is None:
            return
        ix, iy = self.canvas_to_image(event.x, event.y)
        ix, iy = clamp_point(ix, iy, self._img.width, self._img.height)
        # 点击落在已有多边形内部时，选中它而不是继续加顶点 ——
        # 否则删除多边形这个操作永远够不着（用户没法"点一下这个框"）。
        hit = self._hit_test(ix, iy)
        if hit is not None:
            self.selected = hit
            self._show_selected_attributes()
            self.render()
            return
        # 只在退出已有多边形的编辑状态时清空，绘制中的预选属性必须保留。
        if self.selected is not None:
            self.selected = None
            self._clear_attribute_vars()
        self.pending.append((ix, iy))
        self.render()

    def _show_selected_attributes(self) -> None:
        """点选已有多边形时，把它的属性反映到界面勾选框。"""
        poly = self.polygons[self.selected]
        for name, var in self.attribute_vars.items():
            var.set(poly.category == "object" and name in poly.attributes)

    def _clear_attribute_vars(self) -> None:
        for var in self.attribute_vars.values():
            var.set(False)

    def _on_attribute_toggle(self, name: str) -> None:
        """有 object 被选中时编辑它；否则勾选值供下一个 object 使用。"""
        if (self.selected is None or not 0 <= self.selected < len(self.polygons) or
                name not in OBJECT_ATTRIBUTES):
            return
        poly = self.polygons[self.selected]
        if poly.category != "object":
            return
        attrs = set(poly.attributes)
        if self.attribute_vars[name].get():
            attrs.add(name)
        else:
            attrs.discard(name)
        updated = tuple(attr for attr in OBJECT_ATTRIBUTES if attr in attrs)
        if updated == poly.attributes:
            return
        self._snapshot()
        self.polygons[self.selected] = Polygon(
            category=poly.category, points=poly.points, attributes=updated)
        self.dirty = True
        self.render()

    def _hit_test(self, ix: float, iy: float):
        """返回命中的多边形下标（后画的优先，与绘制顺序一致）。"""
        for i in range(len(self.polygons) - 1, -1, -1):
            if _point_in_polygon(ix, iy, self.polygons[i].points):
                return i
        return None

    def on_close_poly(self, event=None) -> None:
        if len(self.pending) < 3:
            self.pending = []
            self.render()
            return
        self._snapshot()
        attributes = tuple(name for name, var in self.attribute_vars.items()
                           if var.get()) if self.category == "object" else ()
        self.polygons.append(Polygon(category=self.category,
                                     points=tuple(self.pending),
                                     attributes=attributes))
        self.selected = None
        self.pending = []
        self._clear_attribute_vars()
        self.dirty = True
        self.render()

    def _snapshot(self) -> None:
        self.undo.append(list(self.polygons))
        if len(self.undo) > 200:
            self.undo.pop(0)
        self.redo = []

    def undo_step(self) -> None:
        if self.pending:
            self.pending.pop()
            self.render()
            return
        if not self.undo:
            return
        self.redo.append(list(self.polygons))
        self.polygons = self.undo.pop()
        self.selected = None
        self._clear_attribute_vars()
        self.dirty = True
        self.render()

    def redo_step(self) -> None:
        if not self.redo:
            return
        self.undo.append(list(self.polygons))
        self.polygons = self.redo.pop()
        self.selected = None
        self._clear_attribute_vars()
        self.dirty = True
        self.render()

    def delete_selected(self) -> None:
        if self.selected is None or not (0 <= self.selected < len(self.polygons)):
            return
        self._snapshot()
        self.polygons.pop(self.selected)
        self.selected = None
        self._clear_attribute_vars()
        self.dirty = True
        self.render()

    def on_wheel(self, event) -> None:
        if self._img is None:
            return
        ix, iy = self.canvas_to_image(event.x, event.y)
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        new_zoom = max(0.05, min(20.0, self.zoom * factor))
        if abs(new_zoom - self.zoom) < 1e-9:
            return
        # 保持鼠标下的图像点不动
        self.zoom = new_zoom
        self.offset[0] = event.x - ix * self.zoom
        self.offset[1] = event.y - iy * self.zoom
        self.render()

    def _pan_start(self, event) -> None:
        self._pan = (event.x, event.y, self.offset[0], self.offset[1])

    def _pan_move(self, event) -> None:
        if not self._pan:
            return
        sx, sy, ox, oy = self._pan
        self.offset = [ox + (event.x - sx), oy + (event.y - sy)]
        self.render()

    def _pan_end(self, event) -> None:
        self._pan = None

    # ---------- 保存 ----------
    def _current_annotation(self, status: str) -> SampleAnnotation:
        rec = self.records[self.index]
        return SampleAnnotation(
            sample_id=rec.sample_id, world=rec.world, session_id=rec.session_id,
            frame_i=rec.frame_i, t=rec.t, image_path=str(rec.image_path),
            status=status, polygons=list(self.polygons));

    def save_current(self, status: str = "done") -> None:
        ann = self._current_annotation(status)
        size = (self._img.width, self._img.height) if self._img else None
        self.store.save(ann, image_size=size)
        self.status = status
        self.dirty = False

    def finish_and_next(self) -> None:
        if self._img is None:
            return
        self.save_current("done")
        self.goto(self.index + 1)

    def skip(self) -> None:
        if self._img is None:
            return
        self.save_current("skipped")
        self.goto(self.index + 1)

    def on_close(self) -> None:
        if self.dirty and self._img is not None:
            if messagebox.askyesno("未保存", "当前帧有未保存的标注，保存后退出？"):
                self.save_current("done");
        self.store.compact()
        self.root.destroy()


def run_gui(records, store: AnnotationStore) -> None:
    root = tk.Tk()
    RegionAnnotator(root, records, store)
    root.mainloop()
