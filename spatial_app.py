"""Windows editor for reference-aligned Blender white-model projects."""

from __future__ import annotations

import math
import os
import re
import threading
import tkinter as tk
from copy import deepcopy
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from tkinter import colorchooser, filedialog, messagebox, ttk
from uuid import uuid4

from PIL import Image, ImageTk

from scene_project import (
    DEFAULT_BLENDER, create_project, export_project, load_project, merge_shot, read_frame,
    save_project, split_shot, trace_anchor,
)
from space_solver import solve


FONT = "Microsoft YaHei UI"
PAGE = "#E9EEF5"
PANEL = "#FFFFFF"
TEXT = "#19263B"
MUTED = "#52637C"
ACCENT = "#284EB1"
VIEW = "#162132"
GUIDE = "#65DFE6"
POINT_NAMES = ("近左", "近右", "远右", "远左")
ENTITY_KINDS = {"person": "人物", "prop": "道具", "surface": "台面或支撑物", "wall": "墙面或遮挡物"}
ENTITY_DEFAULTS = {
    "person": ((0.46, 0.33, 1.75), "#D63842"),
    "prop": ((0.38, 0.28, 0.28), "#E1842B"),
    "surface": ((1.20, 0.80, 0.55), "#A9A9A9"),
    "wall": ((2.00, 0.20, 2.20), "#986C43"),
}
PERSON_COLORS = ("#D63842", "#3660D7", "#26A15C", "#D6BE29", "#794DB8")
POSES = {"standing": "站立", "lying": "躺卧"}
RELATION_KINDS = {
    "front": "前后 · A 在 B 前方",
    "support": "支撑 · B 支撑 A",
    "follow": "跟随 · A 跟随 B",
    "contact": "接触 · A 接触 B",
}
HANDS = {"auto": "自动选择", "left": "左手", "right": "右手"}
PROJECT_TYPES = (("白模空间工程", "*.whitebox.json"), ("JSON 工程", "*.json"))


def key_for_label(options: dict[str, str], label: str) -> str:
    return next(key for key, value in options.items() if value == label)


def number(text: str, label: str, *, positive: bool = False) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"请输入有效的{label}。") from exc
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{label}需要是{'大于零的' if positive else '有限的'}数值。")
    return value


def export_snapshot(project, output, blender, render, report):
    report("正在解算全部镜头的空间关系…")
    return export_project(project, solve(project), output, blender, render, report)


class SpatialApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.project = None
        self.project_path = None
        self.changed = False
        self.solution = None
        self.frame = 0
        self.preview_frame = None
        self.preview_after = None
        self.images: list[Image.Image] = []
        self.photos: list[ImageTk.PhotoImage] = []
        self.image_bounds = None
        self.mode = None
        self.points = []
        self.entity_id = None
        self.relation_id = None
        self.entity_choices: dict[str, str] = {}
        self.blender = Path(DEFAULT_BLENDER)
        self.exported = None
        self.job = None
        self.events = SimpleQueue()
        self.controls = []
        self.top_view = None

        self.crop_top = tk.BooleanVar(root)
        self.compare = tk.BooleanVar(root)
        self.project_title = tk.StringVar(root, "未打开工程")
        self.status = tk.StringVar(root, "打开 MP4 或已有空间工程开始。")
        self.frame_text = tk.StringVar(root, "1")
        self.frame_count = tk.StringVar(root, "/ 0")
        self.slider_value = tk.DoubleVar(root)
        self.shot_text = tk.StringVar(root)
        self.floor_size = [tk.StringVar(root) for _ in range(2)]
        self.calibration_hint = tk.StringVar(root)
        self.entity_name = tk.StringVar(root)
        self.entity_kind = tk.StringVar(root, ENTITY_KINDS["person"])
        self.pose = tk.StringVar(root, POSES["standing"])
        self.color = tk.StringVar(root)
        self.entity_size = [tk.StringVar(root) for _ in range(3)]
        self.visibility = tk.StringVar(root)
        self.position = [tk.StringVar(root, "0") for _ in range(4)]
        self.key_hint = tk.StringVar(root)
        self.rel_kind = tk.StringVar(root, RELATION_KINDS["front"])
        self.rel_a = tk.StringVar(root)
        self.rel_b = tk.StringVar(root)
        self.rel_start = tk.StringVar(root, "1")
        self.rel_end = tk.StringVar(root, "1")
        self.rel_confirmed = tk.BooleanVar(root)
        self.rel_hand = tk.StringVar(root, HANDS["auto"])
        self.solve_start = tk.StringVar(root, "1")
        self.solve_end = tk.StringVar(root, "1")

        root.title("白模视频工具 · 空间复刻")
        root.configure(background=PAGE)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._styles()
        self._build()
        self._refresh_controls()
        self._new_entity()
        self._draw_preview()
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        width, height = min(1280, screen_w - 70), min(850, screen_h - 100)
        root.geometry(f"{width}x{height}+{(screen_w - width) // 2}+{(screen_h - height) // 3}")
        root.minsize(min(width, 990), min(height, 700))

    def _styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), background=PANEL, foreground=TEXT)
        style.configure("Page.TFrame", background=PAGE)
        style.configure("Heading.TLabel", font=(FONT, 16, "bold"))
        style.configure("Section.TLabel", font=(FONT, 11, "bold"))
        style.configure("Hint.TLabel", foreground=MUTED)
        style.configure("TButton", padding=(9, 5), background="#F2F5FA", bordercolor="#CFD9E6")
        style.map("TButton", background=[("active", "#E4ECF8")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#FFFFFF", bordercolor=ACCENT)
        style.map("Accent.TButton", background=[("disabled", "#DAE2F0"), ("active", "#1C3C92")],
                  foreground=[("disabled", MUTED), ("!disabled", "#FFFFFF")])
        style.configure("TEntry", padding=(4, 4), bordercolor="#CCD6E4")
        style.configure("TCombobox", padding=(4, 4))
        style.configure("TNotebook", background=PAGE)
        style.configure("TNotebook.Tab", padding=(10, 7))
        style.configure("Treeview", rowheight=28, fieldbackground=PANEL)
        style.configure("Treeview.Heading", font=(FONT, 9, "bold"), padding=(4, 5))
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor="#E1E9F6", thickness=5)

    def _build(self) -> None:
        bar = ttk.Frame(self.root, padding=(14, 10))
        bar.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 8))
        ttk.Label(bar, text="空间复刻", style="Heading.TLabel").pack(side="left", padx=(0, 15))
        self.open_video = self._button(bar, "打开 MP4…", self._open_video, project=False)
        self.open_video.pack(side="left", padx=(0, 5))
        self.crop_check = ttk.Checkbutton(bar, text="取上半画面", variable=self.crop_top)
        self.crop_check.pack(side="left", padx=(0, 10))
        self.open_project = self._button(bar, "打开工程…", self._open_project, project=False)
        self.open_project.pack(side="left", padx=4)
        self._button(bar, "保存工程", self._save_project).pack(side="left", padx=4)
        self._button(bar, "导出交付包…", lambda: self._export(True), primary=True).pack(side="right", padx=(4, 0))
        self._button(bar, "导出 .blend…", lambda: self._export(False)).pack(side="right", padx=4)
        self.pick_blender = self._button(bar, "Blender…", self._choose_blender, project=False)
        self.pick_blender.pack(side="right", padx=4)

        workspace = ttk.Frame(self.root, style="Page.TFrame")
        workspace.grid(row=1, column=0, sticky="nsew", padx=12)
        workspace.columnconfigure(0, weight=1)
        workspace.rowconfigure(0, weight=1)
        preview = ttk.Frame(workspace, padding=(10, 8, 10, 10))
        preview.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        preview.columnconfigure(0, weight=1)
        preview.rowconfigure(1, weight=1)
        preview_header = ttk.Frame(preview)
        preview_header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(preview_header, textvariable=self.project_title, style="Section.TLabel").pack(side="left")
        self._button(preview_header, "俯视图", self._show_top_view).pack(side="right")
        self.compare_check = ttk.Checkbutton(preview_header, text="显示下半栏对照", variable=self.compare, command=self._schedule_preview)
        self.compare_check.pack(side="right", padx=10)
        self.canvas = tk.Canvas(preview, background=VIEW, highlightthickness=0, takefocus=True, width=320, height=220)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._draw_preview)
        self.canvas.bind("<Button-1>", self._canvas_click)
        self.canvas.bind("<Escape>", lambda event: self._cancel_pick())
        self.canvas.bind("<Left>", lambda event: self._set_frame(self.frame - 1))
        self.canvas.bind("<Right>", lambda event: self._set_frame(self.frame + 1))

        tabs = ttk.Notebook(workspace)
        tabs.grid(row=0, column=1, sticky="nsew")
        self.tabs = tabs
        self._build_shots(tabs)
        self._build_entities(tabs)
        self._build_relations(tabs)

        timeline = ttk.Frame(self.root, padding=(12, 9))
        timeline.grid(row=2, column=0, sticky="ew", padx=12, pady=(8, 0))
        ttk.Label(timeline, text="时间线", style="Section.TLabel").pack(side="left", padx=(0, 10))
        self._button(timeline, "◀", lambda: self._set_frame(self.frame - 1)).pack(side="left", padx=(0, 4))
        self.timeline = ttk.Scale(timeline, from_=0, to=1, variable=self.slider_value, command=self._seek_scale)
        self.timeline.pack(side="left", fill="x", expand=True, padx=5)
        self.controls.append((self.timeline, "normal"))
        self._button(timeline, "▶", lambda: self._set_frame(self.frame + 1)).pack(side="left", padx=(4, 8))
        frame_box = ttk.Spinbox(timeline, from_=1, to=1, width=6, textvariable=self.frame_text, command=self._seek_entry)
        frame_box.pack(side="left")
        frame_box.bind("<Return>", lambda event: self._seek_entry())
        self.frame_box = frame_box
        self.controls.append((frame_box, "normal"))
        ttk.Label(timeline, textvariable=self.frame_count, style="Hint.TLabel").pack(side="left", padx=(5, 9))
        self.shot_list = self._combo(timeline, self.shot_text, (), width=22)
        self.shot_list.pack(side="left")
        self.shot_list.bind("<<ComboboxSelected>>", self._seek_shot)

        footer = ttk.Frame(self.root, padding=(12, 6))
        footer.grid(row=3, column=0, sticky="ew", padx=12, pady=(8, 12))
        ttk.Label(footer, textvariable=self.status, style="Hint.TLabel").pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=75)
        self.output_button = self._button(footer, "打开输出", self._open_output, project=False)
        self.watch_button = self._button(footer, "播放对比", self._watch_comparison, project=False)
        self.root.bind("<Control-s>", self._save_hotkey)

    def _build_shots(self, tabs) -> None:
        panel = self._property_panel(tabs, "镜头与地面")
        ttk.Label(panel, text="镜头切点", style="Section.TLabel").pack(anchor="w")
        cut = ttk.Frame(panel)
        cut.pack(fill="x", pady=(7, 14))
        self._button(cut, "从当前帧切镜", partial(self._edit_shot, split_shot)).pack(side="left", padx=(0, 5))
        self._button(cut, "合并到上一镜头", partial(self._edit_shot, merge_shot)).pack(side="left")

        ttk.Separator(panel).pack(fill="x", pady=(0, 12))
        ttk.Label(panel, text="地面矩形标定", style="Section.TLabel").pack(anchor="w")
        fields = self._entries(panel, ("宽（米）", "深（米）"), self.floor_size)
        fields.pack(fill="x", pady=(8, 8))
        ttk.Label(panel, text="按近左、近右、远右、远左的顺序，选择同一地面平面的四角。", style="Hint.TLabel", wraplength=338).pack(anchor="w", pady=(0, 7))
        line = ttk.Frame(panel)
        line.pack(fill="x", pady=(0, 7))
        self._button(line, "开始四点标定", self._start_calibration, primary=True).pack(side="left", padx=(0, 5))
        self._button(line, "删除本帧标定", self._delete_calibration).pack(side="left")
        self._button(panel, "应用地面尺寸", self._apply_dimensions).pack(anchor="w", pady=(0, 8))
        ttk.Label(panel, textvariable=self.calibration_hint, style="Hint.TLabel", wraplength=338).pack(anchor="w")

    def _build_entities(self, tabs) -> None:
        panel = self._property_panel(tabs, "对象")
        self.entity_tree = self._tree(panel, (("name", "名称", 130), ("kind", "类型", 120), ("keys", "关键帧", 66)), height=4)
        self.entity_tree.bind("<<TreeviewSelect>>", self._select_entity)
        buttons = ttk.Frame(panel)
        buttons.pack(fill="x", pady=(5, 8))
        self._button(buttons, "新建对象", self._new_entity).pack(side="left")
        self._button(buttons, "删除对象", self._delete_entity).pack(side="left", padx=4)
        self._button(buttons, "保存对象", self._save_entity, primary=True).pack(side="right")

        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(0, 5))
        ttk.Label(row, text="名称").pack(side="left", padx=(0, 5))
        self._entry(row, self.entity_name, 13).pack(side="left", fill="x", expand=True)
        kind = self._combo(row, self.entity_kind, ENTITY_KINDS.values(), width=12)
        kind.pack(side="left", padx=(6, 0))
        kind.bind("<<ComboboxSelected>>", self._change_entity_kind)

        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(0, 6))
        ttk.Label(row, text="姿态").pack(side="left", padx=(0, 5))
        self._combo(row, self.pose, POSES.values(), width=6).pack(side="left")
        self.swatch = tk.Frame(row, background="#D63842", width=20, height=20)
        self.swatch.pack(side="left", padx=(12, 4))
        self._button(row, "选择颜色", self._pick_color).pack(side="left")
        ttk.Label(row, textvariable=self.color, style="Hint.TLabel").pack(side="left", padx=(4, 0))
        self._entries(panel, ("宽 X", "深 Y", "高 Z"), self.entity_size).pack(fill="x", pady=(0, 6))
        ttk.Label(panel, text="可见帧段（如 1–48, 120–200，留空为全片）", style="Hint.TLabel").pack(anchor="w")
        self._entry(panel, self.visibility).pack(fill="x", pady=(2, 8))
        ttk.Separator(panel).pack(fill="x", pady=(0, 8))
        ttk.Label(panel, text="当前位置与朝向", style="Section.TLabel").pack(anchor="w")
        self._entries(panel, ("X", "Y", "Z", "朝向°"), self.position).pack(fill="x", pady=(5, 6))
        row = ttk.Frame(panel)
        row.pack(fill="x")
        self._button(row, "画面点选", self._start_position_pick).pack(side="left")
        self._button(row, "保存 XYZ 关键帧", self._save_world_key).pack(side="left", padx=4)
        self._button(row, "删本帧", self._delete_key).pack(side="left")
        self._button(panel, "追踪本帧画面落点…", self._start_trace).pack(anchor="w", pady=(6, 0))
        ttk.Label(panel, textvariable=self.key_hint, style="Hint.TLabel", wraplength=338).pack(anchor="w", pady=(6, 0))

    def _build_relations(self, tabs) -> None:
        panel = self._property_panel(tabs, "空间关系")
        self.relations_tab = tabs.tabs()[-1]
        self.relation_tree = self._tree(panel, (("kind", "关系", 55), ("actors", "A / B", 123), ("range", "帧区间", 72), ("status", "状态", 65)), height=4)
        self.relation_tree.bind("<<TreeviewSelect>>", self._select_relation)
        buttons = ttk.Frame(panel)
        buttons.pack(fill="x", pady=(5, 9))
        self._button(buttons, "新建关系", self._new_relation).pack(side="left")
        self._button(buttons, "删除关系", self._delete_relation).pack(side="left", padx=4)
        self._button(buttons, "保存关系", self._save_relation, primary=True).pack(side="right")
        kind_choice = self._combo(panel, self.rel_kind, RELATION_KINDS.values())
        kind_choice.pack(fill="x", pady=(0, 5))
        kind_choice.bind("<<ComboboxSelected>>", self._update_hand_control)
        actors = ttk.Frame(panel)
        actors.pack(fill="x", pady=(0, 5))
        ttk.Label(actors, text="A").pack(side="left", padx=(0, 4))
        self.rel_picker_a = self._combo(actors, self.rel_a, (), width=12)
        self.rel_picker_a.pack(side="left", fill="x", expand=True)
        ttk.Label(actors, text="B").pack(side="left", padx=4)
        self.rel_picker_b = self._combo(actors, self.rel_b, (), width=12)
        self.rel_picker_b.pack(side="left", fill="x", expand=True)
        self._entries(panel, ("起始帧", "结束帧"), (self.rel_start, self.rel_end)).pack(fill="x")
        hand = ttk.Frame(panel)
        hand.pack(fill="x", pady=(6, 0))
        ttk.Label(hand, text="接触手（A）").pack(side="left", padx=(0, 6))
        self.hand_choice = self._combo(hand, self.rel_hand, HANDS.values(), width=10)
        self.hand_choice.pack(side="left")
        confirmed = ttk.Checkbutton(panel, text="已确认，参与空间解算", variable=self.rel_confirmed)
        confirmed.pack(anchor="w", pady=(6, 8))
        self.controls.append((confirmed, "normal"))

        ttk.Separator(panel).pack(fill="x", pady=(0, 8))
        ttk.Label(panel, text="区间解算", style="Section.TLabel").pack(anchor="w")
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(5, 5))
        self._entries(row, ("起始帧", "结束帧"), (self.solve_start, self.solve_end)).pack(side="left", fill="x", expand=True)
        self._button(row, "重算区间", self._solve_range).pack(side="right", padx=(6, 0))
        row = ttk.Frame(panel)
        row.pack(fill="x")
        self._button(row, "使用当前镜头区间", self._use_shot_range).pack(side="left")
        self._button(row, "复核提示", self._show_review).pack(side="left", padx=(5, 0))

    @staticmethod
    def _property_panel(tabs, title):
        container = ttk.Frame(tabs)
        tabs.add(container, text=title)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)
        viewport = tk.Canvas(container, width=386, height=430, background=PANEL, highlightthickness=0)
        viewport.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=viewport.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        viewport.configure(yscrollcommand=scrollbar.set)
        panel = ttk.Frame(viewport, padding=12)
        window = viewport.create_window(0, 0, window=panel, anchor="nw")
        panel.bind("<Configure>", lambda event: viewport.configure(scrollregion=viewport.bbox(window)))
        viewport.bind("<Configure>", lambda event: viewport.itemconfigure(window, width=event.width))

        def scroll(event):
            if str(event.widget).startswith(f"{container}.") and not isinstance(event.widget, ttk.Treeview):
                viewport.yview_scroll(-int(event.delta / 120), "units")

        tabs.winfo_toplevel().bind("<MouseWheel>", scroll, add="+")
        return panel

    def _button(self, parent, text, action, *, project=True, primary=False):
        button = ttk.Button(parent, text=text, command=action, style="Accent.TButton" if primary else "TButton")
        if project:
            self.controls.append((button, "normal"))
        return button

    def _entry(self, parent, var, width=7):
        entry = ttk.Entry(parent, textvariable=var, width=width)
        self.controls.append((entry, "normal"))
        return entry

    def _entries(self, parent, labels, variables):
        group = ttk.Frame(parent)
        for col, (label, var) in enumerate(zip(labels, variables)):
            group.columnconfigure(col, weight=1, uniform="field")
            ttk.Label(group, text=label, style="Hint.TLabel").grid(row=0, column=col, sticky="w")
            self._entry(group, var).grid(row=1, column=col, sticky="ew", padx=(0, 5))
        return group

    def _combo(self, parent, var, values, width=12):
        combo = ttk.Combobox(parent, textvariable=var, values=tuple(values), state="readonly", width=width)
        self.controls.append((combo, "readonly"))
        return combo

    @staticmethod
    def _tree(parent, columns, height):
        frame = ttk.Frame(parent)
        frame.pack(fill="x")
        tree = ttk.Treeview(frame, columns=[item[0] for item in columns], show="headings", selectmode="browse", height=height)
        for key, title, width in columns:
            tree.heading(key, text=title, anchor="w")
            tree.column(key, width=width, minwidth=40)
        bar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        tree.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        return tree

    def _refresh_controls(self) -> None:
        idle = self.job is None
        for widget, normal in self.controls:
            widget.configure(state=normal if idle and self.project else "disabled")
        for widget in (self.open_video, self.open_project, self.crop_check, self.pick_blender):
            widget.configure(state="normal" if idle else "disabled")
        comparable = idle and self.project and self.project.get("crop_top")
        self.compare_check.configure(state="normal" if comparable else "disabled")
        self._update_hand_control()

    def _update_hand_control(self, event=None) -> None:
        can_choose = self.job is None and self.project and self.rel_kind.get() == RELATION_KINDS["contact"]
        self.hand_choice.configure(state="readonly" if can_choose else "disabled")

    def _open_video(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="打开参考视频", filetypes=(("MP4 视频", "*.mp4"),))
        if path and self._allow_replacement():
            source = Path(path)
            self._work("正在读取参考视频和镜头切点…", partial(create_project, source, self.crop_top.get()), partial(self._use_project, title=source.name))

    def _open_project(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="打开空间工程", filetypes=PROJECT_TYPES)
        if path and self._allow_replacement():
            source = Path(path)
            self._work("正在读取空间工程…", partial(load_project, source), partial(self._use_project, path=source))

    def _allow_replacement(self) -> bool:
        if not self.changed:
            return True
        choice = messagebox.askyesnocancel("未保存的工程", "要先保存当前工程的修改吗？", parent=self.root)
        if choice is None:
            return False
        return not choice or self._save_project()

    def _use_project(self, project, *, path=None, title=None) -> None:
        if self.preview_after is not None:
            self.root.after_cancel(self.preview_after)
            self.preview_after = None
        self.project = project
        self.project_path = path
        self.project_name = title or (path.name if path else Path(project["source"]).name)
        self.changed = path is None
        self.solution = None
        self.exported = None
        self.output_button.pack_forget()
        self.watch_button.pack_forget()
        self.compare.set(False)
        self.crop_top.set(bool(project.get("crop_top")))
        entry_frame = project.get("entry_frame", 0)
        self.frame = min(max(0, entry_frame), project["frame_count"] - 1) if isinstance(entry_frame, int) else 0
        self.preview_frame = None
        self.images = []
        self.entity_id = self.relation_id = None
        for var, key in zip(self.floor_size, ("ground_width", "ground_depth")):
            var.set(str(project[key]))
        self.timeline.configure(to=max(1, project["frame_count"] - 1))
        self.frame_box.configure(to=project["frame_count"])
        self.frame_count.set(f"/ {project['frame_count']}")
        self._set_title()
        self._refresh_entities()
        self._refresh_relations()
        self._new_entity()
        self._new_relation()
        self._refresh_shots()
        self._set_frame(self.frame, force=True)
        self._use_shot_range()
        self._refresh_controls()
        self.status.set(f"已打开 {project['frame_count']} 帧 · {len(project['shots'])} 个镜头")

    def _set_title(self) -> None:
        if self.project:
            self.project_title.set(f"{self.project_name}{' *' if self.changed else ''}")

    def _edited(self, status: str) -> None:
        self.changed = True
        self._set_title()
        self.status.set(status)

    def _save_hotkey(self, event) -> None:
        if self.job is None:
            self._save_project()

    def _save_project(self) -> bool:
        if not self.project:
            return False
        if self.project_path is None:
            filename = filedialog.asksaveasfilename(
                parent=self.root, title="保存空间工程", defaultextension=".whitebox.json",
                filetypes=PROJECT_TYPES, initialfile=Path(self.project_name).stem + ".whitebox.json",
            )
            if not filename:
                return False
            path = Path(filename)
        else:
            path = self.project_path
        try:
            saved = {**self.project, "entry_frame": self.frame}
            save_project(saved, path)
        except Exception as exc:
            self._error("保存失败", exc)
            return False
        self.project["entry_frame"] = self.frame
        self.project_path = path
        self.project_name = path.name
        self.changed = False
        self._set_title()
        self.status.set(f"已保存 {path.name}")
        return True

    def _seek_scale(self, value) -> None:
        self._set_frame(round(float(value)))

    def _seek_entry(self) -> None:
        try:
            self._set_frame(int(self.frame_text.get()) - 1)
        except ValueError:
            self.frame_text.set(str(self.frame + 1))

    def _seek_shot(self, event=None) -> None:
        index = self.shot_list.current()
        if self.project and index >= 0:
            self._set_frame(self.project["shots"][index]["start"])
            self._use_shot_range()

    def _set_frame(self, frame: int, *, force=False) -> None:
        if not self.project:
            return
        frame = max(0, min(self.project["frame_count"] - 1, frame))
        self.frame_text.set(str(frame + 1))
        if frame == self.frame and not force:
            return
        self.frame = frame
        self.slider_value.set(frame)
        self._cancel_pick(redraw=False)
        self._update_shot_header()
        self._refresh_key_fields()
        self._schedule_preview()
        self._draw_top_view()

    def _refresh_shots(self) -> None:
        if self.project:
            labels = [f"镜头 {i}  ·  {shot['start'] + 1}–{shot['end'] + 1}" for i, shot in enumerate(self.project["shots"], 1)]
            self.shot_list.configure(values=labels)
            self._update_shot_header()

    def _shot(self):
        if self.project:
            return next((shot for shot in self.project["shots"] if shot["start"] <= self.frame <= shot["end"]), None)
        return None

    def _update_shot_header(self) -> None:
        shot = self._shot()
        if not shot:
            return
        self.shot_list.current(self.project["shots"].index(shot))
        count = len(shot["calibrations"])
        current = "当前帧已标定" if self._calibration_at_frame() else "当前帧暂无标定"
        self.calibration_hint.set(f"本镜头已有 {count} 组标定。{current}。")

    def _edit_shot(self, action) -> None:
        if not self.project:
            return
        shot = self._shot()
        old_start, old_end = shot["start"], shot["end"]
        try:
            updated = action(self.project, self.frame)
        except (ValueError, KeyError) as exc:
            self._error("无法修改镜头", exc)
            return
        if isinstance(updated, dict):
            self.project = updated
        self._refresh_shots()
        new_shot = self._shot()
        self._set_solve_range(min(old_start, new_shot["start"]), max(old_end, new_shot["end"]))
        self._draw_preview()
        self._edited("镜头已更新。可在新镜头上补充地面标定。")

    def _schedule_preview(self) -> None:
        if not self.project:
            return
        if self.preview_after is not None:
            self.root.after_cancel(self.preview_after)
        self.preview_after = self.root.after(55, self._read_preview)

    def _read_preview(self) -> None:
        self.preview_after = None
        self.preview_frame = None
        try:
            images = [read_frame(self.project, self.frame)]
            if self.compare.get() and self.project.get("crop_top"):
                images.append(read_frame(self.project, self.frame, comparison=True))
        except Exception as exc:
            self.images = []
            self.status.set(f"无法读取第 {self.frame + 1} 帧。{exc}")
        else:
            self.images = images
            self.preview_frame = self.frame
        self._draw_preview()

    def _draw_preview(self, event=None) -> None:
        self.canvas.delete("all")
        self.photos = []
        self.image_bounds = None
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if not self.images:
            self.canvas.create_text(width / 2, height / 2, text="参考画面", fill="#D7E1EF", font=(FONT, 14))
            return
        paired = len(self.images) == 2
        columns = 1
        if paired:
            first = self.images[0]
            across = min((width / 2 - 18) / first.width, (height - 30) / first.height)
            stacked = min((width - 18) / first.width, (height / 2 - 30) / first.height)
            columns = 2 if across >= stacked else 1
        cell_width = width / columns
        cell_height = height / (2 if paired and columns == 1 else 1)
        for index, photo in enumerate(self.images):
            scale = min(max(1, cell_width - 18) / photo.width, max(1, cell_height - 30) / photo.height)
            w = max(1, round(photo.width * scale))
            h = max(1, round(photo.height * scale))
            left = round(cell_width * (index % columns) + (cell_width - w) / 2)
            top = round(cell_height * (index // columns) + (cell_height - h) / 2)
            shown = ImageTk.PhotoImage(photo.resize((w, h), Image.Resampling.BILINEAR), master=self.root)
            self.photos.append(shown)
            self.canvas.create_image(left, top, image=shown, anchor="nw")
            self.canvas.create_text(left + 5, top - 4, text="参考视频" if index == 0 else "下半栏对照", anchor="sw", fill="#D9E4F5", font=(FONT, 9))
            if index == 0:
                self.image_bounds = (left, top, w, h)
        if self.preview_frame != self.frame:
            return
        self._draw_annotations()

    def _image_point(self, uv):
        x, y, width, height = self.image_bounds
        return x + width * uv[0], y + height * uv[1]

    def _draw_annotations(self) -> None:
        stored = self._calibration_at_frame()
        points = self.points if self.mode == "camera" else stored["points"] if stored else []
        pixel = [self._image_point(point) for point in points]
        if len(pixel) >= 2:
            line = pixel + [pixel[0]] if len(pixel) == 4 else pixel
            self.canvas.create_line(line, fill=GUIDE, width=2)
        for n, (x, y) in enumerate(pixel):
            self.canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill=GUIDE, outline=VIEW, width=2)
            self.canvas.create_text(x + 8, y - 8, text=POINT_NAMES[n], fill=GUIDE, anchor="sw", font=(FONT, 9, "bold"))
        entity = self._entity()
        key = self._entity_key()
        if entity and key and "uv" in key:
            x, y = self._image_point(key["uv"])
            self.canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill=entity["color"], outline="white", width=2)
            self.canvas.create_text(x + 10, y + 8, text=entity["name"], fill="white", anchor="nw", font=(FONT, 9, "bold"))

    def _canvas_click(self, event) -> None:
        self.canvas.focus_set()
        if self.job or not self.mode or not self.image_bounds or self.preview_frame != self.frame:
            return
        left, top, width, height = self.image_bounds
        uv = [(event.x - left) / width, (event.y - top) / height]
        if not all(0 <= coord <= 1 for coord in uv):
            self.status.set("请在参考视频画面内点选。")
            return
        if self.mode == "camera":
            self._add_calibration_point(uv)
        else:
            try:
                z, yaw = (number(var.get(), name) for var, name in zip(self.position[2:], ("Z", "朝向角")))
            except ValueError as exc:
                self._error("检查位置", exc)
                return
            self._cancel_pick(redraw=False)
            self._store_key({"frame": self.frame, "uv": uv, "z": z, "yaw": yaw})

    def _cancel_pick(self, *, redraw=True) -> None:
        active = self.mode is not None
        self.mode = None
        self.points = []
        self.canvas.configure(cursor="")
        if active and redraw:
            self._draw_preview()
            self.status.set("点选已取消。")

    def _dimensions(self):
        return [number(var.get(), label, positive=True) for var, label in zip(self.floor_size, ("地面宽度", "地面深度"))]

    def _apply_dimensions(self) -> None:
        try:
            width, depth = self._dimensions()
        except ValueError as exc:
            self._error("检查地面尺寸", exc)
            return
        self.project["ground_width"] = width
        self.project["ground_depth"] = depth
        self._set_solve_range(0, self.project["frame_count"] - 1)
        self._edited(f"地面尺寸已更新为 {width:g} × {depth:g} 米。")

    def _start_calibration(self) -> None:
        try:
            self._dimensions()
        except ValueError as exc:
            self._error("检查地面尺寸", exc)
            return
        self.mode = "camera"
        self.points = []
        self.canvas.configure(cursor="crosshair")
        self.canvas.focus_set()
        self._draw_preview()
        self.status.set("点选地面矩形第 1 角 · 近左。Esc 取消。")

    def _add_calibration_point(self, uv) -> None:
        self.points.append(uv)
        count = len(self.points)
        if count < 4:
            self._draw_preview()
            self.status.set(f"点选地面矩形第 {count + 1} 角 · {POINT_NAMES[count]}。")
            return
        turns = []
        for index, a in enumerate(self.points):
            b = self.points[(index + 1) % 4]
            c = self.points[(index + 2) % 4]
            turns.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        if max(turns) >= -0.00001:
            self.points = []
            self._draw_preview()
            self.status.set("四点未组成有效的地面矩形投影。请从近左重新点选。")
            return
        shot = self._shot()
        points = self.points
        try:
            width, depth = self._dimensions()
        except ValueError as exc:
            self._cancel_pick()
            self._error("检查地面尺寸", exc)
            return
        size_changed = (width, depth) != (self.project["ground_width"], self.project["ground_depth"])
        self.project["ground_width"], self.project["ground_depth"] = width, depth
        samples = [item for item in shot["calibrations"] if item["frame"] != self.frame]
        samples.append({"frame": self.frame, "points": points})
        shot["calibrations"] = sorted(samples, key=lambda item: item["frame"])
        self._cancel_pick(redraw=False)
        self._update_shot_header()
        if size_changed:
            self._set_solve_range(0, self.project["frame_count"] - 1)
        else:
            self._use_shot_range()
        self._draw_preview()
        self._edited(f"已保存第 {self.frame + 1} 帧的四点标定。")

    def _calibration_at_frame(self):
        shot = self._shot()
        return next((item for item in shot["calibrations"] if item["frame"] == self.frame), None) if shot else None

    def _delete_calibration(self) -> None:
        calibration = self._calibration_at_frame()
        if calibration is not None:
            self._shot()["calibrations"].remove(calibration)
            self._update_shot_header()
            self._use_shot_range()
            self._draw_preview()
            self._edited("当前帧的地面标定已删除。")

    def _refresh_entities(self) -> None:
        self.entity_tree.delete(*self.entity_tree.get_children())
        selected_ids = [self.entity_choices.get(var.get()) for var in (self.rel_a, self.rel_b)]
        self.entity_choices = {}
        for entity in self.project["entities"]:
            self.entity_tree.insert("", "end", iid=entity["id"], values=(entity["name"], ENTITY_KINDS[entity["kind"]], len(entity["keys"])))
            self.entity_choices[f"{entity['name']} · {entity['id']}"] = entity["id"]
        if self.entity_id and self.entity_tree.exists(self.entity_id):
            self.entity_tree.selection_set(self.entity_id)
            self.entity_tree.see(self.entity_id)
        for picker in (self.rel_picker_a, self.rel_picker_b):
            picker.configure(values=tuple(self.entity_choices))
        by_id = {entity_id: label for label, entity_id in self.entity_choices.items()}
        for entity_id, var in zip(selected_ids, (self.rel_a, self.rel_b)):
            if entity_id:
                var.set(by_id.get(entity_id, ""))

    def _entity(self):
        if not self.project:
            return None
        return next((item for item in self.project["entities"] if item["id"] == self.entity_id), None)

    def _new_entity(self) -> None:
        self._cancel_pick(redraw=False)
        self.entity_id = None
        self.entity_tree.selection_remove(self.entity_tree.selection())
        self.entity_name.set("")
        self.entity_kind.set(ENTITY_KINDS["person"])
        self.pose.set(POSES["standing"])
        self.visibility.set("")
        self._change_entity_kind()
        self._refresh_key_fields()
        self._draw_preview()

    def _change_entity_kind(self, event=None) -> None:
        if self.entity_id is None:
            kind = key_for_label(ENTITY_KINDS, self.entity_kind.get())
            size, color = ENTITY_DEFAULTS[kind]
            if kind == "person" and self.project:
                used = {item["color"].upper() for item in self.project["entities"] if item["kind"] == "person"}
                color = next((candidate for candidate in PERSON_COLORS if candidate not in used), color)
            for var, value in zip(self.entity_size, size):
                var.set(f"{value:g}")
            self._set_color(color)

    def _select_entity(self, event=None) -> None:
        selection = self.entity_tree.selection()
        if not selection or (selection[0] == self.entity_id and event is not None):
            return
        self.entity_id = selection[0]
        entity = self._entity()
        if entity is None:
            return
        self._cancel_pick(redraw=False)
        self.entity_name.set(entity["name"])
        self.entity_kind.set(ENTITY_KINDS[entity["kind"]])
        self.pose.set(POSES.get(entity.get("pose"), POSES["standing"]))
        self.visibility.set(", ".join(f"{start + 1}–{end + 1}" for start, end in entity.get("visible_ranges", [])))
        for var, value in zip(self.entity_size, entity["size"]):
            var.set(f"{value:g}")
        self._set_color(entity["color"])
        self._refresh_key_fields()
        self._draw_preview()

    def _pick_color(self) -> None:
        _, color = colorchooser.askcolor(self.color.get(), parent=self.root, title="选择对象颜色")
        if color:
            self._set_color(color.upper())

    def _set_color(self, color: str) -> None:
        self.color.set(color)
        self.swatch.configure(background=color)

    def _save_entity(self) -> None:
        name = self.entity_name.get().strip()
        if not name:
            self._error("检查对象", "请输入对象名称。")
            return
        try:
            size = [number(var.get(), label, positive=True) for var, label in zip(self.entity_size, ("对象宽度", "对象深度", "对象高度"))]
            ranges = self._parse_visibility()
        except ValueError as exc:
            self._error("检查对象参数", exc)
            return
        entity = self._entity()
        kind = key_for_label(ENTITY_KINDS, self.entity_kind.get())
        pose = key_for_label(POSES, self.pose.get())
        if entity is None:
            entity = {"id": f"obj-{uuid4().hex[:8]}", "keys": []}
            self.project["entities"].append(entity)
        if (kind, size, pose, ranges) != (entity.get("kind"), entity.get("size"), entity.get("pose"), entity.get("visible_ranges")):
            self._set_solve_range(0, self.project["frame_count"] - 1)
        entity.update(name=name, kind=kind, color=self.color.get(), size=size, pose=pose)
        if ranges is None:
            entity.pop("visible_ranges", None)
        else:
            entity["visible_ranges"] = ranges
        self.entity_id = entity["id"]
        self._refresh_entities()
        self._refresh_relations()
        self._refresh_key_fields()
        self._draw_preview()
        self._edited(f"已保存对象 {name}。")

    def _parse_visibility(self):
        text = self.visibility.get().strip()
        if not text:
            return None
        spans = []
        for item in re.split(r"[,，]", text):
            match = re.fullmatch(r"\s*(\d+)\s*(?:[-–—]\s*(\d+)\s*)?", item)
            if not match:
                raise ValueError("请输入可见帧号或帧段，例如 1–48, 120–200。")
            first = int(match[1])
            last = int(match[2] or match[1])
            if not 1 <= first <= last <= self.project["frame_count"]:
                raise ValueError(f"可见帧段需在 1 至 {self.project['frame_count']} 帧内。")
            spans.append([first - 1, last - 1])
        return sorted(spans)

    def _delete_entity(self) -> None:
        entity = self._entity()
        if entity is None:
            return
        affected = [item for item in self.project["relations"] if self.entity_id in (item["a"], item["b"])]
        if affected and not messagebox.askyesno("删除对象", f"同时删除与该对象关联的 {len(affected)} 条关系？", parent=self.root):
            return
        self.project["entities"].remove(entity)
        for item in affected:
            self.project["relations"].remove(item)
        self._new_entity()
        self._refresh_entities()
        self._refresh_relations()
        self._edited(f"已删除对象 {entity['name']}。")

    def _entity_key(self):
        entity = self._entity()
        return next((key for key in entity["keys"] if key["frame"] == self.frame), None) if entity else None

    def _refresh_key_fields(self) -> None:
        key = self._entity_key()
        if key and "position" in key:
            xyz = key["position"]
        elif key:
            xyz = ["", "", key.get("z", 0)]
        else:
            xyz = [0, 0, 0]
        for var, value in zip(self.position, (*xyz, key.get("yaw", 0) if key else 0)):
            var.set(value)
        if key and "uv" in key:
            u, v = key["uv"]
            text = f"第 {self.frame + 1} 帧已记录画面落点 ({u:.3f}, {v:.3f})。"
        elif key:
            text = f"第 {self.frame + 1} 帧已记录 XYZ 关键帧。"
        elif self.entity_id:
            text = f"第 {self.frame + 1} 帧暂无关键帧。"
        else:
            text = "先选择或保存对象，再添加位置关键帧。"
        self.key_hint.set(text)

    def _start_position_pick(self) -> None:
        if not self._entity():
            self.status.set("先选择或保存对象，再点选画面落点。")
            return
        self.mode = "entity"
        self.points = []
        self.canvas.configure(cursor="crosshair")
        self.canvas.focus_set()
        self._draw_preview()
        self.status.set("点选对象的落点。人物可选脚底或其他接地处。")

    def _save_world_key(self) -> None:
        if not self._entity():
            self.status.set("先选择或保存对象，再添加关键帧。")
            return
        try:
            values = [number(var.get(), label) for var, label in zip(self.position, ("X", "Y", "Z", "朝向角"))]
        except ValueError as exc:
            self._error("检查位置", exc)
            return
        self._cancel_pick(redraw=False)
        self._store_key({"frame": self.frame, "position": values[:3], "yaw": values[3]})

    def _store_key(self, key) -> None:
        entity = self._entity()
        if entity is None:
            return
        keys = [item for item in entity["keys"] if item["frame"] != self.frame]
        keys.append(key)
        entity["keys"] = sorted(keys, key=lambda item: item["frame"])
        self._suggest_key_span(entity, self.frame, self.frame)
        self._refresh_entities()
        self._refresh_key_fields()
        self._draw_preview()
        self._edited(f"已保存 {entity['name']} 在第 {self.frame + 1} 帧的位置。")

    def _delete_key(self) -> None:
        key = self._entity_key()
        if key is not None:
            entity = self._entity()
            entity["keys"].remove(key)
            self._suggest_key_span(entity, self.frame, self.frame)
            self._refresh_entities()
            self._refresh_key_fields()
            self._draw_preview()
            self._edited("当前对象在此帧的位置关键帧已删除。")

    def _suggest_key_span(self, entity, first, last) -> None:
        frames = [key["frame"] for key in entity["keys"]]
        start = max((frame for frame in frames if frame < first), default=0)
        end = min((frame for frame in frames if frame > last), default=self.project["frame_count"] - 1)
        self._set_solve_range(start, end)

    def _start_trace(self) -> None:
        key = self._entity_key()
        if not key or "uv" not in key:
            self.status.set("请先画面点选当前对象的落点，再追踪后续画面。")
            return
        self._work(
            "正在追踪当前镜头中的画面落点…",
            partial(trace_anchor, deepcopy(self.project), self.frame, tuple(key["uv"])),
            partial(self._trace_ready, entity_id=self.entity_id, seed=dict(key)),
        )

    def _trace_ready(self, candidates, *, entity_id, seed) -> None:
        entity = next(item for item in self.project["entities"] if item["id"] == entity_id)
        future = min((key["frame"] for key in entity["keys"] if key["frame"] > seed["frame"]), default=self.project["frame_count"])
        candidates = [key for key in candidates if key["frame"] < future]
        if not candidates:
            self.status.set("没有可添加的后续落点。可换一个画面落点或改为手动标注。")
            return
        sparse = candidates[::4]
        if candidates[-1] != sparse[-1]:
            sparse.append(candidates[-1])
        start, end = sparse[0]["frame"], sparse[-1]["frame"]
        if not messagebox.askyesno(
            "应用落点追踪", f"向第 {start + 1}–{end + 1} 帧加入 {len(sparse)} 个追踪关键帧？请逐帧核对落点。",
            parent=self.root,
        ):
            self.status.set("追踪结果已舍弃。")
            return
        entity["keys"].extend({**key, "yaw": seed.get("yaw", 0), "z": seed.get("z", 0)} for key in sparse)
        entity["keys"].sort(key=lambda key: key["frame"])
        self._suggest_key_span(entity, start, end)
        self._refresh_entities()
        self._edited(f"已添加 {len(sparse)} 个落点关键帧。")

    def _refresh_relations(self) -> None:
        self.relation_tree.delete(*self.relation_tree.get_children())
        names = {entity["id"]: entity["name"] for entity in self.project["entities"]}
        for item in self.project["relations"]:
            actors = f"{names.get(item['a'], item['a'])} / {names.get(item['b'], item['b'])}"
            values = (RELATION_KINDS[item["kind"]].split(" · ")[0], actors, f"{item['start'] + 1}–{item['end'] + 1}",
                      "已确认" if item["status"] == "confirmed" else "待确认")
            self.relation_tree.insert("", "end", iid=item["id"], values=values)
        if self.relation_id and self.relation_tree.exists(self.relation_id):
            self.relation_tree.selection_set(self.relation_id)
            self.relation_tree.see(self.relation_id)
        elif self.relation_id:
            self._new_relation()

    def _relation(self):
        if not self.project:
            return None
        return next((item for item in self.project["relations"] if item["id"] == self.relation_id), None)

    def _new_relation(self) -> None:
        self.relation_id = None
        self.relation_tree.selection_remove(self.relation_tree.selection())
        choices = list(self.entity_choices)
        self.rel_a.set(choices[0] if choices else "")
        self.rel_b.set(choices[1] if len(choices) > 1 else "")
        self.rel_kind.set(RELATION_KINDS["front"])
        self.rel_start.set(str(self.frame + 1))
        self.rel_end.set(str(self.frame + 1))
        self.rel_confirmed.set(False)
        self.rel_hand.set(HANDS["auto"])
        self._update_hand_control()

    def _select_relation(self, event=None) -> None:
        selection = self.relation_tree.selection()
        if not selection or (selection[0] == self.relation_id and event is not None):
            return
        self.relation_id = selection[0]
        relation = self._relation()
        if relation is None:
            return
        labels = {value: key for key, value in self.entity_choices.items()}
        self.rel_a.set(labels.get(relation["a"], ""))
        self.rel_b.set(labels.get(relation["b"], ""))
        self.rel_kind.set(RELATION_KINDS[relation["kind"]])
        self.rel_start.set(str(relation["start"] + 1))
        self.rel_end.set(str(relation["end"] + 1))
        self.rel_confirmed.set(relation["status"] == "confirmed")
        self.rel_hand.set(HANDS.get(relation.get("hand"), HANDS["auto"]))
        self._update_hand_control()
        self._set_solve_range(relation["start"], relation["end"])

    def _frame_range(self, first, last):
        try:
            start, end = int(first.get()) - 1, int(last.get()) - 1
        except ValueError as exc:
            raise ValueError("请输入整数帧号。") from exc
        if not 0 <= start <= end < self.project["frame_count"]:
            raise ValueError(f"帧区间需在 1 至 {self.project['frame_count']} 之间，且起始帧不能晚于结束帧。")
        return start, end

    def _save_relation(self) -> None:
        a = self.entity_choices.get(self.rel_a.get())
        b = self.entity_choices.get(self.rel_b.get())
        if not a or not b or a == b:
            self._error("检查关系", "为 A 和 B 选择两个不同的对象。")
            return
        try:
            start, end = self._frame_range(self.rel_start, self.rel_end)
        except ValueError as exc:
            self._error("检查关系帧区间", exc)
            return
        relation = self._relation()
        if relation is None:
            relation = {"id": f"rel-{uuid4().hex[:8]}"}
            self.project["relations"].append(relation)
        confirmed = self.rel_confirmed.get()
        kind = key_for_label(RELATION_KINDS, self.rel_kind.get())
        updated_start = min(start, relation.get("start", start))
        updated_end = max(end, relation.get("end", end))
        relation.update(kind=kind, a=a, b=b,
                        start=start, end=end, status="confirmed" if confirmed else "pending")
        hand = key_for_label(HANDS, self.rel_hand.get())
        if kind == "contact" and hand != "auto":
            relation["hand"] = hand
        else:
            relation.pop("hand", None)
        self.relation_id = relation["id"]
        self._set_solve_range(updated_start, updated_end)
        self._refresh_relations()
        self._edited(f"已保存第 {start + 1}–{end + 1} 帧的{'已确认' if confirmed else '待确认'}关系。")

    def _delete_relation(self) -> None:
        relation = self._relation()
        if relation is not None:
            self.project["relations"].remove(relation)
            self._new_relation()
            self._refresh_relations()
            self._set_solve_range(relation["start"], relation["end"])
            self._edited("所选空间关系已删除。")

    def _use_shot_range(self) -> None:
        shot = self._shot()
        if shot:
            self._set_solve_range(shot["start"], shot["end"])

    def _set_solve_range(self, start, end) -> None:
        self.solve_start.set(str(start + 1))
        self.solve_end.set(str(end + 1))

    def _solve_range(self) -> None:
        try:
            start, end = self._frame_range(self.solve_start, self.solve_end)
        except ValueError as exc:
            self._error("检查解算区间", exc)
            return
        self._work(f"正在解算第 {start + 1}–{end + 1} 帧…",
                   partial(solve, deepcopy(self.project), previous=self.solution, dirty=(start, end)),
                   partial(self._solution_ready, start=start, end=end))

    def _solution_ready(self, solution, *, start, end) -> None:
        first_solution = self.solution is None
        self.solution = solution
        self._draw_top_view()
        warning_count = len(solution.get("review", []))
        suffix = f" · {warning_count} 条求解提示" if warning_count else ""
        prefix = "已建立全片空间基线" if first_solution else f"已更新第 {start + 1}–{end + 1} 帧的空间解算"
        self.status.set(f"{prefix}{suffix}。")
        if self.top_view is None:
            self._show_top_view()

    def _show_review(self) -> None:
        if self.solution is None:
            self.status.set("完成解算后可查看复核提示。")
            return
        issues = self.solution.get("review", [])
        if not issues:
            self.status.set("上次解算没有记录复核提示。")
            return
        window = tk.Toplevel(self.root)
        window.title("空间复核提示")
        window.geometry("650x340")
        project = self.project
        panel = ttk.Frame(window, padding=12)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="双击一条提示，跳到相关帧。", style="Hint.TLabel").pack(anchor="w", pady=(0, 8))
        tree = self._tree(panel, (("frames", "帧区间", 102), ("issue", "提示", 497)), height=8)
        for index, item in enumerate(issues):
            start = item["frame"] + 1
            end = item.get("end_frame", item["frame"]) + 1
            interval = str(start) if start == end else f"{start}–{end}"
            tree.insert("", "end", iid=str(index), values=(interval, item["message"]))

        def seek(event):
            selection = tree.selection()
            if selection and self.project is project:
                self._seek_review(issues[int(selection[0])])

        tree.bind("<Double-1>", seek)
        window.bind("<Escape>", lambda event: window.destroy())

    def _seek_review(self, item) -> None:
        self._set_frame(item["frame"])
        relation_id = item.get("relation")
        if relation_id and self.relation_tree.exists(relation_id):
            self.tabs.select(self.relations_tab)
            self.relation_tree.selection_set(relation_id)
            self.relation_tree.see(relation_id)
            self._select_relation()

    def _show_top_view(self) -> None:
        if self.top_view is not None:
            self.top_view.lift()
            self._draw_top_view()
            return
        self.top_view = tk.Toplevel(self.root)
        self.top_view.title("空间俯视图")
        self.top_view.geometry("490x420")
        self.top_view.protocol("WM_DELETE_WINDOW", self._close_top_view)
        self.top_canvas = tk.Canvas(self.top_view, background=VIEW, highlightthickness=0)
        self.top_canvas.pack(fill="both", expand=True)
        self.top_canvas.bind("<Configure>", self._draw_top_view)
        self._draw_top_view()

    def _close_top_view(self) -> None:
        self.top_view.destroy()
        self.top_view = None

    def _draw_top_view(self, event=None) -> None:
        if self.top_view is None:
            return
        canvas = self.top_canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if not self.project or not self.solution:
            canvas.create_text(width / 2, height / 2, fill="white", text="解算一个区间后查看对象站位。", font=(FONT, 11))
            return
        canvas.create_text(12, 10, fill="white", anchor="nw", text=f"第 {self.frame + 1} 帧 · 上次解算", font=(FONT, 11))
        self._plot_positions(canvas, width, height)

    def _plot_positions(self, canvas, width, height) -> None:
        # Solver results are indexed by object ID and then frame.
        tracks = self.solution.get("entities", {})
        positions = []
        for entity in self.project["entities"]:
            track = tracks.get(entity["id"], [])
            if isinstance(track, dict):
                track = track.get("frames", [])
            if self.frame < len(track) and track[self.frame] is not None:
                sample = track[self.frame]
                if "position" in sample:
                    positions.append((entity, sample["position"][:2]))
        if not positions:
            canvas.create_text(width / 2, height / 2, fill="white", text="本帧暂无对象位置。", font=(FONT, 11))
            return
        ground_w = self.project["ground_width"]
        ground_d = self.project["ground_depth"]
        half = ground_w / 2
        min_x = min(-half, *(point[0] for _, point in positions))
        max_x = max(half, *(point[0] for _, point in positions))
        min_y = min(0, *(point[1] for _, point in positions))
        max_y = max(ground_d, *(point[1] for _, point in positions))
        scale = max(0.001, min((width - 75) / (max_x - min_x), (height - 80) / (max_y - min_y)))
        x0 = (width - (max_x - min_x) * scale) / 2
        y0 = (height + (max_y - min_y) * scale) / 2 + 8

        def xy(x, y):
            return x0 + (x - min_x) * scale, y0 - (y - min_y) * scale

        canvas.create_rectangle(*xy(-half, 0), *xy(half, ground_d), outline="#7189A8", width=2)
        for entity, point in positions:
            x, y = xy(*point)
            canvas.create_oval(x - 5, y - 5, x + 5, y + 5, fill=entity["color"], outline="white")
            canvas.create_text(x + 8, y - 6, text=entity["name"], fill="white", anchor="sw", font=(FONT, 9))

    def _choose_blender(self) -> bool:
        filename = filedialog.askopenfilename(parent=self.root, title="选择 Blender 程序", filetypes=(("Blender 程序", "*.exe"),))
        if filename:
            self.blender = Path(filename)
            self.status.set(f"Blender 程序已设为 {filename}")
            return True
        return False

    def _export(self, render: bool) -> None:
        if not self.blender.is_file() and not self._choose_blender():
            return
        output = filedialog.askdirectory(parent=self.root, title="选择导出目录")
        if output:
            job = partial(export_snapshot, deepcopy(self.project), Path(output), self.blender, render)
            self._work("正在准备导出…", job, self._exported, report=True)

    def _exported(self, path) -> None:
        self.exported = Path(path)
        self.output_button.pack(side="right")
        self.watch_button.pack_forget()
        if self.exported.suffix == ".zip":
            self.watch_button.pack(side="right", padx=(0, 6))
        self.status.set(f"已导出 {self.exported.name}。")

    def _open_output(self) -> None:
        if self.exported:
            try:
                os.startfile(self.exported.parent)
            except OSError as exc:
                self._error("无法打开输出", exc)

    def _watch_comparison(self) -> None:
        if self.exported:
            video = self.exported.with_name(f"{self.exported.stem}对比.mp4")
            try:
                os.startfile(video)
            except OSError as exc:
                self._error("无法播放对比视频", exc)

    def _work(self, message, operation, callback, *, report=False) -> None:
        if self.job:
            return
        self._cancel_pick(redraw=False)
        self.job = callback
        self._refresh_controls()
        self.status.set(message)
        self.progress.pack(side="right", padx=(8, 0))
        self.progress.start(12)
        threading.Thread(target=self._worker, args=(self.events, operation, report), daemon=False).start()
        self.root.after(60, self._poll)

    @staticmethod
    def _worker(events, operation, report) -> None:
        try:
            result = operation(lambda message: events.put(("progress", message))) if report else operation()
        except Exception as exc:
            events.put(("error", str(exc).strip() or type(exc).__name__))
        else:
            events.put(("done", result))

    def _poll(self) -> None:
        for _ in range(100):
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "progress":
                self.status.set(value)
                continue
            callback, self.job = self.job, None
            self.progress.stop()
            self.progress.pack_forget()
            self._refresh_controls()
            if kind == "done":
                callback(value)
            else:
                self._error("操作失败", value)
            return
        self.root.after(60, self._poll)

    def _error(self, title, error) -> None:
        text = str(error)
        self.status.set(text.splitlines()[0] if text else title)
        messagebox.showerror(title, text, parent=self.root)

    def _close(self) -> None:
        if self.job and not messagebox.askyesno(
            "操作仍在进行", "关闭后后台操作会继续执行。确定关闭窗口？", parent=self.root,
        ):
            return
        if self._allow_replacement():
            self.root.destroy()


def main() -> None:
    import sys

    root = tk.Tk()
    editor = SpatialApp(root)
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        root.after_idle(
            lambda: editor._work("正在读取空间工程…", partial(load_project, path), partial(editor._use_project, path=path))
        )
    root.mainloop()


if __name__ == "__main__":
    main()
