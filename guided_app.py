"""Guided Windows workflow for analyzing, reviewing, and exporting a white model."""

from __future__ import annotations

import os
import threading
import tkinter as tk
from copy import deepcopy
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageTk

from guided_workflow import (
    analyze_video, apply_review, place_person, prepare_screen_anchors, priority_reviews,
    restore_pending_reviews, sync_solution_reviews, visible_reviews,
)
from scene_editor_panel import KINDS, SceneEditorPanel
from scene_project import DEFAULT_BLENDER, export_project, load_project, read_frame, save_project
from space_solver import solve


FONT = "Microsoft YaHei UI"
PAGE = "#F0F3F8"
CARD = "#FFFFFF"
TEXT = "#19283D"
MUTED = "#596A82"
ACCENT = "#254BBA"
VIEW = "#192336"
TAG_COLORS = ("#69DBEF", "#FFD073")
POSE_BONES = ((0, 11), (0, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
              (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28))
INPUTS = {"自动识别": None, "整幅画面是原片": False, "上半画面是原片": True}
PROJECT_TYPES = (("白模工程", "*.whitebox.json"), ("JSON 工程", "*.json"))
REVIEW_NAMES = {"notice": "检查画面", "relation": "看人物互动", "identity": "认一认人物"}


def analyze(source: Path, crop_top: bool | None, report):
    project = analyze_video(source, crop_top, report)
    report("正在生成可编辑的空间草稿…")
    solution = solve(project)
    sync_solution_reviews(project, solution)
    return project, solution


def load_for_review(path: Path):
    project = load_project(path)
    prepare_screen_anchors(project)
    restore_pending_reviews(project)
    solution = solve(project)
    sync_solution_reviews(project, solution)
    return project, solution


def decide(project, previous, review, decision):
    interval = apply_review(project, review["id"], decision)
    if interval and decision != "defer" and review["kind"] != "notice":
        previous = solve(project, previous=previous, dirty=interval)
        sync_solution_reviews(project, previous)
    return project, previous


def export(project, output: Path, blender: Path, render: bool, report):
    report("正在汇总当前标注并生成导出版本…")
    solution = solve(project)
    sync_solution_reviews(project, solution)
    return export_project(project, solution, output, blender, render, report)


def add_person(project, previous, frame, uv, entity_id=None, *, part="shoulders"):
    interval = place_person(project, frame, uv, entity_id, part=part)
    solution = solve(project, previous=previous, dirty=interval)
    sync_solution_reviews(project, solution)
    return project, solution


def place_object(project, previous, frame, uv, kind, depth):
    from unified_scene import add_scene_object

    present = {item["id"] for item in project["entities"]}
    dirty = add_scene_object(project, frame, uv, kind, depth=depth, solution=previous)
    selected = next(item["id"] for item in project["entities"] if item["id"] not in present)
    solution = solve(project, previous=previous, dirty=dirty)
    sync_solution_reviews(project, solution)
    return project, solution, selected


def edit_object(project, previous, action, entity_id, payload):
    item = next(entity for entity in project["entities"] if entity["id"] == entity_id)
    last_frame = project["frame_count"] - 1
    dirty = (0, last_frame)
    selected = entity_id
    if action == "shape":
        item.update(payload)
        if payload["visible_ranges"] is None:
            item.pop("visible_ranges", None)
    elif action == "position":
        frame = payload["frame"]
        keys = [key for key in item["keys"] if key["frame"] != frame]
        first = max((key["frame"] for key in keys if key["frame"] < frame), default=0)
        last = min((key["frame"] for key in keys if key["frame"] > frame), default=last_frame)
        dirty = (first, last)
        item["keys"] = sorted(keys + [payload], key=lambda key: key["frame"])
    elif action == "delete":
        project["entities"].remove(item)
        removed = {rel["id"] for rel in project["relations"] if entity_id in (rel["a"], rel["b"])}
        project["relations"] = [rel for rel in project["relations"] if rel["id"] not in removed]
        project["guided_reviews"] = [review for review in project.get("guided_reviews", [])
                                     if entity_id not in (review.get("a"), review.get("b")) and review.get("relation_id") not in removed]
        selected = None
        if project.get("guided_status") is not None:
            project["guided_status"]["person_tracks"] = sum(entity["kind"] == "person" for entity in project["entities"])
    else:
        raise ValueError(f"未知的编辑操作：{action}")
    solution = solve(project, previous=previous, dirty=dirty)
    sync_solution_reviews(project, solution)
    return project, solution, selected


def edit_joint(project, previous, entity_id, frame, part, uv):
    from unified_scene import set_joint_anchor

    previous = previous or solve(project)
    dirty = set_joint_anchor(project, previous, entity_id, frame, part, uv)
    solution = solve(project, previous=previous, dirty=dirty)
    sync_solution_reviews(project, solution)
    return project, solution, entity_id


def render_frame(project, solution, frame, blender, report):
    from unified_scene import render_preview

    image = render_preview(project, solution or solve(project), frame, blender, report)
    return image[-1] if isinstance(image, tuple) else image


class GuidedApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.project = None
        self.project_path = None
        self.solution = None
        self.changed = False
        self.reviews = []
        self.review_index = 0
        self.frame = 0
        self.preview_job = None
        self.pictures = []
        self.image_refs = []
        self.source_bounds = None
        self.placing_person = None
        self.placement_entity = None
        self.placing_object = None
        self.placing_joint = None
        self.rendered_preview = None
        self.events = SimpleQueue()
        self.callback = None
        self.blender = Path(DEFAULT_BLENDER)
        self.result = None
        self.error_text = ""
        self.work_failure = "操作没有完成。请重试。"

        self.input_format = tk.StringVar(root, next(iter(INPUTS)))
        self.headline = tk.StringVar(root, "未打开视频")
        self.status = tk.StringVar(root, "选择一个 MP4，软件会自动分析。")
        self.frame_label = tk.StringVar(root, "")
        self.frame_value = tk.DoubleVar(root)
        self.compare = tk.BooleanVar(root)
        self.show_all_reviews = tk.BooleanVar(root)
        self.all_review_count = 0
        self.review_count = tk.StringVar(root)
        self.review_kind = tk.StringVar(root)
        self.question = tk.StringVar(root, "打开视频后，有疑问的画面会出现在这里。")
        self.review_frames = tk.StringVar(root)
        self.export_hint = tk.StringVar(root, "分析完成后可导出。")
        self.placement_text = tk.StringVar(root, "补一个人")

        root.title("白模视频助手")
        root.configure(background=PAGE)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.bind("<Control-s>", self._save_hotkey)
        self._configure_styles()
        self._build()
        self._show_choices(None)
        self._refresh_controls()
        self._draw()
        screen_width, screen_height = root.winfo_screenwidth(), root.winfo_screenheight()
        width, height = min(1200, screen_width - 70), min(780, screen_height - 95)
        root.geometry(f"{width}x{height}+{(screen_width - width) // 2}+{(screen_height - height) // 3}")
        root.minsize(min(940, width), min(650, height))

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), background=CARD, foreground=TEXT)
        style.configure("Page.TFrame", background=PAGE)
        style.configure("Brand.TLabel", font=(FONT, 19, "bold"))
        style.configure("Heading.TLabel", font=(FONT, 13, "bold"))
        style.configure("Question.TLabel", font=(FONT, 14, "bold"))
        style.configure("Hint.TLabel", foreground=MUTED)
        style.configure("Step.TLabel", font=(FONT, 11, "bold"), foreground=ACCENT)
        style.configure("TButton", padding=(10, 6), background="#F3F6FA", bordercolor="#D1DCEB")
        style.map("TButton", background=[("active", "#E8EEF9")])
        style.configure("Action.TButton", padding=(12, 7), background=ACCENT, foreground="white", bordercolor=ACCENT)
        style.map("Action.TButton", background=[("disabled", "#DFE7F5"), ("active", "#1C3B94")],
                  foreground=[("disabled", MUTED), ("!disabled", "white")])
        style.configure("TCombobox", padding=(5, 5))
        style.configure("Horizontal.TProgressbar", thickness=6, background=ACCENT, troughcolor="#E7EDF8")
        style.configure("TNotebook", background=PAGE)
        style.configure("TNotebook.Tab", padding=(11, 7))
        style.configure("Treeview", rowheight=25, fieldbackground=CARD)

    def _build(self) -> None:
        header = ttk.Frame(self.root, padding=(16, 10))
        header.grid(row=0, column=0, padx=14, pady=(14, 9), sticky="ew")
        ttk.Label(header, text="白模视频助手", style="Brand.TLabel").pack(side="left", padx=(0, 16))
        self.open_button = ttk.Button(header, text="打开 MP4…", style="Action.TButton", command=self._open_video)
        self.open_button.pack(side="left", padx=(0, 5))
        self.format_choice = ttk.Combobox(header, values=tuple(INPUTS), state="readonly", width=15, textvariable=self.input_format)
        self.format_choice.pack(side="left")
        self.scene_button = ttk.Button(header, text="场景布置", command=lambda: self.sidebar.select(self.scene_panel))
        self.scene_button.pack(side="right", padx=(5, 0))
        self.save_button = ttk.Button(header, text="保存工程", command=self._save)
        self.save_button.pack(side="right", padx=(5, 0))
        self.load_button = ttk.Button(header, text="打开工程…", command=self._open_project)
        self.load_button.pack(side="right")

        workspace = ttk.Frame(self.root, style="Page.TFrame")
        workspace.grid(row=1, column=0, padx=14, sticky="nsew")
        workspace.columnconfigure(0, weight=1)
        workspace.rowconfigure(0, weight=1)

        preview = ttk.Frame(workspace, padding=12)
        preview.grid(row=0, column=0, padx=(0, 9), sticky="nsew")
        preview.columnconfigure(0, weight=1)
        preview.rowconfigure(1, weight=1)
        title = ttk.Frame(preview)
        title.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(title, text="1 分析", style="Step.TLabel").pack(side="left", padx=(0, 8))
        ttk.Label(title, textvariable=self.headline, width=38, style="Hint.TLabel").pack(side="left", fill="x", expand=True)
        self.compare_button = ttk.Checkbutton(title, text="对照下半栏", variable=self.compare, command=self._schedule_preview)
        self.compare_button.pack(side="right")
        self.canvas = tk.Canvas(preview, background=VIEW, highlightthickness=0, width=320, height=245)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._draw)
        self.canvas.bind("<Button-1>", self._canvas_click)
        self.canvas.bind("<Escape>", self._cancel_placement)
        timeline = ttk.Frame(preview)
        timeline.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.previous_frame = ttk.Button(timeline, text="上一帧", command=lambda: self._set_frame(self.frame - 1))
        self.previous_frame.pack(side="left", padx=(0, 5))
        self.slider = ttk.Scale(timeline, from_=0, to=1, variable=self.frame_value, command=self._seek_slider)
        self.slider.pack(side="left", fill="x", expand=True)
        ttk.Label(timeline, textvariable=self.frame_label, width=19, anchor="e", style="Hint.TLabel").pack(side="right", padx=(4, 0))
        self.next_frame = ttk.Button(timeline, text="下一帧", command=lambda: self._set_frame(self.frame + 1))
        self.next_frame.pack(side="right", padx=(5, 0))

        placement = ttk.Frame(preview)
        placement.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(placement, textvariable=self.placement_text, style="Hint.TLabel").pack(side="left", padx=(0, 7))
        self.place_button = ttk.Button(placement, text="点胸口", command=partial(self._place_person, "shoulders"))
        self.place_button.pack(side="left")
        self.face_button = ttk.Button(placement, text="只看见脸", command=partial(self._place_person, "head"))
        self.face_button.pack(side="left", padx=(5, 0))
        self.cancel_place_button = ttk.Button(placement, text="取消点选", command=lambda: self._cancel_placement(show_status=True))

        self.sidebar = ttk.Notebook(workspace, width=356)
        self.sidebar.grid(row=0, column=1, sticky="nsew")
        review = ttk.Frame(self.sidebar, padding=16, width=350)
        self.review_panel = review
        self.sidebar.add(review, text="复核")
        review.grid_propagate(False)
        review.columnconfigure(0, weight=1)
        review.rowconfigure(6, weight=1)
        ttk.Label(review, text="2 复核", style="Step.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(review, textvariable=self.review_count, style="Hint.TLabel").grid(row=0, column=0, sticky="e")
        ttk.Label(review, textvariable=self.review_kind, style="Hint.TLabel").grid(row=1, column=0, sticky="w", pady=(12, 3))
        ttk.Label(review, textvariable=self.question, wraplength=312, style="Question.TLabel", justify="left").grid(row=2, column=0, sticky="ew")
        ttk.Label(review, textvariable=self.review_frames, style="Hint.TLabel").grid(row=3, column=0, sticky="w", pady=(9, 6))

        jump = ttk.Frame(review)
        jump.grid(row=4, column=0, sticky="w", pady=(0, 7))
        self.start_button = ttk.Button(jump, text="看开始", command=lambda: self._seek_review(False))
        self.start_button.pack(side="left")
        self.end_button = ttk.Button(jump, text="看结束", command=lambda: self._seek_review(True))
        self.end_button.pack(side="left", padx=(5, 0))
        self.review_detail_button = ttk.Button(jump, text="查看原因", command=self._show_review_detail)

        choices = ttk.Frame(review)
        choices.grid(row=5, column=0, sticky="ew")
        choices.columnconfigure((0, 1), weight=1, uniform="choices")
        self.confirm_button = ttk.Button(choices, text="确认", style="Action.TButton", command=lambda: self._answer("confirm"))
        self.confirm_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.reject_button = ttk.Button(choices, text="不对", command=lambda: self._answer("reject"))
        self.reject_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        self.defer_button = ttk.Button(choices, text="看不清，跳过", style="Action.TButton", command=lambda: self._answer("defer"))
        self.defer_button.grid(row=1, column=0, sticky="ew", padx=(0, 3), pady=(5, 0))
        self.reverse_button = ttk.Button(choices, text="前后反了", command=lambda: self._answer("reverse"))
        self.reverse_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        self.reverse_button.grid_remove()

        page = ttk.Frame(review)
        page.grid(row=7, column=0, sticky="ew", pady=(9, 0))
        self.previous_review = ttk.Button(page, text="上一项", command=lambda: self._move_review(-1))
        self.previous_review.pack(side="left")
        self.next_review = ttk.Button(page, text="下一项", command=lambda: self._move_review(1))
        self.next_review.pack(side="left", padx=(5, 0))
        self.details_button = ttk.Checkbutton(
            page, text="全部提示", variable=self.show_all_reviews, command=self._toggle_review_details,
        )
        self.details_button.pack(side="right")

        self.scene_panel = SceneEditorPanel(
            self.sidebar, on_place=self._start_object_pick, on_person=self._place_selected_person,
            on_joint=self._start_joint_pick, on_edit=self._save_object, on_preview=self._render_preview, on_seek=self._set_frame,
            on_select=self._scene_selection_changed, on_error=self.status.set,
        )
        self.sidebar.add(self.scene_panel, text="场景编辑")
        self.sidebar.bind("<<NotebookTabChanged>>", self._tab_changed)

        deliver = ttk.Frame(self.root, padding=(16, 10))
        deliver.grid(row=2, column=0, sticky="ew", padx=14, pady=(9, 0))
        ttk.Label(deliver, text="3 导出", style="Step.TLabel").pack(side="left", padx=(0, 9))
        ttk.Label(deliver, textvariable=self.export_hint, style="Hint.TLabel").pack(side="left", fill="x", expand=True)
        self.render_button = ttk.Button(deliver, text="导出交付包…", style="Action.TButton", command=lambda: self._export(True))
        self.render_button.pack(side="right", padx=(5, 0))
        self.blend_button = ttk.Button(deliver, text="导出 Blender 工程…", command=lambda: self._export(False))
        self.blend_button.pack(side="right")

        footer = ttk.Frame(self.root, padding=(16, 6))
        footer.grid(row=3, column=0, sticky="ew", padx=14, pady=(8, 14))
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status, style="Hint.TLabel").grid(row=0, column=0, sticky="ew")
        self.progress = ttk.Progressbar(footer, length=95, mode="indeterminate")
        self.progress.grid(row=0, column=1, sticky="e", padx=(6, 0))
        self.progress.grid_remove()
        self.output_button = ttk.Button(footer, text="打开输出", command=self._open_output)
        self.output_button.grid(row=0, column=2, sticky="e", padx=(6, 0))
        self.output_button.grid_remove()
        self.watch_button = ttk.Button(footer, text="播放对比", command=self._watch)
        self.watch_button.grid(row=0, column=3, sticky="e", padx=(5, 0))
        self.watch_button.grid_remove()
        self.error_button = ttk.Button(footer, text="错误详情", command=self._show_error_detail)
        self.error_button.grid(row=0, column=4, sticky="e", padx=(5, 0))
        self.error_button.grid_remove()

    def _refresh_controls(self) -> None:
        idle = self.callback is None
        project = idle and self.project is not None
        for widget in (self.open_button, self.load_button):
            widget.configure(state="normal" if idle else "disabled")
        self.format_choice.configure(state="readonly" if idle else "disabled")
        for widget in (
            self.save_button, self.scene_button, self.blend_button, self.render_button, self.slider,
            self.place_button, self.face_button, self.cancel_place_button, self.previous_frame, self.next_frame,
        ):
            widget.configure(state="normal" if project else "disabled")
        comparison = project and self.project.get("crop_top") and not self._has_blender_preview()
        self.compare_button.configure(state="normal" if comparison else "disabled")
        self.scene_panel.set_enabled(project)
        self.details_button.configure(state="normal" if project else "disabled")
        issue = self._review()
        for widget in (self.confirm_button, self.defer_button, self.start_button):
            widget.configure(state="normal" if project and issue else "disabled")
        has_second = issue and issue.get("other_frame", issue.get("end_frame", issue["frame"])) != issue["frame"]
        self.end_button.configure(state="normal" if project and has_second else "disabled")
        self.reject_button.configure(state="normal" if project and issue and issue["kind"] != "notice" else "disabled")
        self.reverse_button.configure(state="normal" if project and self._can_reverse(issue) else "disabled")
        for widget in (self.previous_review, self.next_review):
            widget.configure(state="normal" if project and len(self.reviews) > 1 else "disabled")

    def _open_video(self) -> None:
        selected = filedialog.askopenfilename(parent=self.root, title="选择参考视频", filetypes=(("MP4 视频", "*.mp4"),))
        if selected and self._allow_replacement():
            source = Path(selected)
            self._work("正在读取视频和镜头…", partial(analyze, source, INPUTS[self.input_format.get()]),
                       lambda value: self._use_project(*value), report=True,
                       failure="没能分析这个视频。可重新选择 MP4。")

    def _open_project(self) -> None:
        selected = filedialog.askopenfilename(parent=self.root, title="打开已有工程", filetypes=PROJECT_TYPES)
        if selected and self._allow_replacement():
            path = Path(selected)
            self._work("正在打开工程…", partial(load_for_review, path), lambda value: self._use_project(*value, path=path),
                       failure="没能打开工程。请检查原片是否还在原来的文件夹。")

    def _use_project(self, project, solution=None, *, path=None) -> None:
        self.project = project
        self.project_path = path
        self.solution = solution
        self.changed = path is None
        self.compare.set(False)
        self.show_all_reviews.set(False)
        self.result = None
        self.rendered_preview = None
        self.output_button.grid_remove()
        self.watch_button.grid_remove()
        self.pictures = []
        self.frame = 0
        self.sidebar.select(self.review_panel)
        self.scene_panel.set_project(project, solution, 0, reset=True)
        self.slider.configure(to=max(1, project["frame_count"] - 1))
        self._title()
        self._refresh_reviews()
        if not self.reviews:
            self._set_frame(project.get("entry_frame", 0), force=True)
        fmt = "上下栏对照" if project.get("crop_top") else "整幅原片"
        tracks = project.get("guided_status", {}).get("person_tracks")
        if tracks is None:
            self.status.set(f"已打开 {fmt} · {len(project['shots'])} 个镜头 · {project['frame_count']} 帧")
        else:
            self.status.set(f"{fmt} · {len(project['shots'])} 个镜头 · {tracks} 段人物轨迹 · {len(self.reviews)} 项待复核")

    def _title(self) -> None:
        name = Path(self.project["source"]).name
        self.headline.set(f"{name}{' *' if self.changed else ''}")

    def _allow_replacement(self) -> bool:
        if not self.changed:
            return True
        choice = messagebox.askyesnocancel("未保存工程", "先保存当前工程及复核决定吗？", parent=self.root)
        return choice is not None and (not choice or self._save())

    def _save(self) -> bool:
        if self.project is None:
            return False
        path = self.project_path
        if path is None:
            selected = filedialog.asksaveasfilename(
                parent=self.root, title="保存工程", defaultextension=".whitebox.json", filetypes=PROJECT_TYPES,
                initialfile=Path(self.project["source"]).stem + ".whitebox.json",
            )
            if not selected:
                return False
            path = Path(selected)
        try:
            save_project({**self.project, "entry_frame": self.frame}, path)
        except Exception as exc:
            self._error("保存失败", exc)
            return False
        self.project_path = path
        self.changed = False
        self._title()
        self.status.set(f"已保存 {path.name}。")
        return True

    def _save_hotkey(self, event) -> None:
        if self.callback is None:
            self._save()

    def _is_scene_tab(self) -> bool:
        return self.sidebar.select() == str(self.scene_panel)

    def _has_blender_preview(self) -> bool:
        return bool(self.rendered_preview and self.rendered_preview[0] == self.frame and self._is_scene_tab())

    def _tab_changed(self, event=None) -> None:
        self._cancel_placement()
        self._update_placement_button()
        self._schedule_preview()
        self._refresh_controls()

    def _scene_selection_changed(self) -> None:
        self._cancel_placement()
        self._draw()

    def _review(self):
        return self.reviews[self.review_index] if self.reviews else None

    def _can_reverse(self, issue) -> bool:
        return bool(issue and issue["kind"] == "relation" and self._relation(issue).get("kind") == "front")

    def _relation(self, issue):
        return next((item for item in self.project["relations"] if item["id"] == issue.get("relation_id")), {})

    def _toggle_review_details(self) -> None:
        issue = self._review()
        self._refresh_reviews(issue["id"] if issue else None)

    def _refresh_reviews(self, focus=None) -> None:
        all_items = visible_reviews(self.project)
        self.all_review_count = len(all_items)
        if self.show_all_reviews.get():
            self.reviews = all_items
        else:
            self.reviews = [item for item in priority_reviews(self.project) if item.get("decision") != "defer"]
        self.review_index = next((index for index, item in enumerate(self.reviews) if item["id"] == focus), 0)
        self._show_review()

    def _move_review(self, offset: int) -> None:
        if self.reviews:
            self.review_index = (self.review_index + offset) % len(self.reviews)
            self._show_review()

    def _show_review(self) -> None:
        issue = self._review()
        pending = len(self.reviews)
        self.review_count.set(f"{self.review_index + 1} / {pending}" if pending else "")
        self.render_button.configure(text="导出草稿包…" if self.all_review_count else "导出交付包…")
        self.export_hint.set("可随时导出草稿。" if self.all_review_count else "可导出工程或视频交付包。")
        if issue:
            kind = issue["kind"]
            self.review_kind.set(REVIEW_NAMES[kind] + (" · 已跳过" if issue.get("decision") == "defer" else ""))
            self.question.set(self._review_question(issue))
            first = issue["frame"] + 1
            last = issue.get("end_frame", issue["frame"]) + 1
            other = issue.get("other_frame")
            if kind == "identity" and isinstance(other, int) and other != issue["frame"]:
                self.review_frames.set(f"对比第 {first} 和 {other + 1} 帧")
                self.start_button.configure(text="看第一帧")
                self.end_button.configure(text="看第二帧")
            else:
                self.review_frames.set(f"第 {first} 帧" if first == last else f"第 {first}–{last} 帧")
                self.start_button.configure(text="看开始")
                self.end_button.configure(text="看结束")
            self._show_choices(issue)
            if not self._is_scene_tab():
                self._set_frame(issue.get("preview_frame", issue["frame"]), force=True)
            else:
                self._schedule_preview()
        else:
            self.review_kind.set("")
            self.review_frames.set("")
            self.question.set("可以直接导出草稿。" if self.all_review_count else "当前没有待复核项。")
            self._show_choices(None)
            self._schedule_preview()
        if issue and self.show_all_reviews.get():
            self.review_detail_button.pack(side="left", padx=(5, 0))
        else:
            self.review_detail_button.pack_forget()
        self._update_placement_button()
        self._refresh_controls()

    def _review_question(self, issue) -> str:
        kind = issue["kind"]
        if kind == "notice":
            if issue.get("reason") in {"base", "image_position"} and issue.get("a"):
                return "蓝框里的人如果位置不对，可用下方按钮点他的胸口或脸。"
            if issue.get("code") == "person_missing":
                return "画面里少标了人时，可用下方按钮点他的胸口或脸。"
            return "这段可先跳过，继续看其他画面。"
        if kind == "identity":
            return "蓝框和黄框是同一个人吗？"
        return {
            "front": "蓝框和黄框重叠时，谁在前面？",
            "contact": "蓝框和黄框里的对象碰到一起了吗？",
            "support": "蓝框里的对象靠黄框里的对象托着吗？",
            "follow": "蓝框里的对象跟着黄框里的对象一起动吗？",
        }.get(self._relation(issue).get("kind"), "这段关系可以先跳过。")

    def _show_choices(self, issue) -> None:
        for button in (self.confirm_button, self.reject_button, self.defer_button, self.reverse_button):
            button.grid_remove()
        if issue is None:
            return
        kind = issue["kind"]
        front = self._can_reverse(issue)
        if kind == "notice":
            can_adjust = issue.get("reason") in {"base", "image_position"} or issue.get("code") == "person_missing"
            if self.show_all_reviews.get() and not can_adjust:
                self.confirm_button.configure(text="知道了", style="Action.TButton")
                self.confirm_button.grid(row=0, column=0, sticky="ew", padx=0, columnspan=2)
            else:
                self.defer_button.configure(text="看不清，跳过" if can_adjust else "跳过这段")
                self.defer_button.grid(row=0, column=0, sticky="ew", padx=0, pady=0, columnspan=2)
            return
        self.defer_button.configure(text="看不清，跳过")
        relation = self._relation(issue)
        labels = {item["id"]: item["label"] for item in issue.get("choices", [])}
        confirm = "同一人" if kind == "identity" else labels.get("confirm", "是")
        if relation.get("kind") == "contact":
            confirm = "碰到了"
        if front:
            confirm = "蓝框在前"
        self.confirm_button.configure(text=confirm, style="TButton")
        self.confirm_button.grid(row=0, column=0, sticky="ew", padx=(0, 3), pady=0, columnspan=1)
        reject = "不同人" if kind == "identity" else "不对"
        self.reject_button.configure(text=reject)
        if front:
            self.reverse_button.configure(text="黄框在前")
            self.reverse_button.grid()
            self.reject_button.grid(row=1, column=0, sticky="ew", padx=(0, 3), pady=(5, 0))
            self.defer_button.grid(row=1, column=1, sticky="ew", padx=(3, 0), pady=(5, 0), columnspan=1)
        else:
            self.reject_button.grid(row=0, column=1, sticky="ew", padx=(3, 0), pady=0)
            self.defer_button.grid(row=1, column=0, sticky="ew", padx=0, pady=(5, 0), columnspan=2)

    def _answer(self, decision: str) -> None:
        issue = self._review()
        if issue is None:
            return
        next_id = self.reviews[(self.review_index + 1) % len(self.reviews)]["id"]
        operation = partial(decide, deepcopy(self.project), self.solution, dict(issue), decision)
        self._work("正在保存这次选择…", operation, partial(self._answer_ready, next_id=next_id, decision=decision),
                   failure="没能保存这次选择。可先跳过这项。")

    def _answer_ready(self, result, *, next_id, decision) -> None:
        self.project, self.solution = result
        self.rendered_preview = None
        self.scene_panel.set_project(self.project, self.solution, self.frame)
        self.changed = True
        self._title()
        self._refresh_reviews(next_id)
        self.status.set("已跳过。这项仍可在「全部提示」里查看。" if decision == "defer" else "已记录这次选择。")

    def _seek_review(self, end: bool) -> None:
        issue = self._review()
        if issue:
            frame = issue.get("other_frame", issue.get("end_frame", issue["frame"])) if end else issue["frame"]
            self._set_frame(frame, force=True)

    def _seek_slider(self, value) -> None:
        self._set_frame(round(float(value)))

    def _set_frame(self, index, *, force=False) -> None:
        if self.project is None:
            return
        count = self.project["frame_count"]
        frame = max(0, min(count - 1, index if isinstance(index, int) else 0))
        if frame == self.frame and not force:
            return
        if frame != self.frame:
            self._cancel_placement()
        self.frame = frame
        self.scene_panel.set_frame(frame)
        self.frame_value.set(frame)
        self.frame_label.set(f"第 {frame + 1} / {count} 帧")
        self._update_placement_button()
        self._schedule_preview()
        self._refresh_controls()

    def _schedule_preview(self) -> None:
        if self.project is None:
            return
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.preview_job = self.root.after(55, self._read_preview)

    def _read_preview(self) -> None:
        self.preview_job = None
        issue = None if self._is_scene_tab() else self._review()
        first = self.frame
        other = issue.get("other_frame", issue.get("end_frame")) if issue and issue["kind"] == "identity" else None
        try:
            if other is not None and other != issue["frame"] and 0 <= other < self.project["frame_count"]:
                second = issue["frame"] if first == other else other
                self.pictures = [
                    (read_frame(self.project, first), f"参考原片 · 第 {first + 1} 帧", first),
                    (read_frame(self.project, second), f"对照原片 · 第 {second + 1} 帧", second),
                ]
            else:
                self.pictures = [(read_frame(self.project, first), "参考原片", first)]
                if self._has_blender_preview():
                    self.pictures.append((self.rendered_preview[1], f"Blender 白模 · 第 {first + 1} 帧", None))
                elif self.compare.get() and self.project.get("crop_top"):
                    self.pictures.append((read_frame(self.project, first, comparison=True), "下半栏对照", None))
        except Exception as exc:
            self.pictures = []
            self._error("这帧没能打开。可拖动进度条换一帧。", exc)
        self._draw()

    def _draw(self, event=None) -> None:
        self.canvas.delete("all")
        self.image_refs = []
        self.source_bounds = None
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if not self.pictures:
            self.canvas.create_text(width / 2, height / 2, text="参考画面", fill="#C5D6EF", font=(FONT, 14))
            return
        columns = len(self.pictures)
        slots = 1
        if columns == 2 and not self._has_blender_preview():
            photo = self.pictures[0][0]
            horizontal = min((width / 2 - 18) / photo.width, (height - 34) / photo.height)
            vertical = min((width - 18) / photo.width, (height / 2 - 34) / photo.height)
            if vertical > horizontal * 1.22:
                columns, slots = 1, 2
        cell_w, cell_h = width / columns, height / slots
        for i, (photo, title, frame) in enumerate(self.pictures):
            scale = min(max(1, cell_w - 18) / photo.width, max(1, cell_h - 34) / photo.height)
            w, h = max(1, round(photo.width * scale)), max(1, round(photo.height * scale))
            x = round(cell_w * (i % columns) + (cell_w - w) / 2)
            y = round(cell_h * (i // columns) + (cell_h - h) / 2 + 6)
            preview = ImageTk.PhotoImage(photo.resize((w, h), Image.Resampling.BILINEAR), master=self.root)
            self.image_refs.append(preview)
            self.canvas.create_image(x, y, image=preview, anchor="nw")
            self.canvas.create_text(x + 3, y - 5, text=title, fill="#D6E3F6", anchor="sw", font=(FONT, 9))
            if frame is not None:
                if i == 0:
                    self.source_bounds = (frame, x, y, w, h)
                self._draw_focus(frame, x, y, w, h)

    def _draw_focus(self, frame, x, y, width, height) -> None:
        issue = self._review()
        if self._is_scene_tab():
            targets = (self.scene_panel.selected,)
        elif issue:
            relation = self._relation(issue)
            targets = tuple(relation.get(key) or issue.get(key) for key in ("a", "b"))
        else:
            return
        for entity in self.project["entities"]:
            if entity["id"] not in targets:
                continue
            color = TAG_COLORS[targets.index(entity["id"])]
            observation = next((item for item in entity.get("observations", []) if item["frame"] == frame), {})
            if self._is_scene_tab() and entity["kind"] == "person":
                self._draw_actor_pose(entity, observation, frame, x, y, width, height)
            if observation.get("bbox"):
                x0, y0, x1, y1 = observation["bbox"]
                self.canvas.create_rectangle(x + x0 * width, y + y0 * height, x + x1 * width, y + y1 * height, outline=color, width=2)
                self.canvas.create_text(x + x0 * width + 3, y + y0 * height + 4, text=entity["name"], anchor="nw", fill=color, font=(FONT, 9, "bold"))
                continue
            match = next((key for key in entity["keys"] if key["frame"] == frame and ("uv" in key or "preview_uv" in key)), None)
            if not match:
                continue
            u, v = match.get("preview_uv", match.get("uv"))
            px, py = x + u * width, y + v * height
            self.canvas.create_rectangle(px - 6, py - 6, px + 6, py + 6, outline=color, width=2)
            self.canvas.create_text(px + 9, py - 6, text=entity["name"], anchor="sw", fill=color, font=(FONT, 9, "bold"))

    def _draw_actor_pose(self, entity, observation, frame, x, y, width, height) -> None:
        joints = {part: point[:2] for part, point in enumerate(observation.get("joint_landmarks") or []) if point}
        manual = {item["part"]: item["uv"] for item in entity.get("joint_overrides", []) if item["frame"] == frame}
        joints.update(manual)
        points = {part: (x + u * width, y + v * height) for part, (u, v) in joints.items() if 0 <= u <= 1 and 0 <= v <= 1}
        for a, b in POSE_BONES:
            if a in points and b in points:
                self.canvas.create_line(*points[a], *points[b], fill=TAG_COLORS[0], width=2)
        chosen = self.scene_panel.joint_part()
        visible = {part for bone in POSE_BONES for part in bone}
        for part, (px, py) in points.items():
            if part in visible:
                radius = 6 if part == chosen or part in manual else 3
                color = "#73F2B4" if part in manual else TAG_COLORS[1] if part == chosen else TAG_COLORS[0]
                self.canvas.create_oval(px - radius, py - radius, px + radius, py + radius, fill=color, outline=VIEW)

    def _correction_target(self):
        if self._is_scene_tab():
            return None
        issue = self._review()
        if (issue and issue.get("reason") in {"base", "image_position"} and issue.get("a")
            and issue["frame"] <= self.frame <= issue.get("end_frame", issue["frame"])
            and any(e["id"] == issue["a"] and e["kind"] == "person" for e in self.project["entities"])):
            return issue["a"]
        return None

    def _update_placement_button(self) -> None:
        self.placement_text.set("调整蓝框人物" if self._correction_target() else "补一个人")

    def _place_person(self, part="shoulders", *, entity_id=None) -> None:
        self._cancel_placement()
        self.placing_person = part
        self.placement_entity = entity_id or self._correction_target()
        self.canvas.configure(cursor="crosshair")
        self.canvas.focus_set()
        self.cancel_place_button.pack(side="left", padx=(5, 0))
        region = "脸的中心" if part == "head" else "胸口"
        target = "选中的人" if entity_id else "蓝框人物" if self.placement_entity else "想补上的人"
        self.status.set(f"在原片里点{target}的{region}。")

    def _place_selected_person(self, entity_id, part) -> None:
        self._place_person(part, entity_id=entity_id)

    def _start_object_pick(self, kind, depth) -> None:
        self._cancel_placement()
        self.placing_object = (kind, depth)
        self.canvas.configure(cursor="crosshair")
        self.canvas.focus_set()
        self.cancel_place_button.pack(side="left", padx=(5, 0))
        self.status.set(f"在参考原片里点一下「{KINDS[kind]}」要放的位置。")

    def _start_joint_pick(self, entity_id, part, label) -> None:
        self._cancel_placement()
        self.placing_joint = (entity_id, part)
        self.canvas.configure(cursor="crosshair")
        self.canvas.focus_set()
        self.cancel_place_button.pack(side="left", padx=(5, 0))
        suffix = "左右以人物自身方向为准。" if part else ""
        self.status.set(f"在参考原片中点选中人物的{label}。{suffix}")

    def _cancel_placement(self, event=None, *, show_status=False) -> None:
        if self.placing_person or self.placing_object or self.placing_joint:
            self.placing_person = None
            self.placement_entity = None
            self.placing_object = None
            self.placing_joint = None
            self.canvas.configure(cursor="")
            self.cancel_place_button.pack_forget()
            if event is not None or show_status:
                self.status.set("已取消点选。")

    def _canvas_click(self, event) -> None:
        if not (self.placing_person or self.placing_object or self.placing_joint) or self.source_bounds is None:
            return
        frame, left, top, width, height = self.source_bounds
        u, v = (event.x - left) / width, (event.y - top) / height
        if frame != self.frame or not (0 <= u < 1 and 0 <= v < 1):
            self.status.set("请在标有「参考原片」的画面里点一下。")
            return
        if self.placing_object:
            kind, depth = self.placing_object
            operation = partial(place_object, deepcopy(self.project), self.solution, frame, (u, v), kind, depth)
            self._work("正在添加场景物体…", operation, self._object_ready,
                       failure="没能添加这个物体。可以换个位置再试。")
            return
        if self.placing_joint:
            entity_id, part = self.placing_joint
            operation = partial(edit_joint, deepcopy(self.project), self.solution, entity_id, frame, part, (u, v))
            self._work("正在更新这一帧的关节…", operation, self._joint_ready,
                       failure="这次关节调整没有保存。可查看原因。")
            return
        focus = self._review()["id"] if self._review() else None
        selected = self.placement_entity
        operation = partial(add_person, deepcopy(self.project), self.solution, frame, (u, v),
                            selected, part=self.placing_person)
        self._work("正在更新人物位置…", operation, partial(self._person_ready, focus=focus, selected=selected),
                   failure="没能更新人物位置。可以换一帧试，或跳过这项。")

    def _person_ready(self, result, *, focus, selected=None) -> None:
        self._refresh_draft(*result, focus=focus, selected=selected)
        self.status.set("已更新人物位置。")

    def _save_object(self, action, entity_id, payload) -> None:
        operation = partial(edit_object, deepcopy(self.project), self.solution, action, entity_id, payload)
        self._work("正在应用场景修改…", operation, self._object_ready,
                   failure="没能应用修改。可查看错误详情。")

    def _object_ready(self, result) -> None:
        project, solution, selected = result
        issue = self._review()
        self._refresh_draft(project, solution, focus=issue["id"] if issue else None, selected=selected)
        self.status.set("场景已更新。可点击「渲染对照帧」查看效果。")

    def _joint_ready(self, result) -> None:
        project, solution, selected = result
        issue = self._review()
        self._refresh_draft(project, solution, focus=issue["id"] if issue else None, selected=selected)
        self.status.set("关节位置已更新。可渲染这一帧核对动作。")

    def _refresh_draft(self, project, solution, *, focus=None, selected=None) -> None:
        self.project, self.solution = project, solution
        self.changed = True
        self.rendered_preview = None
        self._title()
        self.scene_panel.set_project(project, solution, self.frame, selected=selected)
        self._refresh_reviews(focus)
        self._schedule_preview()

    def _blender_ready(self) -> bool:
        if not self.blender.is_file():
            selected = filedialog.askopenfilename(parent=self.root, title="请选择 Blender 程序", filetypes=(("Blender 程序", "*.exe"),))
            if not selected:
                return False
            self.blender = Path(selected)
        return True

    def _render_preview(self) -> None:
        if self.project is None or not self._blender_ready():
            return
        frame = self.frame
        operation = partial(render_frame, deepcopy(self.project), deepcopy(self.solution), frame, self.blender)
        self._work("正在渲染当前帧的白模…", operation, partial(self._render_ready, frame=frame),
                   report=True, failure="没能渲染这一帧。可查看错误详情，或重试。")

    def _render_ready(self, image, *, frame) -> None:
        self.rendered_preview = (frame, image)
        self._schedule_preview()
        self._refresh_controls()
        self.status.set(f"已渲染第 {frame + 1} 帧白模，可与原片对照。")

    def _export(self, render: bool) -> None:
        if not self._blender_ready():
            return
        output = filedialog.askdirectory(parent=self.root, title="选择导出目录")
        if output:
            operation = partial(export, deepcopy(self.project), Path(output), self.blender, render)
            self._work("正在准备导出…", operation, self._export_ready, report=True,
                       failure="导出没完成。可查看原因，或换一个输出文件夹。")

    def _export_ready(self, value) -> None:
        self.result = Path(value)
        self.output_button.grid()
        if self.result.suffix.lower() == ".zip":
            self.watch_button.grid()
        else:
            self.watch_button.grid_remove()
        self.status.set(f"已导出 {self.result.name}。仍可在「场景编辑」里调整后再次导出。")

    def _open_output(self) -> None:
        if self.result:
            self._open_path(self.result.parent)

    def _watch(self) -> None:
        if self.result:
            self._open_path(self.result.with_name(f"{self.result.stem}对比.mp4"))

    def _open_path(self, path) -> None:
        try:
            os.startfile(path)
        except OSError as exc:
            self._error("无法打开", exc)

    def _work(self, detail, operation, callback, *, report=False, failure="操作没有完成。请重试。") -> None:
        if self.callback is not None:
            return
        self._cancel_placement()
        self.callback = callback
        self.work_failure = failure
        self.error_text = ""
        self.error_button.grid_remove()
        self.status.set(detail)
        self.progress.grid()
        self.progress.start(12)
        self._refresh_controls()
        threading.Thread(target=self._worker, args=(self.events, operation, report), daemon=False).start()
        self.root.after(60, self._poll)

    @staticmethod
    def _worker(events, operation, report) -> None:
        try:
            value = operation(lambda message: events.put(("progress", message))) if report else operation()
        except Exception as exc:
            events.put(("error", str(exc).strip() or type(exc).__name__))
        else:
            events.put(("done", value))

    def _poll(self) -> None:
        for _ in range(100):
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "progress":
                self.status.set(value)
                continue
            callback, self.callback = self.callback, None
            self.progress.stop()
            self.progress.grid_remove()
            self._refresh_controls()
            if kind == "done":
                callback(value)
            else:
                self._error(self.work_failure, value)
            return
        self.root.after(60, self._poll)

    def _error(self, title, exc) -> None:
        self.status.set(title if title.endswith("。") else title + "。")
        self.error_text = str(exc)
        self.error_button.grid()

    def _show_error_detail(self) -> None:
        if self.error_text:
            self._show_detail("错误详情", self.error_text)

    def _show_review_detail(self) -> None:
        issue = self._review()
        if issue:
            self._show_detail("提示原因", str(issue.get("detail") or issue["message"]))

    def _show_detail(self, title, text) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.transient(self.root)
        dialog.geometry("600x310")
        body = ScrolledText(dialog, wrap="word", font=(FONT, 10), padx=10, pady=8)
        body.pack(fill="both", expand=True, padx=10, pady=(10, 0))
        body.insert("1.0", text)
        body.configure(state="disabled")
        ttk.Button(dialog, text="关闭", command=dialog.destroy).pack(anchor="e", padx=10, pady=10)
        dialog.bind("<Escape>", lambda event: dialog.destroy())

    def _close(self) -> None:
        if self.callback is not None and not messagebox.askyesno(
            "操作仍在进行", "关闭窗口后后台操作会继续。确定关闭？", parent=self.root,
        ):
            return
        if self._allow_replacement():
            self.root.destroy()


def main() -> None:
    root = tk.Tk()
    GuidedApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
