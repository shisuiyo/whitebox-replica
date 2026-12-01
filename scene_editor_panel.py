"""Object controls embedded beside the reference and rendered comparison."""

from __future__ import annotations

import math
import re
import tkinter as tk
from tkinter import colorchooser, messagebox, ttk


KINDS = {"wall": "墙面 / 遮挡", "surface": "平台 / 地面", "prop": "道具", "person": "人物"}
ADD_OPTIONS = {label: kind for kind, label in KINDS.items() if kind != "person"}
POSES = {"站立": "standing", "躺卧": "lying"}
JOINTS = {
    "脸中心": 0, "左肩": 11, "右肩": 12, "左肘": 13, "右肘": 14,
    "左手腕": 15, "右手腕": 16, "左膝": 25, "右膝": 26, "左脚踝": 27, "右脚踝": 28,
}


class SceneEditorPanel(ttk.Frame):
    def __init__(self, parent, *, on_place, on_person, on_joint, on_edit, on_preview, on_seek, on_select, on_error):
        super().__init__(parent)
        self.on_place = on_place
        self.on_person = on_person
        self.on_joint = on_joint
        self.on_edit = on_edit
        self.on_preview = on_preview
        self.on_seek = on_seek
        self.on_select = on_select
        self.on_error = on_error
        self.project = None
        self.solution = None
        self.frame = 0
        self.selected = None
        self.enabled = False
        self.controls = []
        self.entity_controls = []
        self.add_kind = tk.StringVar(self, "墙面 / 遮挡")
        self.depth = tk.StringVar(self)
        self.shot_name = tk.StringVar(self)
        self.current_only = tk.BooleanVar(self, True)
        self.entity_name = tk.StringVar(self)
        self.entity_color = tk.StringVar(self, "#D63842")
        self.pose = tk.StringVar(self, "站立")
        self.joint = tk.StringVar(self, "右手腕")
        self.size = [tk.StringVar(self) for _ in range(3)]
        self.position = [tk.StringVar(self) for _ in range(4)]
        self.visibility = tk.StringVar(self)
        self.hint = tk.StringVar(self, "选择一个对象后可编辑。")
        self._build()
        self.set_enabled(False)

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        viewport = tk.Canvas(self, background="#FFFFFF", highlightthickness=0, width=340, height=370)
        viewport.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=viewport.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        viewport.configure(yscrollcommand=scrollbar.set)
        content = ttk.Frame(viewport, padding=(12, 10, 12, 12))
        region = viewport.create_window(0, 0, window=content, anchor="nw")
        viewport.bind("<Configure>", lambda event: viewport.itemconfigure(region, width=event.width))
        content.bind("<Configure>", lambda event: viewport.configure(scrollregion=viewport.bbox(region)))

        def wheel(event):
            if str(event.widget).startswith(f"{self}.") and not isinstance(event.widget, (ttk.Treeview, ttk.Combobox)):
                viewport.yview_scroll(-int(event.delta / 120), "units")

        self.winfo_toplevel().bind("<MouseWheel>", wheel, add="+")

        row = ttk.Frame(content)
        row.pack(fill="x", pady=(0, 6))
        self.shots = self._register(ttk.Combobox(row, textvariable=self.shot_name, state="readonly", width=13), readonly=True)
        self.shots.pack(side="left", fill="x", expand=True)
        self.shots.bind("<<ComboboxSelected>>", self._seek_shot)
        self.preview_button = self._register(ttk.Button(row, text="渲染对照帧", style="Action.TButton", command=self.on_preview))
        self.preview_button.pack(side="right", padx=(5, 0))

        ttk.Label(content, text="添加场景物体", style="Heading.TLabel").pack(anchor="w", pady=(1, 5))
        row = ttk.Frame(content)
        row.pack(fill="x")
        self._register(ttk.Combobox(row, state="readonly", values=tuple(ADD_OPTIONS), textvariable=self.add_kind, width=13), readonly=True).pack(side="left", fill="x", expand=True)
        self._register(ttk.Button(row, text="在原片中点放", command=self._place)).pack(side="right", padx=(5, 0))
        row = ttk.Frame(content)
        row.pack(fill="x", pady=(5, 9))
        ttk.Label(row, text="镜头前方距离（米，可留空）", style="Hint.TLabel").pack(side="left")
        self._register(ttk.Entry(row, textvariable=self.depth, width=7)).pack(side="left", padx=(5, 0))
        ttk.Separator(content).pack(fill="x", pady=(0, 6))

        row = ttk.Frame(content)
        row.pack(fill="x", pady=(0, 4))
        ttk.Label(row, text="场景与人物", style="Heading.TLabel").pack(side="left")
        self._register(ttk.Checkbutton(row, text="仅本镜头", variable=self.current_only, command=self._list_entities)).pack(side="right")
        row = ttk.Frame(content)
        row.pack(fill="x")
        self.tree = ttk.Treeview(row, columns=("name", "kind"), show="headings", height=4, selectmode="browse")
        self.tree.heading("name", text="名称", anchor="w")
        self.tree.heading("kind", text="类型", anchor="w")
        self.tree.column("name", width=170, minwidth=110)
        self.tree.column("kind", width=100, minwidth=75)
        self.tree.pack(side="left", fill="x", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._selected)
        bar = ttk.Scrollbar(row, orient="vertical", command=self.tree.yview)
        bar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=bar.set)

        row = ttk.Frame(content)
        row.pack(fill="x", pady=(6, 4))
        self._register(ttk.Entry(row, textvariable=self.entity_name, width=12), entity=True).pack(side="left", fill="x", expand=True)
        self.swatch = tk.Frame(row, background=self.entity_color.get(), width=16, height=17, highlightthickness=1, highlightbackground="#9AA9BB")
        self.swatch.pack(side="left", padx=(5, 2))
        self._register(ttk.Button(row, text="改颜色", command=self._color), entity=True).pack(side="left")
        row = ttk.Frame(content)
        row.pack(fill="x", pady=(0, 5))
        ttk.Label(row, text="姿态", style="Hint.TLabel").pack(side="left", padx=(0, 4))
        self.pose_widget = self._register(ttk.Combobox(row, textvariable=self.pose, values=tuple(POSES), width=6), entity=True, readonly=True)
        self.pose_widget.pack(side="left")
        self.chest_button = self._register(ttk.Button(row, text="点胸口", command=lambda: self._move_person("shoulders")), entity=True)
        self.chest_button.pack(side="left", padx=(5, 0))
        self.face_button = self._register(ttk.Button(row, text="点脸", command=lambda: self._move_person("head")), entity=True)
        self.face_button.pack(side="left", padx=(5, 0))
        row = ttk.Frame(content)
        row.pack(fill="x", pady=(0, 5))
        ttk.Label(row, text="关节", style="Hint.TLabel").pack(side="left", padx=(0, 4))
        self.joint_widget = self._register(ttk.Combobox(row, textvariable=self.joint, values=tuple(JOINTS), width=9), entity=True, readonly=True)
        self.joint_widget.pack(side="left")
        self.joint_widget.bind("<<ComboboxSelected>>", lambda event: self.on_select())
        self.joint_button = self._register(ttk.Button(row, text="在原片中修正关节", command=self._pick_joint), entity=True)
        self.joint_button.pack(side="left", padx=(5, 0))
        self._numeric_row(content, ("宽 X", "深 Y", "高 Z"), self.size)
        ttk.Label(content, text="可见帧段（如 1–48, 120–200）", style="Hint.TLabel").pack(anchor="w", pady=(3, 0))
        self._register(ttk.Entry(content, textvariable=self.visibility), entity=True).pack(fill="x")
        row = ttk.Frame(content)
        row.pack(fill="x", pady=(5, 7))
        self._register(ttk.Button(row, text="保存外形", command=self._save_shape), entity=True).pack(side="left")
        self._register(ttk.Button(row, text="删除对象", command=self._delete), entity=True).pack(side="left", padx=(5, 0))
        ttk.Separator(content).pack(fill="x", pady=(0, 5))

        ttk.Label(content, text="当前位置与朝向", style="Heading.TLabel").pack(anchor="w")
        self._numeric_row(content, ("左右 X", "前后 Y", "高度 Z", "朝向°"), self.position)
        self._register(ttk.Button(content, text="保存本帧位置", command=self._save_position), entity=True).pack(anchor="w", pady=(4, 0))
        ttk.Label(content, textvariable=self.hint, style="Hint.TLabel", wraplength=296).pack(anchor="w", pady=(5, 0))

    def _register(self, widget, *, entity=False, readonly=False):
        controls = self.entity_controls if entity else self.controls
        controls.append((widget, "readonly" if readonly else "normal"))
        return widget

    def _numeric_row(self, parent, labels, variables) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x")
        for index, (label, var) in enumerate(zip(labels, variables)):
            row.columnconfigure(index, weight=1, uniform="number")
            ttk.Label(row, text=label, style="Hint.TLabel").grid(row=0, column=index, sticky="w")
            field = self._register(ttk.Entry(row, textvariable=var, width=5), entity=True)
            field.grid(row=1, column=index, sticky="ew", padx=(0, 4))

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        for widget, state in self.controls:
            widget.configure(state=state if enabled else "disabled")
        self._entity_states()

    def _entity_states(self) -> None:
        item = self._entity()
        can_edit = self.enabled and item is not None
        for widget, state in self.entity_controls:
            widget.configure(state=state if can_edit else "disabled")
        if not can_edit or item["kind"] != "person":
            for widget in (self.pose_widget, self.face_button, self.chest_button, self.joint_widget, self.joint_button):
                widget.configure(state="disabled")

    def set_project(self, project, solution, frame, *, reset=False, selected=None) -> None:
        self.project, self.solution, self.frame = project, solution, frame
        if reset:
            self.selected = None
            self.current_only.set(True)
            self.depth.set("")
        if selected is not None:
            self.selected = selected
        self.shots.configure(values=[f"镜头 {index} · {shot['start'] + 1}–{shot['end'] + 1}" for index, shot in enumerate(project["shots"], 1)] if project else ())
        self._sync_shot()
        self._list_entities()
        self._load_fields()

    def set_frame(self, frame) -> None:
        if frame == self.frame:
            return
        previous_shot = self._shot_index()
        self.frame = frame
        self._sync_shot()
        if self.current_only.get() and previous_shot != self._shot_index():
            self._list_entities()
        self._load_position()

    def _shot_index(self):
        return next((i for i, shot in enumerate(self.project["shots"]) if shot["start"] <= self.frame <= shot["end"]), -1) if self.project else -1

    def _sync_shot(self) -> None:
        index = self._shot_index()
        if index >= 0:
            self.shots.current(index)
        else:
            self.shot_name.set("")

    def _seek_shot(self, event=None) -> None:
        index = self.shots.current()
        if self.enabled and index >= 0:
            self.on_seek(self.project["shots"][index]["start"])

    def _entity(self):
        return next((item for item in self.project["entities"] if item["id"] == self.selected), None) if self.project else None

    def _list_entities(self) -> None:
        self.tree.delete(*self.tree.get_children())
        if not self.project:
            return
        shot = self.project["shots"][self._shot_index()]
        for item in self.project["entities"]:
            spans = item.get("visible_ranges")
            if self.current_only.get() and spans is not None and not any(first <= shot["end"] and last >= shot["start"] for first, last in spans):
                continue
            self.tree.insert("", "end", iid=item["id"], values=(item["name"], KINDS.get(item["kind"], item["kind"])))
        if self.selected and self.tree.exists(self.selected):
            self.tree.selection_set(self.selected)
            self.tree.see(self.selected)
        elif self.selected:
            self.selected = None
            self._load_fields()

    def _selected(self, event=None) -> None:
        selection = self.tree.selection()
        if selection and self.selected != selection[0]:
            self.selected = selection[0]
            self._load_fields()
            self.on_select()

    def _load_fields(self) -> None:
        item = self._entity()
        self.entity_name.set(item["name"] if item else "")
        self._set_color(item["color"] if item else "#D63842")
        self.pose.set("躺卧" if item and item.get("pose") == "lying" else "站立")
        for i, var in enumerate(self.size):
            var.set(f"{item['size'][i]:g}" if item else "")
        spans = item.get("visible_ranges", []) if item else []
        self.visibility.set(", ".join(f"{first + 1}–{last + 1}" for first, last in spans))
        self._load_position()
        self._entity_states()

    def _load_position(self) -> None:
        item = self._entity()
        track = self.solution.get("entities", {}).get(item["id"], []) if item and self.solution else []
        sample = track[self.frame] if self.frame < len(track) else None
        for index, var in enumerate(self.position):
            if not sample:
                var.set("")
            else:
                value = sample["position"][index] if index < 3 else sample.get("yaw", 0)
                var.set(f"{value:.5g}")
        self.hint.set("选择一个对象后可编辑。" if not item else "这是当前帧的位置。" if sample else "此对象本帧没有位置。")

    @staticmethod
    def _float(text, label, *, positive=False) -> float:
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"请输入{label}的数字。") from exc
        if not math.isfinite(value) or (positive and value <= 0):
            raise ValueError(f"请检查{label}。")
        return value

    def _place(self) -> None:
        text = self.depth.get().strip()
        try:
            depth = self._float(text, "镜头前方距离", positive=True) if text else None
        except ValueError as exc:
            self.on_error(str(exc))
            return
        self.on_place(ADD_OPTIONS[self.add_kind.get()], depth)

    def _move_person(self, part) -> None:
        if self.selected:
            self.on_person(self.selected, part)

    def joint_part(self):
        return JOINTS[self.joint.get()]

    def _pick_joint(self) -> None:
        if self.selected:
            self.on_joint(self.selected, self.joint_part(), self.joint.get())

    def _set_color(self, color) -> None:
        self.entity_color.set(color)
        self.swatch.configure(background=color)

    def _color(self) -> None:
        _, color = colorchooser.askcolor(self.entity_color.get(), parent=self, title="选择物体颜色")
        if color:
            self._set_color(color.upper())

    def _spans(self):
        value = self.visibility.get().strip()
        if not value:
            return None
        spans = []
        for item in re.split(r"[,，]", value):
            match = re.fullmatch(r"\s*(\d+)\s*(?:[-–—]\s*(\d+)\s*)?", item)
            if not match:
                raise ValueError("可见帧段示例：1–48, 120–200。")
            first, last = int(match[1]), int(match[2] or match[1])
            if not 1 <= first <= last <= self.project["frame_count"]:
                raise ValueError(f"可见帧段须在 1–{self.project['frame_count']} 帧内。")
            spans.append([first - 1, last - 1])
        return sorted(spans)

    def _save_shape(self) -> None:
        if not self._entity():
            return
        try:
            name = self.entity_name.get().strip()
            if not name:
                raise ValueError("请输入对象名称。")
            size = [self._float(var.get(), label, positive=True) for var, label in zip(self.size, ("宽度", "深度", "高度"))]
            spans = self._spans()
        except ValueError as exc:
            self.on_error(str(exc))
            return
        self.on_edit("shape", self.selected, {"name": name, "size": size, "color": self.entity_color.get(),
                                            "pose": POSES[self.pose.get()], "visible_ranges": spans})

    def _save_position(self) -> None:
        if not self._entity():
            return
        try:
            x, y, z, yaw = [self._float(var.get(), label) for var, label in zip(self.position, ("X", "Y", "Z", "朝向"))]
        except ValueError as exc:
            self.on_error(str(exc))
            return
        self.on_edit("position", self.selected, {"frame": self.frame, "position": [x, y, z], "yaw": yaw, "source": "operator"})

    def _delete(self) -> None:
        item = self._entity()
        if item and messagebox.askyesno("删除对象", f"删除「{item['name']}」和相关关系？", parent=self):
            self.on_edit("delete", self.selected, {})
