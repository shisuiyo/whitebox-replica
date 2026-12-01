"""Windows desktop interface for the Blender white-model workflow."""

from __future__ import annotations

import os
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from queue import Empty, SimpleQueue
from tkinter import colorchooser, filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import TYPE_CHECKING

from workflow import DEFAULT_BLENDER, PALETTE_DEFAULTS, luminance, run_conversion, validate_palette

if TYPE_CHECKING:
    from workflow import ConversionResult


PALETTE_LABELS = {
    "character": "人物主体",
    "environment": "环境背景",
    "foreground": "前景",
    "near_prop": "近处交互物",
    "far_prop": "远处交互物",
    "light": "光源",
    "special": "特殊目标",
    "head_mark": "头部朝向标记",
    "body_mark": "身体朝向标记",
}
FONT = "Microsoft YaHei UI"
BACKGROUND = "#EEF2F6"
PANEL = "#FFFFFF"
TEXT = "#182539"
MUTED = "#536275"
ACCENT = "#244CB1"
ERROR = "#A32626"


class WhiteModelApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.source = tk.StringVar(root)
        self.output = tk.StringVar(root)
        self.blender = tk.StringVar(root, str(DEFAULT_BLENDER))
        self.title = tk.StringVar(root, "等待选择视频")
        self.detail = tk.StringVar(root)
        self.palette = dict(PALETTE_DEFAULTS)
        self.palette_open = False
        self.busy = False
        self.result: ConversionResult | None = None
        self.error = ""
        self.events: SimpleQueue[tuple[str, str | ConversionResult]] = SimpleQueue()
        self.input_widgets: list[ttk.Widget | tk.Button] = []
        self.swatches: dict[str, tuple[tk.Frame, tk.Button]] = {}

        root.title("白模视频工具")
        root.configure(background=BACKGROUND)
        root.columnconfigure(0, weight=1)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._configure_styles()
        self._build_window()
        self._update_swatches()
        root.update_idletasks()
        screen_width, screen_height = root.winfo_screenwidth(), root.winfo_screenheight()
        width = min(900, screen_width - 80)
        height = min(root.winfo_reqheight(), screen_height - 90)
        root.geometry(f"{width}x{height}+{(screen_width - width) // 2}+{(screen_height - height) // 3}")
        root.minsize(min(720, width), height)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), background=PANEL, foreground=TEXT)
        style.configure("Page.TFrame", background=BACKGROUND)
        style.configure("Page.TLabel", background=BACKGROUND)
        style.configure("Hero.TLabel", background=BACKGROUND, font=(FONT, 23, "bold"))
        style.configure("Subtitle.TLabel", background=BACKGROUND, foreground=MUTED)
        style.configure("Section.TLabel", font=(FONT, 12, "bold"))
        style.configure("Status.TLabel", font=(FONT, 11, "bold"))
        style.configure("Error.TLabel", font=(FONT, 11, "bold"), foreground=ERROR)
        style.configure("Detail.TLabel", foreground=MUTED)
        style.configure("TEntry", padding=(8, 6), bordercolor="#C6D0DD", lightcolor=PANEL, darkcolor=PANEL)
        style.map("TEntry", bordercolor=[("focus", ACCENT)])
        style.configure("TButton", padding=(12, 6), background="#F3F6FA", bordercolor="#CBD5E2")
        style.map("TButton", background=[("active", "#E6EDF6")])
        style.configure(
            "Primary.TButton", padding=(18, 8), font=(FONT, 10, "bold"),
            background=ACCENT, foreground="#FFFFFF", bordercolor=ACCENT,
            lightcolor=ACCENT, darkcolor=ACCENT,
        )
        style.map(
            "Primary.TButton", background=[("disabled", "#D8E1EE"), ("active", "#1B3A89")],
            foreground=[("disabled", "#516078"), ("!disabled", "#FFFFFF")],
        )
        style.configure(
            "Horizontal.TProgressbar", background=ACCENT, troughcolor="#E2E9F3",
            lightcolor=ACCENT, darkcolor=ACCENT, bordercolor=PANEL, thickness=5,
        )

    def _build_window(self) -> None:
        page = ttk.Frame(self.root, style="Page.TFrame", padding=(26, 18, 26, 22))
        page.grid(row=0, column=0, sticky="ew")
        page.columnconfigure(0, weight=1)

        ttk.Label(page, text="白模视频工具", style="Hero.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            page, style="Subtitle.TLabel",
            text="将固定机位的单人 MP4 生成 Blender 白模初稿、对比视频和提交包。\n场景、道具和光源可在 Blender 工程中补齐。",
        ).grid(row=1, column=0, pady=(2, 16), sticky="w")

        inputs = ttk.Frame(page, padding=(18, 12, 18, 15))
        inputs.grid(row=2, column=0, sticky="ew")
        inputs.columnconfigure(1, weight=1)
        ttk.Label(inputs, text="输入与输出", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.source_entry = self._path_row(inputs, 1, "参考视频", self.source, "选择视频…", self._pick_video)
        self.output_entry = self._path_row(inputs, 2, "输出目录", self.output, "选择目录…", self._pick_output)
        self.blender_entry = self._path_row(inputs, 3, "Blender 程序", self.blender, "选择程序…", self._pick_blender)

        colors = ttk.Frame(page, padding=(18, 10, 18, 12))
        colors.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        colors.columnconfigure(0, weight=1)
        ttk.Label(colors, text="白模配色", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.palette_toggle = ttk.Button(colors, text="编辑配色", command=self._toggle_palette)
        self.palette_toggle.grid(row=0, column=1, sticky="e")
        self.palette_preview = ttk.Frame(colors)
        self.palette_preview.grid(row=1, column=0, columnspan=2, pady=(8, 0), sticky="ew")
        self.palette_editor = ttk.Frame(colors)
        self.palette_editor.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.palette_editor.grid_remove()
        for column in range(3):
            self.palette_editor.columnconfigure(column, weight=1, uniform="role")
        for index, (key, label) in enumerate(PALETTE_LABELS.items()):
            self.palette_preview.columnconfigure(index, weight=1, uniform="color")
            chip = tk.Frame(self.palette_preview, height=9)
            chip.grid(row=0, column=index, padx=(0, 3), sticky="ew")

            item = ttk.Frame(self.palette_editor)
            item.grid(row=index // 3, column=index % 3, sticky="ew", pady=(7, 0), padx=(0, 12))
            ttk.Label(item, text=label).pack(side="left")
            button = tk.Button(
                item, width=9, font=("Consolas", 10), relief="flat", borderwidth=0,
                highlightthickness=1, highlightbackground="#9AA9BB", highlightcolor=ACCENT,
                command=lambda role=key: self._choose_color(role), cursor="hand2",
            )
            button.pack(side="right", padx=(8, 0))
            button.bind("<Return>", lambda event: event.widget.invoke())
            self.swatches[key] = (chip, button)
            self.input_widgets.append(button)
        reset = ttk.Button(self.palette_editor, text="恢复默认配色", command=self._reset_palette)
        reset.grid(row=3, column=2, sticky="e", pady=(9, 0), padx=(0, 12))
        self.input_widgets.append(reset)

        status = ttk.Frame(page, padding=(18, 12, 18, 14))
        status.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        status.columnconfigure(0, weight=1)
        self.status_label = ttk.Label(status, textvariable=self.title, style="Status.TLabel")
        self.status_label.grid(row=0, column=0, sticky="w")
        self.run_button = ttk.Button(status, text="开始转换", style="Primary.TButton", command=self._start)
        self.run_button.grid(row=0, column=1, sticky="e", padx=(12, 0))
        self.detail_label = ttk.Label(status, textvariable=self.detail, style="Detail.TLabel")
        self.detail_label.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        self.detail_label.bind("<Configure>", self._wrap_detail)
        self.detail_label.grid_remove()
        self.progress = ttk.Progressbar(status, mode="indeterminate")
        self.progress.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.progress.grid_remove()
        self.actions = ttk.Frame(status)
        self.actions.grid(row=3, column=0, columnspan=2, sticky="w", pady=(9, 0))
        self.actions.grid_remove()
        ttk.Button(self.actions, text="打开输出目录", command=self._open_output).pack(side="left")
        ttk.Button(self.actions, text="播放对比视频", command=self._open_comparison).pack(side="left", padx=(8, 0))
        self.error_button = ttk.Button(status, text="查看错误详情", command=self._show_error_details)
        self.error_button.grid(row=3, column=0, sticky="w", pady=(9, 0))
        self.error_button.grid_remove()

    def _path_row(
        self, parent: ttk.Frame, row: int, label: str, variable: tk.StringVar,
        button_text: str, choose: Callable[[], None],
    ) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 14), pady=3)
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=3)
        button = ttk.Button(parent, text=button_text, command=choose, width=10)
        button.grid(row=row, column=2, sticky="e", padx=(8, 0), pady=3)
        self.input_widgets.extend((entry, button))
        return entry

    def _pick_video(self) -> None:
        source = filedialog.askopenfilename(
            parent=self.root, title="选择参考视频", filetypes=(("MP4 视频", "*.mp4"),)
        )
        if source:
            self.source.set(source)
            if not self.output.get().strip():
                self.output.set(str(Path(source).parent / "白模输出"))
            if not self.result and not self.error:
                self.title.set("准备转换")

    def _pick_output(self) -> None:
        output = filedialog.askdirectory(parent=self.root, title="选择输出目录")
        if output:
            self.output.set(output)

    def _pick_blender(self) -> None:
        blender = filedialog.askopenfilename(
            parent=self.root, title="选择 Blender 程序", filetypes=(("Blender 可执行文件", "*.exe"),)
        )
        if blender:
            self.blender.set(blender)

    def _toggle_palette(self) -> None:
        self.palette_open = not self.palette_open
        self.palette_toggle.configure(text="收起配色" if self.palette_open else "编辑配色")
        if self.palette_open:
            self.palette_preview.grid_remove()
            self.palette_editor.grid()
        else:
            self.palette_editor.grid_remove()
            self.palette_preview.grid()
        self._fit_height(shrink=not self.palette_open)

    def _choose_color(self, key: str) -> None:
        _, color = colorchooser.askcolor(
            self.palette[key], parent=self.root, title=f"选择{PALETTE_LABELS[key]}"
        )
        if color:
            self.palette[key] = color.upper()
            self._update_swatches()

    def _reset_palette(self) -> None:
        self.palette = dict(PALETTE_DEFAULTS)
        self._update_swatches()

    def _update_swatches(self) -> None:
        for key, (chip, button) in self.swatches.items():
            color = self.palette[key].upper()
            foreground = "#000000" if luminance(color) > 0.179 else "#FFFFFF"
            chip.configure(background=color)
            button.configure(
                text=color, background=color, activebackground=color, foreground=foreground,
                activeforeground=foreground, disabledforeground=foreground,
            )

    def _start(self) -> None:
        if self.busy:
            return
        fields = (
            (self.source, self.source_entry, "请选择可以读取的 MP4 参考视频。"),
            (self.output, self.output_entry, "请选择输出目录，或输入要创建的目录路径。"),
            (self.blender, self.blender_entry, "请选择本机的 Blender 可执行程序。"),
        )
        paths = []
        for variable, entry, error in fields:
            value = variable.get().strip().strip('"')
            if not value:
                messagebox.showerror("检查输入", error, parent=self.root)
                entry.focus_set()
                return
            try:
                paths.append(Path(value).expanduser())
            except (OSError, RuntimeError, ValueError):
                messagebox.showerror("检查输入", error, parent=self.root)
                entry.focus_set()
                return
        source, output, blender = paths
        for valid, (_, entry, error) in zip(
            (source.suffix.lower() == ".mp4" and source.is_file(), not output.exists() or output.is_dir(), blender.is_file()),
            fields,
        ):
            if not valid:
                messagebox.showerror("检查输入", error, parent=self.root)
                entry.focus_set()
                return
        palette = dict(self.palette)
        try:
            validate_palette(palette)
        except ValueError as exc:
            if not self.palette_open:
                self._toggle_palette()
            messagebox.showerror("检查配色", str(exc), parent=self.root)
            return

        self.result = None
        self.error = ""
        self.actions.grid_remove()
        self.error_button.grid_remove()
        self._set_busy(True)
        self._set_status("正在转换", "正在检查环境和输入视频…")
        threading.Thread(target=self._convert, args=(self.events, source, output, blender, palette), daemon=False).start()
        self.root.after(70, self._poll_events)

    @staticmethod
    def _convert(
        events: SimpleQueue[tuple[str, str | ConversionResult]], source: Path, output: Path,
        blender: Path, palette: dict[str, str],
    ) -> None:
        try:
            result = run_conversion(source, output, blender, palette, lambda message: events.put(("progress", message)))
        except Exception as exc:
            events.put(("error", str(exc).strip() or type(exc).__name__))
        else:
            events.put(("done", result))

    def _poll_events(self) -> None:
        last_progress = None
        for _ in range(100):
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "progress":
                last_progress = value
            elif kind == "error":
                self._set_busy(False)
                self.error = value
                self.error_button.grid()
                self._set_status("转换失败", value.splitlines()[0], failed=True)
                return
            else:
                self._set_busy(False)
                self.result = value
                self.actions.grid()
                review = f"待人工复核 {value.review_ranges} 段" if value.review_ranges else "自动检查未标出待复核区段"
                self._set_status("转换完成", f"{review} · {value.archive.name}")
                return
        if last_progress:
            self._set_status("正在转换", last_progress)
        self.root.after(70, self._poll_events)

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = "disabled" if busy else "normal"
        for widget in self.input_widgets:
            widget.configure(state=state)
        self.run_button.configure(state=state, text="转换中…" if busy else "开始转换")
        if busy:
            self.progress.grid()
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def _wrap_detail(self, event: tk.Event) -> None:
        width = max(1, event.width - 4)
        if int(self.detail_label.cget("wraplength") or 0) != width:
            self.detail_label.configure(wraplength=width)

    def _set_status(self, title: str, detail: str, *, failed: bool = False) -> None:
        self.status_label.configure(style="Error.TLabel" if failed else "Status.TLabel")
        self.title.set(title)
        self.detail.set(detail)
        self.detail_label.grid()
        self._fit_height()

    def _fit_height(self, *, shrink: bool = False) -> None:
        self.root.update_idletasks()
        available = self.root.winfo_screenheight() - 90
        height = min(self.root.winfo_reqheight(), available)
        min_width, previous_min_height = self.root.minsize()
        current_height = self.root.winfo_height()
        self.root.minsize(min_width, height)
        if current_height < height or (shrink and height < current_height <= previous_min_height):
            width = max(self.root.winfo_width(), min_width)
            self.root.geometry(f"{width}x{height}")

    def _open_output(self) -> None:
        if self.result:
            self._open_path(self.result.archive.parent)

    def _open_comparison(self) -> None:
        if self.result:
            self._open_path(self.result.comparison)

    def _open_path(self, path: Path) -> None:
        try:
            os.startfile(path)
        except OSError as exc:
            messagebox.showerror("无法打开", f"{path}\n\n{exc}", parent=self.root)

    def _show_error_details(self) -> None:
        dialog = tk.Toplevel(self.root)
        dialog.title("转换错误详情")
        dialog.transient(self.root)
        dialog.geometry("660x360")
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(0, weight=1)
        content = ScrolledText(dialog, wrap="word", font=(FONT, 10), padx=10, pady=8)
        content.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 0))
        content.insert("1.0", self.error)
        content.configure(state="disabled")
        ttk.Button(dialog, text="关闭", command=dialog.destroy).grid(row=1, column=0, sticky="e", padx=10, pady=10)
        dialog.bind("<Escape>", lambda event: dialog.destroy())

    def _close(self) -> None:
        if self.busy and not messagebox.askyesno(
            "转换仍在进行", "关闭窗口后转换会在后台继续，输出目录可查看结果。确定关闭窗口？", parent=self.root
        ):
            return
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    WhiteModelApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
