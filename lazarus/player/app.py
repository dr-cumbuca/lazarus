"""ttkbootstrap interface of the Lazarus player."""
import queue
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, font as tkfont

import numpy as np
import ttkbootstrap as tb
from PIL import Image, ImageTk

from ..io_utils import VIDEO_EXT
from ..pipeline import DEFAULT_WEIGHTS
from ..upscale import ASPECTS, FILTERS, OUTPUTS
from . import capture as C
from .cli import settings_from
from .display import FIT_LABELS, FITS, VIEW_LABELS, VIEWS, ViewState, normalize_region, screen_to_grid
from .engine import list_devices, region_pixels
from .session import Session

BG = "#141618"
SURFACE = "#1B1E21"
BORDER = "#2E3338"
FG = "#E9ECEF"
MUTED = "#A9B0B8"
ACCENT = "#0F766E"
ACCENT_LIGHT = "#5EC4B6"
WARN = "#F2C14E"
ERROR = "#FF8A80"
DRAWER_W = 340
OUTPUT_LABELS = {"native": "Native", "720p": "720p", "1080p": "1080p", "1440p": "1440p (2K)", "2160p": "2160p (4K)"}
SPEEDS = ("0.25", "0.5", "1.0", "2.0", "4.0")


def _theme(name):
    if name:
        return name
    theme_cls = getattr(tb, "Theme", None)
    if theme_cls is not None and hasattr(theme_cls, "register"):
        try:
            theme_cls(name="lazarus", primary=ACCENT, success="#2F855A", info="#2B6CB0", warning="#B7791F",
                      danger="#C53030", neutral="#6B7280", dark={"background": BG, "foreground": FG}).register()
            return "lazarus-dark"
        except Exception:  # noqa: BLE001 - older or different ttkbootstrap
            pass
    return "darkly"


def _icon(name, size=16, color=None):
    fn = getattr(tb, "Icon", None)
    if fn is None:
        return None
    try:
        return fn(name, size=size, color=color)
    except Exception:  # noqa: BLE001
        return None


def _family(candidates, fallback):
    have = {f.lower(): f for f in tkfont.families()}
    return next((have[c.lower()] for c in candidates if c.lower() in have), fallback)


class SeekBar(tk.Canvas):
    def __init__(self, master, on_seek, on_preview=None):
        super().__init__(master, height=24, bg=BG, highlightthickness=0, bd=0, cursor="hand2", takefocus=1)
        self.on_seek, self.on_preview = on_seek, on_preview
        self.value, self.total, self.dragging, self.enabled = 0, 0, False, False
        self.bind("<Configure>", lambda e: self.draw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)

    def _at(self, x):
        w = max(1, self.winfo_width() - 16)
        return int(round(min(max((x - 8) / w, 0), 1) * max(0, self.total - 1)))

    def _press(self, e):
        if self.enabled:
            self.dragging = True
            self._move(e)

    def _move(self, e):
        if self.dragging:
            self.value = self._at(e.x)
            self.draw()
            if self.on_preview:
                self.on_preview(self.value)

    def _release(self, e):
        if self.dragging:
            self.dragging = False
            self.on_seek(self._at(e.x))

    def set(self, value, total):
        self.total = total
        if not self.dragging:
            self.value = value
        self.draw()

    def draw(self):
        self.delete("all")
        w, y = self.winfo_width(), 12
        self.create_line(8, y, w - 8, y, fill=BORDER, width=4, capstyle="round")
        if self.enabled and self.total > 0:
            x = 8 + (w - 16) * (self.value / max(1, self.total - 1))
            self.create_line(8, y, x, y, fill=ACCENT_LIGHT, width=4, capstyle="round")
            self.create_oval(x - 6, y - 6, x + 6, y + 6, fill=FG, outline="")


class PlayerApp:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.settings = settings_from(args)
        self.devices = list_devices()
        if self.settings.device is None:
            self.settings = self.settings.but(device=self.devices[0][1])
        self.session = Session(self.settings, args.snapshot_dir)
        self.view = ViewState(view=args.view, fit=args.fit, region=self.settings.region,
                              region_active=bool(self.settings.region))
        self.region = self.settings.region
        self.frame = None
        self.composed = None
        self.photo = None
        self.playing = False
        self.count, self.fps, self.index = 0, 60.0, 0
        self.capturing = False
        self.drawer_open = False
        self.fullscreen = False
        self.selecting = False
        self.drag = None
        self.exporting = False
        self.recording = False
        self.capture_devices = []
        self.overlay_job = None
        self.last_stats = 0.0
        self.closing = False
        self._fonts()
        self._styles()
        self._build()
        self._bind()
        self.session.start()
        self.refresh_captures(args.capture, args.mode)
        if args.video:
            self.session.send("open", args.video)
        if args.capture:
            self.start_capture()
        if args.fullscreen:
            root.after(400, self.toggle_fullscreen)
        self._tick()

    # ------------------------------------------------------------------ look
    def _fonts(self):
        default = tkfont.nametofont("TkDefaultFont").actual("family")
        body = _family(["Fira Sans", "Cantarell", "Noto Sans", "Segoe UI", "DejaVu Sans", "Nimbus Sans L",
                        "Helvetica"], default)
        mono = _family(["Fira Mono", "DejaVu Sans Mono", "Consolas", "Menlo", "Nimbus Mono L", "Courier"],
                       tkfont.nametofont("TkFixedFont").actual("family"))
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            tkfont.nametofont(name).configure(family=body, size=10)
        self.f_body = (body, 10)
        self.f_small = (body, 9)
        self.f_head = (body, 11, "bold")
        self.f_title = (body, 14, "bold")
        self.f_mono = (mono, 9)

    def _styles(self):
        st = self.root.style
        st.configure("Muted.TLabel", foreground=MUTED, font=self.f_small)
        st.configure("Head.TLabel", foreground=FG, font=self.f_head)
        st.configure("Stats.TLabel", foreground=MUTED, font=self.f_mono)
        st.configure("Time.TLabel", foreground=MUTED, font=self.f_mono)
        for name in ("secondary.Outline.TButton", "Outline.secondary.TButton"):
            st.configure(name, foreground=FG)
            st.map(name, foreground=[("disabled", MUTED), ("!disabled", FG)])

    def _button(self, parent, text, command, icon=None, style="secondary-outline", tip=None, **kw):
        img = _icon(icon, 16, "#FFFFFF" if style == "primary" else FG) if icon else None
        opts = dict(text=text, command=command, bootstyle=style, cursor="hand2", **kw)
        if img is not None:
            opts.update(image=img, compound="left")
            opts["text"] = " " + text if text else ""
        b = tb.Button(parent, **opts)
        if tip and hasattr(tb, "ToolTip"):
            try:
                tb.ToolTip(b, text=tip)
            except Exception:  # noqa: BLE001
                pass
        return b

    def _set_button(self, b, text, icon=None, primary=False):
        img = _icon(icon, 16, "#FFFFFF" if primary else FG) if icon else None
        if img is not None:
            b.configure(image=img, text=" " + text, compound="left")
        else:
            b.configure(text=text)

    # ------------------------------------------------------------------ layout
    def _build(self):
        r = self.root
        self.body = tb.Frame(r)
        self.body.pack(fill="both", expand=True)
        self.stage = tk.Frame(self.body, bg="#000000", highlightthickness=0)
        self.stage.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(self.stage, bg="#000000", highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.empty_id = self.canvas.create_text(0, 0, text="Open a video or start a capture device",
                                                fill=MUTED, font=self.f_title)
        self.notice = tk.Label(self.stage, text="", bg=SURFACE, fg=FG, font=self.f_small, padx=10, pady=5)
        self.notice_job = None
        self.overlay = tk.Label(self.stage, text="", bg=SURFACE, fg=FG, font=self.f_small, padx=12, pady=6)

        self.drawer = tb.Frame(self.body, width=DRAWER_W)
        self.drawer.pack_propagate(False)
        self._build_drawer(self.drawer)

        self.bar_wrap = tk.Frame(r, bg=BORDER)
        self.bar_wrap.pack(fill="x", side="bottom", before=self.body)
        bar = tb.Frame(self.bar_wrap, padding=(12, 8))
        bar.pack(fill="x", pady=(1, 0))
        self.bar = bar

        self.open_btn = self._button(bar, "Open", self._open_menu, "folder2-open", tip="Open a source (Ctrl+O)")
        self.open_btn.pack(side="left")
        self.open_menu = tk.Menu(r, tearoff=0, bg=SURFACE, fg=FG, activebackground=ACCENT, activeforeground="#FFFFFF",
                                 bd=0, relief="flat")
        self.open_menu.add_command(label="Video file...", command=self.open_video, accelerator="Ctrl+O")
        self.open_menu.add_command(label="Folder of frames...", command=self.open_folder)
        self.open_menu.add_command(label="Capture device", command=self._open_capture)

        self.play_btn = self._button(bar, "Play", self.play_pause, "play-fill", "primary", tip="Play or pause (Space)",
                                     width=7)
        self.play_btn.pack(side="left", padx=(8, 8))
        self.seek = SeekBar(bar, self.seek_to, self._show_position)
        self.seek.pack(side="left", fill="x", expand=True)
        self.pos_lbl = tb.Label(bar, text="--:--", style="Time.TLabel", width=13, anchor="e")
        self.pos_lbl.pack(side="left", padx=(8, 12))

        self.view_var = tk.StringVar(value=VIEW_LABELS[self.view.view])
        self.view_box = tb.Combobox(bar, textvariable=self.view_var, values=[VIEW_LABELS[v] for v in VIEWS],
                                    state="readonly", width=12)
        self.view_box.pack(side="left")
        self.view_box.bind("<<ComboboxSelected>>", self._view_changed)
        self.settings_btn = self._button(bar, "Settings", self.toggle_drawer, "sliders", tip="Settings (S)")
        self.settings_btn.pack(side="left", padx=(8, 0))
        self.fs_btn = self._button(bar, "Fullscreen", self.toggle_fullscreen, "fullscreen", tip="Fullscreen (F or F11)")
        self.fs_btn.pack(side="left", padx=(8, 0))

    def _section(self, parent, title, first=False):
        if not first:
            tb.Separator(parent).pack(fill="x", pady=(14, 10))
        tb.Label(parent, text=title, style="Head.TLabel").pack(anchor="w", pady=(0, 6))
        box = tb.Frame(parent)
        box.pack(fill="x")
        box.columnconfigure(1, weight=1)
        box.row = 0
        return box

    def _row(self, box, label, widget_factory):
        tb.Label(box, text=label, style="Muted.TLabel").grid(row=box.row, column=0, sticky="w", padx=(0, 10), pady=3)
        w = widget_factory(box)
        w.grid(row=box.row, column=1, sticky="ew", pady=3)
        box.row += 1
        return w

    def _full(self, box, widget_factory, pady=3):
        w = widget_factory(box)
        w.grid(row=box.row, column=0, columnspan=2, sticky="ew", pady=pady)
        box.row += 1
        return w

    def _choice(self, box, label, values, current, callback, labels=None, editable=False):
        labels = labels or {}
        shown = [labels.get(v, v) for v in values]
        back = dict(zip(shown, values))
        var = tk.StringVar(value=labels.get(current, current))
        cb = self._row(box, label, lambda p: tb.Combobox(p, textvariable=var, values=shown,
                                                         state="normal" if editable else "readonly", width=16))

        def fire(_e=None):
            v = var.get()
            callback(back.get(v, v))
            cb.selection_clear()
        cb.bind("<<ComboboxSelected>>", fire)
        if editable:
            cb.bind("<Return>", fire)
        cb.var = var
        cb.show = lambda v: var.set(labels.get(v, v))
        return cb

    def _check(self, box, text, value, callback):
        var = tk.BooleanVar(value=value)
        c = self._full(box, lambda p: tb.Checkbutton(p, text=text, variable=var, command=lambda: callback(var.get())))
        c.var = var
        return c

    def _build_drawer(self, d):
        s = self.settings
        head = tb.Frame(d, padding=(16, 12, 12, 4))
        head.pack(fill="x")
        tb.Label(head, text="Settings", font=self.f_title).pack(side="left")
        self._button(head, "Close", self.toggle_drawer).pack(side="right")
        tabs = tb.Notebook(d)
        tabs.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        self.tabs = tabs
        pages = []
        for name in ("Image", "Source", "Tools"):
            sf = tb.ScrolledFrame(tabs, padding=(10, 12), auto_hide=True)
            tabs.add(getattr(sf, "container", sf), text=name)
            pages.append(sf)
        image, source, tools = pages

        b = self._section(image, "Output", True)
        self.out_box = self._choice(b, "Resolution", OUTPUTS, s.output, lambda v: self.update(output=v), OUTPUT_LABELS)
        self.aspect_box = self._choice(b, "Aspect", ASPECTS, s.aspect, lambda v: self.update(aspect=v))
        self.filter_box = self._choice(b, "Filter", FILTERS, s.filter, lambda v: self.update(filter=v),
                                       {"nearest": "Nearest", "sharp-bilinear": "Sharp bilinear"})
        self._choice(b, "Fullscreen", FITS, self.view.fit, lambda v: self._set_view(fit=v), FIT_LABELS)
        self.out_info = self._full(b, lambda p: tb.Label(p, style="Muted.TLabel", wraplength=280, justify="left"))
        self._describe_output()

        b = self._section(image, "Restoration")
        self._choice(b, "Pipeline", ("plain", "palette"), s.pipeline, lambda v: self.update(pipeline=v),
                     {"plain": "Plain", "palette": "Palette"})
        self._choice(b, "Scene mode", ("scene", "window"), s.scene_mode, lambda v: self.update(scene_mode=v),
                     {"scene": "Scene", "window": "Window"})
        self.window_var = tk.StringVar(value=str(s.window))
        sp = self._row(b, "Window", lambda p: tb.Spinbox(p, from_=1, to=64, textvariable=self.window_var, width=8,
                                                         command=self._window_changed))
        sp.bind("<Return>", lambda e: self._window_changed())
        sp.bind("<FocusOut>", lambda e: self._window_changed())
        self._choice(b, "Level grid", ("round", "bits", "auto"), s.grid, lambda v: self.update(grid=v),
                     {"round": "Round", "bits": "Bits", "auto": "Auto"})
        self._check(b, "Post filter", s.post_filter, lambda v: self.update(post_filter=v))
        self._check(b, "Resample other sizes to 512x240", s.resample, lambda v: self.update(resample=v))

        b = self._section(image, "Region")
        self._full(b, lambda p: tb.Label(p, style="Muted.TLabel", wraplength=280, justify="left",
                                         text="Drag over the picture after pressing Select, or drag on the input "
                                              "panel in Side by side."))
        self.region_chk = self._check(b, "Apply only inside the region", True, lambda v: self._apply_region())
        row = self._full(b, tb.Frame)
        self._button(row, "Select", self.begin_select, "bounding-box").pack(side="left")
        self._button(row, "Clear", self.clear_region).pack(side="left", padx=(6, 0))
        self.region_lbl = self._full(b, lambda p: tb.Label(p, style="Muted.TLabel"))
        self._describe_region()

        b = self._section(source, "Capture device", True)
        self.cap_box = self._full(b, lambda p: tb.Combobox(p, state="readonly"))
        self.cap_box.bind("<<ComboboxSelected>>", lambda e: self._capture_modes())
        self.mode_box = self._row(b, "Mode", lambda p: tb.Combobox(p, width=16))
        row = self._full(b, tb.Frame)
        self.cap_btn = self._button(row, "Start capture", self.toggle_capture, "camera-video", "primary")
        self.cap_btn.pack(side="left")
        self._button(row, "Refresh", lambda: self.refresh_captures(), "arrow-clockwise").pack(side="left", padx=(6, 0))
        row = self._full(b, tb.Frame)
        self._button(row, "Simulate from file...", self.simulate_capture).pack(side="left")

        b = self._section(source, "Active area crop")
        self.crop_vars = {}
        grid = self._full(b, tb.Frame)
        for i, (k, label) in enumerate((("x0", "Left"), ("x1", "Right"), ("y0", "Top"), ("y1", "Bottom"))):
            cell = tb.Frame(grid)
            cell.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, 8), pady=2)
            grid.columnconfigure(i % 2, weight=1)
            tb.Label(cell, text=label, style="Muted.TLabel").pack(anchor="w")
            v = tk.StringVar()
            self.crop_vars[k] = v
            sb = tb.Spinbox(cell, from_=-400, to=4000, increment=0.5, textvariable=v, width=10,
                            command=self._crop_changed)
            sb.pack(fill="x")
            sb.bind("<Return>", lambda e: self._crop_changed())
            sb.bind("<FocusOut>", lambda e: self._crop_changed())
        self.crop_lbl = self._full(b, lambda p: tb.Label(p, style="Muted.TLabel", wraplength=280))
        self._full(b, lambda p: self._button(p, "Calibrated default", lambda: self.session.send("crop", None)))
        self._show_crop(tuple(self.args.crop) if self.args.crop else C.default_crop(1280, 720))

        b = self._section(source, "Playback")
        self._choice(b, "Speed", SPEEDS, "1.0", self._speed_changed, {v: f"{v}x" for v in SPEEDS}, editable=True)
        self._check(b, "Loop video", False, lambda v: setattr(self.session, "loop", v))
        row = self._full(b, tb.Frame)
        self._button(row, "Previous frame", lambda: self.step(-1)).pack(side="left")
        self._button(row, "Next frame", lambda: self.step(1)).pack(side="left", padx=(6, 0))

        b = self._section(tools, "Model", True)
        self.device_box = self._choice(b, "Device", [dv for _, dv in self.devices], s.device, lambda v: self.update(device=v),
                     {dv: lb.replace("NVIDIA GeForce ", "") for lb, dv in self.devices})
        weights_dir = DEFAULT_WEIGHTS.parent
        self.weight_files = sorted(weights_dir.glob("*.pt")) if weights_dir.is_dir() else []
        current = Path(s.weights) if s.weights else DEFAULT_WEIGHTS
        if current not in self.weight_files:
            self.weight_files.append(current)
        self.weights_box = self._choice(b, "Weights", [str(p) for p in self.weight_files], str(current),
                                        lambda v: self.update(weights=v), {str(p): p.name for p in self.weight_files})
        self._full(b, lambda p: self._button(p, "Load other weights...", self.choose_weights))

        b = self._section(tools, "Save")
        self._full(b, lambda p: self._button(p, "Snapshot", self.snapshot, "camera", tip="Save the current frame (Ctrl+S)"))
        self.export_btn = self._full(b, lambda p: self._button(p, "Export output...", self.toggle_export, "download"))
        self.record_btn = self._full(b, lambda p: self._button(p, "Record capture", self.toggle_record, "record-circle"))

        b = self._section(tools, "Performance")
        self.stats_lbl = self._full(b, lambda p: tb.Label(p, text="No frames yet.", style="Stats.TLabel",
                                                          justify="left", wraplength=290))
        self._full(b, lambda p: self._button(p, "Reset statistics", lambda: self.session.send("reset_stats")))

        b = self._section(tools, "Shortcuts")
        keys = "\n".join(f"{k:<11}{v}" for k, v in (
            ("Space", "play or pause"), ("Left/Right", "previous or next frame"), ("F, F11", "fullscreen"),
            ("Esc", "leave fullscreen or close"), ("V", "next view"), ("S", "settings"),
            ("Ctrl+O", "open video"), ("Ctrl+S", "snapshot")))
        self._full(b, lambda p: tb.Label(p, text=keys, style="Stats.TLabel", justify="left"))

    def _bind(self):
        r = self.root
        r.bind("<space>", self._key(self.play_pause))
        r.bind("<Right>", self._key(lambda: self.step(1)))
        r.bind("<Left>", self._key(lambda: self.step(-1)))
        r.bind("<f>", self._key(self.toggle_fullscreen))
        r.bind("<F11>", lambda e: self.toggle_fullscreen())
        r.bind("<Escape>", lambda e: self.escape())
        r.bind("<s>", self._key(self.toggle_drawer))
        r.bind("<v>", self._key(self.next_view))
        r.bind("<Control-o>", lambda e: self.open_video())
        r.bind("<Control-s>", lambda e: self.snapshot())
        for b in (self.open_btn, self.play_btn, self.settings_btn, self.fs_btn, self.view_box):
            b.bind("<space>", self._key(self.play_pause))
            b.bind("<Left>", self._key(lambda: self.step(-1)))
            b.bind("<Right>", self._key(lambda: self.step(1)))
        r.protocol("WM_DELETE_WINDOW", self.close)
        c = self.canvas
        c.bind("<Configure>", self._resized)
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._motion)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Double-Button-1>", lambda e: None if self.selecting else self.toggle_fullscreen())
        c.bind("<Motion>", lambda e: self._poke_overlay())

    def _key(self, fn):
        def handler(e):
            cls = e.widget.winfo_class() if hasattr(e.widget, "winfo_class") else ""
            if cls in ("TEntry", "TSpinbox", "Entry", "Spinbox", "Text"):
                return None
            if cls == "TCombobox" and str(e.widget.cget("state")) != "readonly":
                return None
            fn()
            return "break"
        return handler

    # ------------------------------------------------------------------ state
    def update(self, **kw):
        new = self.settings.but(**kw)
        if new == self.settings:
            return
        self.settings = new
        self.session.send("settings", new)
        self._describe_output()

    def _set_view(self, **kw):
        self.view = replace(self.view, **kw)
        self.session.set_view(self.view)

    def _describe_output(self):
        from ..upscale import output_geometry
        s = self.settings
        if s.output == "native":
            text = "Native picture fitted to the window with the chosen aspect and filter."
        else:
            g = output_geometry(224, 256, s.output, s.aspect)
            text = f"{g['canvas_w']}x{g['canvas_h']} canvas, picture {g['width']}x{g['height']} ({g['scale']}x)."
        self.out_info.configure(text=text)

    def _describe_region(self):
        if not self.region:
            self.region_lbl.configure(text="Whole frame")
        else:
            x0, y0, x1, y1 = region_pixels(self.region)
            self.region_lbl.configure(text=f"{(x1 - x0) // 2}x{y1 - y0} native pixels at ({x0 // 2}, {y0})")

    def _window_changed(self):
        try:
            v = int(self.window_var.get())
        except ValueError:
            self.window_var.set(str(self.settings.window))
            self.notify("Window must be a whole number", error=True)
            return
        v = max(1, min(64, v))
        self.window_var.set(str(v))
        self.update(window=v)

    def _speed_changed(self, v):
        try:
            speed = float(str(v).rstrip("x"))
            if speed <= 0:
                raise ValueError
        except ValueError:
            self.notify("Speed must be a positive number", error=True)
            return
        self.session.speed = speed

    def notify(self, text, error=False, ms=3500):
        if self.notice_job:
            self.root.after_cancel(self.notice_job)
        self.notice.configure(text=text, fg=ERROR if error else FG)
        self.notice.place(relx=0.5, y=12, anchor="n")
        self.notice.lift()
        self.notice_job = self.root.after(ms, self.notice.place_forget)

    # ------------------------------------------------------------------ sources
    def _open_menu(self):
        b = self.open_btn
        self.open_menu.tk_popup(b.winfo_rootx(), b.winfo_rooty() - 80)

    def _open_capture(self):
        self.show_drawer(1)

    def open_video(self):
        pattern = " ".join("*" + e for e in VIDEO_EXT)
        p = filedialog.askopenfilename(parent=self.root, title="Open video",
                                       filetypes=[("Video", pattern), ("All files", "*")])
        if p:
            self.session.send("open", p)

    def open_folder(self):
        p = filedialog.askdirectory(parent=self.root, title="Open folder of frames")
        if p:
            self.session.send("open", p)

    def choose_weights(self):
        p = filedialog.askopenfilename(parent=self.root, title="Load weights", initialdir=str(DEFAULT_WEIGHTS.parent),
                                       filetypes=[("Weights", "*.pt *.pth"), ("All files", "*")])
        if p:
            self.update(weights=p)
            self.weights_box.var.set(Path(p).name)

    def refresh_captures(self, device=None, mode=None):
        self.capture_devices = C.list_capture_devices()
        if device and device != "auto" and not str(device).startswith("/dev/video"):
            self.capture_devices.append({"device": str(device), "name": "simulated: " + Path(device).name,
                                         "bus": "", "modes": [], "warning": None})
        labels = [f"{c['device']} - {c['name']}" if c["modes"] else c["name"] for c in self.capture_devices]
        self.cap_box.configure(values=labels or ["No capture device found"])
        i = next((j for j, c in enumerate(self.capture_devices) if device and c["device"] == device), 0)
        self.cap_box.current(i)
        self._capture_modes(mode)

    def _selected_capture(self):
        i = self.cap_box.current()
        return self.capture_devices[i] if 0 <= i < len(self.capture_devices) else None

    def _capture_modes(self, mode=None):
        c = self._selected_capture()
        modes = c["modes"] if c else C.COMMON_MODES
        self.mode_box.configure(values=[C.mode_label(m) for m in modes])
        self.mode_box.set(mode or (C.mode_label(C.preferred_mode(modes)) if modes else ""))

    def simulate_capture(self):
        p = filedialog.askopenfilename(parent=self.root, title="Simulate a capture device from a video")
        if p:
            self.refresh_captures(p)
            self.start_capture()

    def toggle_capture(self):
        if self.capturing:
            self.session.send("stop_capture")
        else:
            self.start_capture()

    def start_capture(self):
        c = self._selected_capture()
        if c is None:
            self.show_drawer(1)
            self.notify("No capture device found. Connect one and press Refresh.", error=True, ms=5000)
            return
        mode = None
        if c["modes"]:
            try:
                mode = C.parse_mode(self.mode_box.get())
            except ValueError as e:
                self.notify(str(e), error=True)
                return
        crop, self.args.crop = self.args.crop, None
        self.notify(f"Starting {c['name']}...")
        self.session.send("capture", c["device"], mode, self.args.simulate, not self.args.no_pace, crop)

    def _show_crop(self, crop):
        self.crop = tuple(crop)
        for k, v in zip(("x0", "x1", "y0", "y1"), crop):
            self.crop_vars[k].set(f"{v:.2f}")
        g = C.crop_geometry(crop)
        self.crop_lbl.configure(text=f"One native pixel = {g['ax']:.3f} x {g['ay']:.3f} capture pixels")

    def _crop_changed(self):
        try:
            crop = tuple(float(self.crop_vars[k].get().replace(",", ".")) for k in ("x0", "x1", "y0", "y1"))
        except ValueError:
            self.notify("Crop values must be numbers", error=True)
            return
        if not C.valid_crop(crop):
            self.notify("Crop must be at least 16 pixels wide and high", error=True)
            return
        if any(abs(a - b) > 0.005 for a, b in zip(crop, self.crop)):
            self._show_crop(crop)
            self.session.send("crop", crop)

    # ------------------------------------------------------------------ transport
    def play_pause(self):
        if self.capturing:
            return
        if not self.count and self.frame is None:
            self.open_video()
            return
        self.session.send("play", not self.playing)

    def seek_to(self, i):
        if self.count:
            self.session.send("seek", i)

    def step(self, d):
        if self.count and not self.capturing:
            if self.playing:
                self.session.send("play", False)
            self.session.send("seek", max(0, min(self.index + d, self.count - 1)))

    def _show_position(self, i):
        def t(n):
            s = int(n / (self.fps or 60))
            return f"{s // 60:02d}:{s % 60:02d}"
        self.pos_lbl.configure(text=f"{t(i)} / {t(self.count)}")

    # ------------------------------------------------------------------ views
    def _view_changed(self, _e=None):
        back = {v: k for k, v in VIEW_LABELS.items()}
        self.set_view_mode(back[self.view_var.get()])
        self.view_box.selection_clear()
        self.canvas.focus_set()

    def set_view_mode(self, v):
        if v == "capture-crop" and not self.capturing:
            self.notify("Capture crop is available while a capture is running")
        self.view_var.set(VIEW_LABELS[v])
        self._set_view(view=v)

    def next_view(self):
        views = [v for v in VIEWS if v != "capture-crop" or self.capturing]
        i = views.index(self.view.view) if self.view.view in views else 0
        self.set_view_mode(views[(i + 1) % len(views)])

    def show_drawer(self, tab=None):
        if self.fullscreen:
            self.toggle_fullscreen()
        if not self.drawer_open:
            self.drawer.pack(side="right", fill="y", before=self.stage)
            self.drawer_open = True
            self.last_stats = 0
        if tab is not None:
            self.tabs.select(tab)

    def toggle_drawer(self):
        if self.drawer_open:
            self.drawer.pack_forget()
            self.drawer_open = False
        else:
            self.show_drawer()

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.bar_wrap.pack_forget()
            if self.drawer_open:
                self.drawer.pack_forget()
            self.windowed_geometry = None
            geometry = self.root.geometry()
            self.root.attributes("-fullscreen", True)
            self.root.after(300, lambda: self._ensure_fullscreen(geometry))
            self._poke_overlay(force=True)
        else:
            self.root.attributes("-fullscreen", False)
            if getattr(self, "windowed_geometry", None):
                self.root.geometry(self.windowed_geometry)
                self.windowed_geometry = None
            self.overlay.place_forget()
            self.canvas.configure(cursor="")
            self.bar_wrap.pack(fill="x", side="bottom", before=self.body)
            if self.drawer_open:
                self.drawer.pack(side="right", fill="y", before=self.stage)
        self._set_view(fullscreen=self.fullscreen)
        self.canvas.focus_set()

    def _ensure_fullscreen(self, geometry):
        """Fallback for X servers without a window manager, where the fullscreen attribute is ignored."""
        if not self.fullscreen:
            return
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        if self.root.winfo_width() < sw or self.root.winfo_height() < sh:
            self.windowed_geometry = geometry
            self.root.geometry(f"{sw}x{sh}+0+0")

    def _poke_overlay(self, force=False):
        if not self.fullscreen:
            return
        s = self.settings
        what = OUTPUT_LABELS[s.output] + f"  {s.aspect}"
        self.overlay.configure(text=f"{what}    Space: play/pause    Esc: exit")
        self.overlay.place(relx=0.5, rely=1.0, y=-24, anchor="s")
        self.overlay.lift()
        self.canvas.configure(cursor="")
        if self.overlay_job:
            self.root.after_cancel(self.overlay_job)
        self.overlay_job = self.root.after(2000, self._hide_overlay)

    def _hide_overlay(self):
        self.overlay.place_forget()
        if self.fullscreen:
            self.canvas.configure(cursor="none")

    def escape(self):
        if self.selecting or self.drag:
            self.selecting, self.drag = False, None
            self.canvas.delete("drag")
            self.canvas.configure(cursor="")
        elif self.fullscreen:
            self.toggle_fullscreen()
        elif self.drawer_open:
            self.toggle_drawer()

    # ------------------------------------------------------------------ region and split
    def begin_select(self):
        if self.composed is None or not self.composed.panels:
            self.notify("Open a video first")
            return
        self.selecting = True
        self.canvas.configure(cursor="crosshair")
        self.notify("Drag a rectangle over the picture")

    def clear_region(self):
        self.region = None
        self._apply_region()

    def _apply_region(self):
        active = bool(self.region) and self.region_chk.var.get()
        self._set_view(region=self.region, region_active=active)
        self.update(region=self.region if active else None)
        self._describe_region()

    def _panel_at(self, x, y):
        if self.composed is None:
            return None
        for i, p in enumerate(self.composed.panels):
            if p[0] <= x <= p[0] + p[2] and p[1] <= y <= p[1] + p[3]:
                return i, p
        return None

    def _press(self, e):
        self.canvas.focus_set()
        if self.fullscreen:
            return
        hit = self._panel_at(e.x, e.y)
        if hit is None:
            return
        i, p = hit
        if self.selecting or (self.view.view in ("side-by-side", "difference") and i == 0):
            self.drag = (p, e.x, e.y)
        elif self.view.view == "split":
            self._split_to(e.x)

    def _split_to(self, x):
        p = self.composed.panels[0]
        self._set_view(split=min(max((x - p[0]) / p[2], 0.0), 1.0))

    def _motion(self, e):
        if self.drag:
            p, x0, y0 = self.drag
            x1 = min(max(e.x, p[0]), p[0] + p[2])
            y1 = min(max(e.y, p[1]), p[1] + p[3])
            self.canvas.delete("drag")
            self.canvas.create_rectangle(x0, y0, x1, y1, outline=ACCENT_LIGHT, width=2, tags="drag")
        elif self.view.view == "split" and not self.fullscreen and self.composed and self.composed.panels:
            self._split_to(e.x)

    def _release(self, e):
        if not self.drag:
            return
        p, x0, y0 = self.drag
        self.drag = None
        self.selecting = False
        self.canvas.delete("drag")
        self.canvas.configure(cursor="")
        r = normalize_region(screen_to_grid(x0, y0, p), screen_to_grid(e.x, e.y, p))
        if r:
            self.region = r
            self._apply_region()

    # ------------------------------------------------------------------ saving
    def snapshot(self):
        self.session.send("snapshot")

    def toggle_export(self):
        if self.exporting:
            self.session.send("export", None)
            return
        p = filedialog.asksaveasfilename(parent=self.root, title="Export output", defaultextension=".mp4",
                                         filetypes=[("MP4 video", "*.mp4")])
        if p:
            self.session.send("export", p)

    def toggle_record(self):
        self.session.send("record", not self.recording)

    # ------------------------------------------------------------------ loop
    def _resized(self, e):
        self.canvas.coords(self.empty_id, e.width // 2, e.height // 2)
        self._set_view(size=(e.width, e.height))

    def _handle(self, kind, value):
        if kind == "status":
            self.notify(value)
        elif kind == "error":
            self.notify(value, error=True, ms=6000)
        elif kind == "ready":
            self.notice.place_forget()
        elif kind == "settings":
            self.settings = value
            self.device_box.show(value.device)
            self.weights_box.var.set(Path(value.weights or DEFAULT_WEIGHTS).name)
        elif kind == "opened":
            self.count, self.fps = value["count"], value["fps"]
            self.seek.enabled = self.count > 0
            self.seek.set(0, self.count)
            self.root.title(f"Lazarus Player - {Path(value['path']).name}")
            self._set_playing(False)
            if self.args.autoplay:
                self.args.autoplay = False
                self.session.send("play", True)
        elif kind == "playing":
            self._set_playing(value)
        elif kind == "capture":
            self.capturing = value is not None
            if value:
                self.count = 0
                self.seek.enabled = False
                self.seek.set(0, 0)
                self._set_playing(False)
                self.play_btn.state(["disabled"])
                self._set_button(self.cap_btn, "Stop capture", "stop-fill", True)
                self.root.title(f"Lazarus Player - {value['label']}")
                a = value["actual"]
                self.notify(f"Capturing {a[0]} {a[1]}x{a[2]} at {a[3]:g} fps")
            else:
                self.play_btn.state(["!disabled"])
                self._set_button(self.cap_btn, "Start capture", "camera-video", True)
                self.root.title("Lazarus Player")
        elif kind == "crop":
            self._show_crop(value)
        elif kind == "recording":
            self.recording = value is not None
            self._set_button(self.record_btn, "Stop recording" if value else "Record capture", "record-circle")
            if value:
                self.notify(f"Recording to {value}")
        elif kind == "exporting":
            self.exporting = value is not None
            self._set_button(self.export_btn, "Stop export" if value else "Export output...", "download")
            if value:
                self.notify("Exporting while the video plays")
        elif kind == "snapshot":
            self.notify(f"Snapshot saved: {value}")

    def _set_playing(self, on):
        self.playing = on
        self._set_button(self.play_btn, "Pause" if on else "Play", "pause-fill" if on else "play-fill", True)

    def _draw(self, frame, composed):
        self.frame, self.composed = frame, composed
        img = composed.image
        h, w = img.shape[:2]
        pil = Image.fromarray(np.ascontiguousarray(img))
        if self.photo is not None and self.photo.width() == w and self.photo.height() == h:
            self.photo.paste(pil)
        else:
            self.photo = ImageTk.PhotoImage(pil)
            self.canvas.itemconfigure(self.img_id, image=self.photo)
        self.canvas.coords(self.img_id, *composed.offset)
        self.canvas.itemconfigure(self.empty_id, state="hidden")
        self.canvas.delete("label")
        for x, y, text in composed.labels:
            t = self.canvas.create_text(x + 6, y + 3, text=text, anchor="nw", fill=FG, font=self.f_small, tags="label")
            x0, y0, x1, y1 = self.canvas.bbox(t)
            bg = self.canvas.create_rectangle(x0 - 6, y0 - 3, x1 + 6, y1 + 3, fill=SURFACE, outline="", tags="label")
            self.canvas.tag_lower(bg, t)
        self.canvas.tag_raise("drag")
        self.index = frame.index
        if self.capturing:
            self.pos_lbl.configure(text="LIVE")
        elif self.count:
            self.seek.set(frame.index, self.count)
            if not self.seek.dragging:
                self._show_position(frame.index)

    def _refresh_stats(self):
        st = self.session.stats()
        if not st:
            return
        lines = [f"Device     {st['device']} {st['precision']}"]
        if self.frame is not None:
            fh, fw = self.frame.final.shape[:2]
            lines.append(f"Output     {fw}x{fh}")
            if self.count:
                lines.append(f"Frame      {self.index + 1}/{self.count} at {self.fps:g} fps")
        m = st.get("model")
        if m:
            lines += [f"Inference  {m['current']:.1f} ms",
                      f"Mean       {m['mean']:.1f} ms  p95 {m['p95']:.1f}",
                      f"Range      {m['min']:.1f} - {m['max']:.1f} ms",
                      f"Pre        {m['pre']:.2f} ms",
                      f"Post       {m['post']:.2f} ms",
                      f"Scale      {m['scale']:.2f} ms",
                      f"Model fps  {m['model_fps']:.1f}",
                      f"Total fps  {m['pipeline_fps']:.1f}",
                      f"Samples    {m['n']}"]
        c = st.get("capture")
        if c:
            a = c["actual"]
            lines += ["", f"Capture    {a[0]} {a[1]}x{a[2]}@{a[3]:g}",
                      f"Input fps  {c['capture_fps']:.1f}",
                      f"Output fps {c['inference_fps']:.1f}",
                      f"Latency    {c['latency_ms']:.1f} ms  p95 {c['latency_p95']:.1f}",
                      f"Dropped    {c['dropped']}/{c['read']}"]
            if c["error"]:
                lines.append(f"Error      {c['error']}")
        self.stats_lbl.configure(text="\n".join(lines))

    def _tick(self):
        if self.closing:
            return
        try:
            while True:
                self._handle(*self.session.events.get_nowait())
        except queue.Empty:
            pass
        item = self.session.take()
        if item is not None:
            try:
                self._draw(*item)
            except Exception as e:  # noqa: BLE001
                self.notify(f"Display error: {e}", error=True)
        now = time.monotonic()
        if self.drawer_open and now - self.last_stats > 0.5:
            self.last_stats = now
            self._refresh_stats()
        self.root.after(8, self._tick)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.session.stop()
        self.root.destroy()


def screenshot(root, path, app=None):
    """Save the window; where screen capture is unavailable (Wayland), save the rendered picture instead."""
    root.update()
    x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
    from PIL import ImageGrab
    try:
        img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        if img.convert("L").getextrema()[1] > 0:
            img.save(path)
            return "window"
    except OSError:
        pass
    if app is not None and app.composed is not None:
        Image.fromarray(app.composed.image).save(path)
        return "picture"
    return None


def create(args):
    root = tb.Window(title="Lazarus Player", themename=_theme(args.theme))
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = min(1280, sw - 40), min(800, sh - 80)
    root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2)}")
    root.minsize(min(860, w), min(480, h))
    return root, PlayerApp(root, args)


def run(args):
    if args.screenshot:
        args.autoplay = True
    root, app = create(args)
    if args.screenshot:
        ms = int(max(3, args.seconds if args.capture else 3) * 1000)
        root.after(ms, lambda: print("[screenshot]", screenshot(root, args.screenshot, app), args.screenshot))
        root.after(ms + 500, app.close)
    root.mainloop()
