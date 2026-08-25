from __future__ import annotations

import threading
from collections import Counter, deque
from typing import Any

import cv2
import tkinter as tk
import tkinter.font as tkfont
from PIL import Image, ImageTk
from tkinter import messagebox, ttk

from sign_language_app.application.recognition_facade import RecognitionFacade
from sign_language_app.domain.events import (
    CAMERA_OPENED,
    ENGINE_LOADING,
    ENGINE_STOPPED,
    ENGINE_VERIFIED,
    ERROR_OCCURRED,
    FRAME_UPDATED,
    SIGN_DETECTED,
)
from sign_language_app.presentation.desktop.event_bridge import DesktopEventBridge


class ArchitectedDesktopApp:
    """Tkinter presentation adapter using only ``RecognitionFacade``.

    The desktop presentation no longer constructs or polls the frozen engine,
    parses the Sinhala label JSON, or runs edge-tts/pygame itself.

    Worker-thread application events are marshalled through DesktopEventBridge
    and applied to Tk widgets only from the Tk main thread.
    """

    BG = "#FFF9EF"
    SURFACE = "#FFFDF8"
    CARD = "#FFFEFB"
    TEXT = "#171717"
    MUTED = "#665F56"
    BORDER = "#F1D6A0"
    ACCENT = "#F39A00"
    ACCENT_DARK = "#D97F00"
    GREEN = "#2F9A47"
    GREEN_DARK = "#257F3A"
    RED = "#E83B2E"
    RED_DARK = "#C92F24"
    GREY = "#727272"
    BLACK = "#111111"

    APP_VERSION = "1.0.0-architecture"

    def __init__(
        self,
        root: tk.Tk,
        facade: RecognitionFacade,
    ) -> None:
        self.root = root
        self.facade = facade
        self.bridge = DesktopEventBridge()

        self.root.title("Dynamic Sinhala Sign Language Recognition")
        self.root.configure(bg=self.BG)
        self.root.minsize(980, 640)
        self.root.resizable(True, True)

        self._closing = False
        self._poll_after_id = None
        self._preview_resize_after = None
        self.preview_photo = None
        self.last_frame_bgr = None

        self.engine_running = False
        self.current_internal_label = ""
        self.current_sinhala = ""
        self.history_counts: Counter[str] = Counter()
        self.history_order: deque[str] = deque(maxlen=8)

        self.screen_width = max(900, int(self.root.winfo_screenwidth()))
        self.screen_height = max(650, int(self.root.winfo_screenheight()))
        self.compact_ui = (
            self.screen_width < 1450
            or self.screen_height < 850
        )

        try:
            if self.root.tk.call("tk", "windowingsystem") == "win32":
                self.root.state("zoomed")
        except tk.TclError:
            pass

        self.sinhala_font_family = self._choose_sinhala_font()

        self.tech_values = {
            "model": "Not loaded",
            "policy": "Not loaded",
            "preprocessing": "Not verified",
            "camera": "1",
            "backend": "—",
            "device": "—",
            "fps": "0.0",
            "inference_ms": "—",
            "buffer": "0 / 64",
            "hash": "—",
        }

        self._configure_styles()
        self._build_ui()
        self._subscribe_to_facade()
        self._set_state("NO_SIGN", "")
        self._set_warmup(0, False, False)
        self._set_preview_placeholder("Camera preview starts after Start")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._poll_after_id = self.root.after(30, self._poll_events)

    # ------------------------------------------------------- architecture hook
    def _subscribe_to_facade(self) -> None:
        for name in (
            ENGINE_LOADING,
            ENGINE_VERIFIED,
            CAMERA_OPENED,
            ENGINE_STOPPED,
            ERROR_OCCURRED,
            FRAME_UPDATED,
            SIGN_DETECTED,
        ):
            self.facade.subscribe(name, self.bridge.push)

    # ------------------------------------------------------------------- fonts
    def _choose_sinhala_font(self) -> str:
        families = set(tkfont.families(self.root))
        for preferred in ("Nirmala UI", "Iskoola Pota", "Segoe UI"):
            if preferred in families:
                return preferred
        return "TkDefaultFont"

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Camera.TCombobox",
            padding=7,
            font=("Segoe UI", 10),
            fieldbackground=self.CARD,
        )
        style.configure(
            "Warm.Horizontal.TProgressbar",
            troughcolor="#F8E8C7",
            background="#F4A000",
            thickness=20,
        )
        style.configure(
            "Ready.Horizontal.TProgressbar",
            troughcolor="#E7F3E9",
            background=self.GREEN,
            thickness=20,
        )

    # ------------------------------------------------------------------- build
    def _build_ui(self) -> None:
        c = self.compact_ui

        header_h = 66 if c else 82
        header = tk.Frame(self.root, bg=self.SURFACE, height=header_h)
        header.pack(fill="x")
        header.pack_propagate(False)

        self.menu_button = tk.Button(
            header,
            text="☰",
            command=self._open_technical_popup,
            bg=self.SURFACE,
            fg=self.ACCENT,
            activebackground="#FFF2D8",
            font=("Segoe UI Symbol", 21 if c else 25),
            bd=0,
            relief="flat",
            cursor="hand2",
        )
        self.menu_button.place(x=18, rely=0.5, anchor="w")

        title_group = tk.Frame(header, bg=self.SURFACE)
        title_group.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(
            title_group,
            text="☝",
            bg=self.SURFACE,
            fg=self.ACCENT,
            font=("Segoe UI Symbol", 25 if c else 31),
        ).pack(side="left", padx=(0, 10))
        title_text = tk.Frame(title_group, bg=self.SURFACE)
        title_text.pack(side="left")
        tk.Label(
            title_text,
            text="Dynamic Sinhala Sign Language Recognition",
            bg=self.SURFACE,
            fg=self.TEXT,
            font=("Segoe UI", 17 if c else 22, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_text,
            text=f"Real-time recognition and Sinhala translation  •  v{self.APP_VERSION}",
            bg=self.SURFACE,
            fg="#4F4941",
            font=("Segoe UI", 9 if c else 10),
        ).pack(anchor="w")

        main = tk.Frame(self.root, bg=self.BG)
        main.pack(
            fill="both",
            expand=True,
            padx=10 if c else 18,
            pady=(5 if c else 8, 6 if c else 10),
        )
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1, minsize=540 if c else 680)
        main.grid_columnconfigure(1, weight=0, minsize=310 if c else 365)

        left = tk.Frame(main, bg=self.BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6 if c else 10))
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)

        right = tk.Frame(main, bg=self.BG, width=315 if c else 380)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_propagate(False)
        right.grid_columnconfigure(0, weight=1)

        # Camera -----------------------------------------------------------
        preview_card = tk.Frame(
            left,
            bg=self.CARD,
            highlightbackground=self.BORDER,
            highlightthickness=1,
        )
        preview_card.grid(row=0, column=0, sticky="nsew")
        preview_card.grid_rowconfigure(0, weight=1)
        preview_card.grid_columnconfigure(0, weight=1)

        self.preview_canvas = tk.Canvas(
            preview_card,
            bg="#161616",
            highlightthickness=0,
            bd=0,
        )
        self.preview_canvas.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=10 if c else 16,
            pady=10 if c else 16,
        )
        self.preview_canvas.bind("<Configure>", self._on_preview_configure)

        self.running_badge = tk.Label(
            preview_card,
            text="●  READY",
            bg=self.CARD,
            fg=self.GREEN,
            font=("Segoe UI", 9 if c else 10, "bold"),
            padx=9,
            pady=4,
        )
        self.running_badge.place(x=22 if c else 28, y=20 if c else 26)

        # Warm-up ----------------------------------------------------------
        warm = tk.Frame(
            left,
            bg=self.CARD,
            highlightbackground=self.BORDER,
            highlightthickness=1,
        )
        warm.grid(row=1, column=0, sticky="ew", pady=(7, 7))
        warm.grid_columnconfigure(1, weight=1)

        tk.Label(
            warm,
            text="Getting Ready",
            bg=self.CARD,
            fg=self.TEXT,
            font=("Segoe UI", 10 if c else 12, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=(14, 8), pady=(8, 0))

        self.warmup_subtitle = tk.Label(
            warm,
            text="Preparing sign recognition...",
            bg=self.CARD,
            fg=self.MUTED,
            font=("Segoe UI", 8 if c else 9),
        )
        self.warmup_subtitle.grid(
            row=1,
            column=0,
            sticky="w",
            padx=(14, 8),
            pady=(0, 8),
        )

        progress_holder = tk.Frame(warm, bg=self.CARD, height=28)
        progress_holder.grid(
            row=0,
            column=1,
            rowspan=2,
            sticky="ew",
            padx=(8, 8),
            pady=10,
        )
        progress_holder.grid_propagate(False)

        self.warmup_progress = ttk.Progressbar(
            progress_holder,
            maximum=64,
            value=0,
            style="Warm.Horizontal.TProgressbar",
            mode="determinate",
        )
        self.warmup_progress.place(
            relx=0,
            rely=0.5,
            relwidth=1,
            height=20,
            anchor="w",
        )

        self.warmup_progress_text = tk.Label(
            progress_holder,
            text="WAIT...",
            bg="#F4A000",
            fg="white",
            font=("Segoe UI", 8, "bold"),
            padx=4,
        )
        self.warmup_progress_text.place(
            relx=0.5,
            rely=0.5,
            anchor="center",
        )

        self.warmup_count = tk.Label(
            warm,
            text="0 / 64",
            bg=self.CARD,
            fg="#4F4941",
            font=("Segoe UI", 9 if c else 10),
            width=7,
        )
        self.warmup_count.grid(row=0, column=2, rowspan=2, padx=(4, 12))

        # Controls ---------------------------------------------------------
        controls = tk.Frame(left, bg=self.BG)
        controls.grid(row=2, column=0, sticky="ew")
        controls.grid_columnconfigure(1, weight=1)
        controls.grid_columnconfigure(2, weight=1)

        camera_box = tk.Frame(
            controls,
            bg=self.CARD,
            highlightbackground=self.BORDER,
            highlightthickness=1,
        )
        camera_box.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        tk.Label(
            camera_box,
            text="Camera",
            bg=self.CARD,
            fg="#514A43",
            font=("Segoe UI", 9 if c else 10, "bold"),
        ).pack(side="left", padx=(10, 6))

        self.camera_var = tk.StringVar(value="1")
        self.camera_combo = ttk.Combobox(
            camera_box,
            textvariable=self.camera_var,
            values=[str(i) for i in range(10)],
            state="readonly",
            width=5,
            style="Camera.TCombobox",
        )
        self.camera_combo.pack(side="left", padx=(0, 8), pady=6)

        self.start_button = tk.Button(
            controls,
            text="▶  Start",
            command=self.start_recognition,
            bg=self.GREEN,
            fg="white",
            activebackground=self.GREEN_DARK,
            activeforeground="white",
            font=("Segoe UI", 11 if c else 12, "bold"),
            bd=0,
            relief="flat",
            cursor="hand2",
            pady=8 if c else 10,
        )
        self.start_button.grid(row=0, column=1, sticky="ew", padx=(0, 8))

        self.stop_button = tk.Button(
            controls,
            text="■  Stop",
            command=self.stop_recognition,
            bg="#E6A8A3",
            fg="white",
            activebackground=self.RED_DARK,
            activeforeground="white",
            font=("Segoe UI", 11 if c else 12, "bold"),
            bd=0,
            relief="flat",
            cursor="hand2",
            pady=8 if c else 10,
            state="disabled",
        )
        self.stop_button.grid(row=0, column=2, sticky="ew", padx=(0, 8))

        self.clear_button = tk.Button(
            controls,
            text="Clear",
            command=self.clear_display,
            bg=self.CARD,
            fg="#403A34",
            activebackground="#FFF3DC",
            font=("Segoe UI", 10 if c else 11, "bold"),
            bd=1,
            relief="solid",
            cursor="hand2",
            padx=14,
            pady=8 if c else 10,
        )
        self.clear_button.grid(row=0, column=3)

        # Recognition result ---------------------------------------------
        result = tk.Frame(
            right,
            bg=self.CARD,
            highlightbackground=self.BORDER,
            highlightthickness=1,
        )
        result.grid(row=0, column=0, sticky="ew")
        result.grid_columnconfigure(0, weight=1)

        state_row = tk.Frame(result, bg=self.CARD)
        state_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 5))
        self.state_icon = tk.Label(
            state_row,
            text="●",
            bg=self.CARD,
            fg=self.GREY,
            font=("Segoe UI", 13 if c else 15, "bold"),
        )
        self.state_icon.pack(side="left")
        self.state_text = tk.Label(
            state_row,
            text="READY",
            bg=self.CARD,
            fg=self.GREY,
            font=("Segoe UI", 10 if c else 11, "bold"),
        )
        self.state_text.pack(side="left", padx=(8, 0))

        self.voice_var = tk.BooleanVar(value=True)
        self.speak_button = tk.Button(
            state_row,
            text="🔊",
            command=self.speak_current_result,
            bg=self.CARD,
            fg=self.ACCENT_DARK,
            activebackground="#FFF2D8",
            font=("Segoe UI Emoji", 11 if c else 13),
            bd=0,
            relief="flat",
            cursor="hand2",
            state="disabled",
        )
        self.speak_button.pack(side="right")

        tk.Checkbutton(
            state_row,
            text="Voice",
            variable=self.voice_var,
            bg=self.CARD,
            fg="#514A43",
            activebackground=self.CARD,
            selectcolor=self.CARD,
            font=("Segoe UI", 8 if c else 9),
            cursor="hand2",
        ).pack(side="right", padx=(0, 4))

        tk.Frame(result, bg=self.BORDER, height=1).grid(
            row=1, column=0, sticky="ew", padx=16
        )

        self.sinhala_result = tk.Label(
            result,
            text="—",
            bg=self.CARD,
            fg=self.BLACK,
            font=(self.sinhala_font_family, 27 if c else 34, "bold"),
            wraplength=280 if c else 340,
            justify="center",
        )
        self.sinhala_result.grid(
            row=2, column=0, padx=16, pady=(10 if c else 16, 0)
        )
        tk.Label(
            result,
            text="Sinhala",
            bg=self.CARD,
            fg="#4D4740",
            font=("Segoe UI", 9 if c else 10),
            anchor="w",
        ).grid(row=3, column=0, sticky="ew", padx=18, pady=(0, 7))

        tk.Frame(result, bg=self.BORDER, height=1).grid(
            row=4, column=0, sticky="ew", padx=16
        )

        self.english_result = tk.Label(
            result,
            text="Ready for a sign",
            bg=self.CARD,
            fg=self.BLACK,
            font=("Segoe UI", 20 if c else 25, "bold"),
            wraplength=280 if c else 340,
            justify="center",
        )
        self.english_result.grid(
            row=5, column=0, padx=16, pady=(10 if c else 16, 0)
        )
        tk.Label(
            result,
            text="English",
            bg=self.CARD,
            fg="#4D4740",
            font=("Segoe UI", 9 if c else 10),
            anchor="w",
        ).grid(row=6, column=0, sticky="ew", padx=18, pady=(0, 9))

        # Recent signs ----------------------------------------------------
        history = tk.Frame(
            right,
            bg=self.CARD,
            highlightbackground=self.BORDER,
            highlightthickness=1,
        )
        history.grid(row=1, column=0, sticky="ew", pady=(7, 0))
        history.grid_columnconfigure(0, weight=1)
        tk.Label(
            history,
            text="RECENT SIGNS",
            bg=self.CARD,
            fg="#3F3933",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=14, pady=(9, 5))

        self.history_rows = tk.Frame(history, bg=self.CARD)
        self.history_rows.grid(
            row=1, column=0, sticky="ew", padx=10, pady=(0, 8)
        )
        self._refresh_history()

        self.help_button = tk.Button(
            right,
            text="?   Need Help?\n    Click to learn how to use this application.",
            command=self._open_help_popup,
            bg=self.CARD,
            fg=self.TEXT,
            activebackground="#FFF2D8",
            font=("Segoe UI", 9 if c else 10, "bold"),
            justify="left",
            anchor="w",
            bd=1,
            relief="solid",
            cursor="hand2",
            padx=12,
            pady=8 if c else 11,
        )
        self.help_button.grid(row=2, column=0, sticky="ew", pady=(7, 0))

        self.status_bar = tk.Label(
            self.root,
            text="Choose a camera and click Start.",
            bg=self.BG,
            fg=self.MUTED,
            font=("Segoe UI", 8 if c else 9),
            anchor="w",
        )
        self.status_bar.pack(
            fill="x",
            padx=14 if c else 22,
            pady=(0, 4 if c else 7),
        )

    # ------------------------------------------------------------ controls
    def start_recognition(self) -> None:
        if self.engine_running:
            return

        try:
            camera_index = int(self.camera_var.get())
        except ValueError:
            messagebox.showerror("Camera", "Select a valid camera index.")
            return

        self.engine_running = True
        self.tech_values["camera"] = str(camera_index)
        self.start_button.configure(state="disabled", bg="#9BC7A5")
        self.stop_button.configure(state="normal", bg=self.RED)
        self.camera_combo.configure(state="disabled")
        self.running_badge.configure(text="●  STARTING", fg=self.ACCENT_DARK)
        self.status_bar.configure(text="Preparing recognition...")
        self._set_state("NO_SIGN", "")
        self._set_warmup(0, False, False)

        # Adapter import/verification is allowed to take time, so call the
        # facade from a presentation worker and report any start failure back to
        # the Tk event bridge.
        threading.Thread(
            target=self._start_facade_worker,
            args=(camera_index,),
            name="DesktopStartRecognition",
            daemon=True,
        ).start()

    def _start_facade_worker(self, camera_index: int) -> None:
        try:
            self.facade.start_recognition(camera_index)
        except BaseException as exc:
            from sign_language_app.domain.events import ApplicationEvent
            self.bridge.push(
                ApplicationEvent(
                    ERROR_OCCURRED,
                    {
                        "message": str(exc).strip() or exc.__class__.__name__,
                        "source": "ArchitectedDesktopApp.start",
                    },
                )
            )

    def stop_recognition(self) -> None:
        if not self.engine_running:
            return
        self.status_bar.configure(text="Stopping recognition...")
        self.running_badge.configure(text="●  STOPPING", fg=self.ACCENT_DARK)
        self.facade.stop_recognition()

    def clear_display(self) -> None:
        # Presentation-only clear: recognition/model/policy state is untouched.
        self._set_state("NO_SIGN", "")
        self.history_counts.clear()
        self.history_order.clear()
        self._refresh_history()
        self.status_bar.configure(
            text="Display cleared. Recognition continues unchanged."
        )

    def speak_current_result(self) -> None:
        if self.current_sinhala:
            self.facade.speak(self.current_sinhala)

    # ------------------------------------------------------------- events
    def _poll_events(self) -> None:
        for event in self.bridge.drain_events():
            self._handle_event(event.name, event.payload)

        frame_event = self.bridge.take_latest_frame()
        if frame_event is not None:
            self._handle_frame(frame_event.payload)

        if not self._closing and self.root.winfo_exists():
            self._poll_after_id = self.root.after(30, self._poll_events)

    def _handle_event(self, name: str, payload: Any) -> None:
        payload = payload or {}

        if name == ENGINE_LOADING:
            self.status_bar.configure(
                text="Checking recognition components..."
            )

        elif name == ENGINE_VERIFIED:
            self.tech_values["model"] = "Verified"
            self.tech_values["policy"] = "Verified"
            self.tech_values["preprocessing"] = "64×258 verified"
            self.tech_values["device"] = str(payload.get("device", "—"))
            observed_hash = str(payload.get("checkpoint_sha256", "—"))
            self.tech_values["hash"] = (
                observed_hash[:18] + "…"
                if len(observed_hash) > 19
                else observed_hash
            )
            self.status_bar.configure(
                text="System verified. Opening camera..."
            )

        elif name == CAMERA_OPENED:
            self.running_badge.configure(text="●  RUNNING", fg=self.GREEN)
            self.tech_values["backend"] = str(payload.get("backend", "—"))
            self.status_bar.configure(
                text="Camera connected. Please wait for recognition to become ready."
            )

        elif name == SIGN_DETECTED:
            internal_label = str(payload.get("internal_label", ""))
            if internal_label:
                self._record_sign(internal_label)
                if self.voice_var.get():
                    result = self.facade.resolve_sign(internal_label)
                    if result.sinhala_text:
                        self.facade.speak(result.sinhala_text)

        elif name == ENGINE_STOPPED:
            self._finish_stopped_ui()

        elif name == ERROR_OCCURRED:
            self.engine_running = False
            self.start_button.configure(state="normal", bg=self.GREEN)
            self.stop_button.configure(state="disabled", bg="#E6A8A3")
            self.camera_combo.configure(state="readonly")
            self.running_badge.configure(text="●  ERROR", fg=self.RED)
            self.status_bar.configure(
                text="Recognition stopped because of an error."
            )
            self._set_preview_placeholder("Recognition unavailable")
            self._set_state("NO_SIGN", "")
            self._set_warmup(0, False, False)
            messagebox.showerror(
                "Recognition error",
                str(payload.get("message", "Unknown recognition error")),
            )

    def _handle_frame(self, packet: dict[str, Any]) -> None:
        if not self.engine_running:
            return

        frame = packet.get("frame_bgr")
        if frame is not None:
            self._update_preview(frame)

        state = str(packet.get("serving_state", "NO_SIGN"))
        emitted = str(packet.get("emitted_sign", "") or "")
        self._set_state(state, emitted)

        buffer_frames = int(packet.get("buffer_frames", 0) or 0)
        pose_present = bool(packet.get("pose_present", False))
        warmup_done = bool(packet.get("warmup_done", False))
        self._set_warmup(buffer_frames, warmup_done, pose_present)

        fps = float(packet.get("fps", 0.0) or 0.0)
        self.tech_values["fps"] = f"{fps:.1f}"
        self.tech_values["device"] = str(
            packet.get("device", self.tech_values["device"])
        )
        self.tech_values["backend"] = str(
            packet.get("camera_backend", self.tech_values["backend"])
        )
        inference_ms = packet.get("inference_ms")
        if inference_ms is not None:
            self.tech_values["inference_ms"] = f"{float(inference_ms):.2f} ms"

        if warmup_done:
            self.status_bar.configure(
                text="Recognition ready. Show one sign at a time naturally."
            )
        elif not pose_present:
            self.status_bar.configure(
                text="Please stand clearly in front of the camera."
            )
        else:
            self.status_bar.configure(
                text="Preparing recognition. Please wait..."
            )

    # --------------------------------------------------------------- state
    def _set_state(self, state: str, internal_label: str) -> None:
        if state == "SIGN" and internal_label:
            try:
                result = self.facade.resolve_sign(internal_label)
                english = result.english_text
                sinhala = result.sinhala_text
            except Exception:
                english = internal_label.replace("_", " ")
                sinhala = ""

            self.current_internal_label = internal_label
            self.current_sinhala = sinhala
            self.state_icon.configure(text="●", fg=self.GREEN)
            self.state_text.configure(
                text="SIGN DETECTED",
                fg=self.GREEN_DARK,
            )
            self.sinhala_result.configure(
                text=sinhala or "—",
                fg=self.BLACK,
            )
            self.english_result.configure(text=english, fg=self.BLACK)
            self.speak_button.configure(
                state="normal" if sinhala else "disabled"
            )

        elif state == "UNCERTAIN":
            self.current_internal_label = ""
            self.current_sinhala = ""
            self.state_icon.configure(text="●", fg=self.ACCENT)
            self.state_text.configure(
                text="UNCERTAIN",
                fg=self.ACCENT_DARK,
            )
            self.sinhala_result.configure(
                text="කරුණාකර සංඥාව නැවත පෙන්වන්න",
                fg=self.BLACK,
            )
            self.english_result.configure(
                text="Please repeat the sign",
                fg=self.BLACK,
            )
            self.speak_button.configure(state="disabled")

        else:
            self.current_internal_label = ""
            self.current_sinhala = ""
            self.state_icon.configure(text="●", fg=self.GREY)
            self.state_text.configure(text="READY", fg=self.GREY)
            self.sinhala_result.configure(
                text="සංඥාවක් පෙන්වන්න",
                fg=self.BLACK,
            )
            self.english_result.configure(
                text="Ready for a sign",
                fg=self.BLACK,
            )
            self.speak_button.configure(state="disabled")

    def _set_warmup(
        self,
        buffer_frames: int,
        ready: bool,
        pose_present: bool,
    ) -> None:
        frames = max(0, min(64, int(buffer_frames)))
        self.tech_values["buffer"] = f"{frames} / 64"
        self.warmup_progress.configure(
            value=frames,
            style=(
                "Ready.Horizontal.TProgressbar"
                if ready
                else "Warm.Horizontal.TProgressbar"
            ),
        )
        self.warmup_count.configure(text=f"{frames} / 64")

        if ready:
            self.warmup_progress_text.configure(
                text="READY",
                bg=self.GREEN,
            )
            self.warmup_subtitle.configure(
                text="Recognition is ready."
            )
        elif not pose_present and self.engine_running:
            self.warmup_progress_text.configure(
                text="WAIT...",
                bg="#F4A000",
            )
            self.warmup_subtitle.configure(
                text="Stand clearly in front of the camera."
            )
        else:
            self.warmup_progress_text.configure(
                text="WAIT...",
                bg="#F4A000",
            )
            self.warmup_subtitle.configure(
                text="Preparing sign recognition..."
            )

    def _record_sign(self, internal_label: str) -> None:
        self.history_counts[internal_label] += 1
        if internal_label in self.history_order:
            self.history_order.remove(internal_label)
        self.history_order.appendleft(internal_label)
        self._refresh_history()

    def _refresh_history(self) -> None:
        for child in self.history_rows.winfo_children():
            child.destroy()

        if not self.history_order:
            tk.Label(
                self.history_rows,
                text="No confirmed signs yet",
                bg=self.CARD,
                fg=self.MUTED,
                font=("Segoe UI", 9),
            ).pack(fill="x", padx=8, pady=8)
            return

        for internal_label in list(self.history_order)[:4]:
            try:
                english, _ = self.facade.get_display_text(internal_label)
            except Exception:
                english = internal_label.replace("_", " ")

            row = tk.Frame(
                self.history_rows,
                bg="#FFFCF6",
                highlightbackground="#F1E0BB",
                highlightthickness=1,
            )
            row.pack(fill="x", pady=2)
            tk.Label(
                row,
                text=english,
                bg="#FFFCF6",
                fg=self.TEXT,
                font=("Segoe UI", 9 if self.compact_ui else 10),
                anchor="w",
            ).pack(
                side="left",
                fill="x",
                expand=True,
                padx=10,
                pady=6,
            )
            tk.Label(
                row,
                text=f"× {self.history_counts[internal_label]}",
                bg="#FFFCF6",
                fg="#403A34",
                font=("Segoe UI", 9 if self.compact_ui else 10),
            ).pack(side="right", padx=10, pady=6)

    # ------------------------------------------------------------- preview
    def _set_preview_placeholder(self, text: str) -> None:
        self.last_frame_bgr = None
        self.preview_photo = None
        self.preview_canvas.delete("all")
        w = max(100, self.preview_canvas.winfo_width())
        h = max(100, self.preview_canvas.winfo_height())
        self.preview_canvas.create_text(
            w / 2,
            h / 2,
            text=text,
            fill="#D2D2D2",
            font=("Segoe UI", 10 if self.compact_ui else 12),
            tags="placeholder",
        )

    def _on_preview_configure(self, _event=None) -> None:
        if self._preview_resize_after is not None:
            try:
                self.root.after_cancel(self._preview_resize_after)
            except tk.TclError:
                pass
        self._preview_resize_after = self.root.after(
            60,
            self._redraw_preview,
        )

    def _update_preview(self, frame_bgr) -> None:
        self.last_frame_bgr = frame_bgr.copy()
        self._redraw_preview()

    def _redraw_preview(self) -> None:
        if (
            self.last_frame_bgr is None
            or not self.preview_canvas.winfo_exists()
        ):
            return

        cw = max(2, int(self.preview_canvas.winfo_width()))
        ch = max(2, int(self.preview_canvas.winfo_height()))
        if cw < 40 or ch < 40:
            return

        rgb = cv2.cvtColor(self.last_frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        iw, ih = image.size
        scale = min(cw / iw, ch / ih)
        image = image.resize(
            (
                max(1, int(iw * scale)),
                max(1, int(ih * scale)),
            ),
            Image.Resampling.BILINEAR,
        )

        photo = ImageTk.PhotoImage(image=image)
        self.preview_canvas.delete("preview")
        self.preview_canvas.delete("placeholder")
        self.preview_canvas.create_image(
            cw / 2,
            ch / 2,
            image=photo,
            anchor="center",
            tags="preview",
        )
        self.preview_photo = photo

    # -------------------------------------------------------------- helpers
    def _finish_stopped_ui(self) -> None:
        self.engine_running = False
        self.start_button.configure(state="normal", bg=self.GREEN)
        self.stop_button.configure(state="disabled", bg="#E6A8A3")
        self.camera_combo.configure(state="readonly")
        self.running_badge.configure(text="●  READY", fg=self.GREEN)
        self.status_bar.configure(
            text="Recognition stopped. Choose a camera and click Start when ready."
        )
        self._set_preview_placeholder("Camera preview stopped")
        self._set_state("NO_SIGN", "")
        self._set_warmup(0, False, False)

    def _open_help_popup(self) -> None:
        messagebox.showinfo(
            "How to Use This App",
            "1. Choose your camera.\n"
            "2. Click Start.\n"
            "3. Face the camera clearly.\n"
            "4. Show one sign at a time naturally.\n"
            "5. Wait until recognition is ready.\n"
            "6. Read the Sinhala and English result.\n"
            "7. Click Stop when finished.\n\n"
            "ඔබගේ අත් කැමරාවට පැහැදිලිව පෙනෙන ලෙස තබන්න.\n"
            "හොඳ ආලෝකයක් ඇති ස්ථානයක සිටින්න.\n"
            "සංඥා අතර කෙටි විරාමයක් තබන්න.",
        )

    def _open_technical_popup(self) -> None:
        values = self.tech_values
        messagebox.showinfo(
            "System & Technical Details",
            "Architecture: Layered / Facade / Adapter / Strategy / Repository\n"
            f"Model: {values['model']}\n"
            f"Policy: {values['policy']}\n"
            f"Preprocessing: {values['preprocessing']}\n"
            f"Camera: {values['camera']} ({values['backend']})\n"
            f"Device: {values['device']}\n"
            f"Buffer: {values['buffer']}\n"
            f"Loop FPS: {values['fps']}\n"
            f"Last inference: {values['inference_ms']}\n"
            f"Checkpoint: {values['hash']}",
        )

    def on_close(self) -> None:
        if self._closing:
            return
        self._closing = True

        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass

        if self._preview_resize_after is not None:
            try:
                self.root.after_cancel(self._preview_resize_after)
            except tk.TclError:
                pass

        try:
            self.facade.shutdown()
        finally:
            self.root.destroy()
