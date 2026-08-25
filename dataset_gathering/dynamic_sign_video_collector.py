from __future__ import annotations

import csv
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

# ------------------------------- Configuration -------------------------------

APP_TITLE = "Dynamic Sign Video Dataset Collector"

BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "dataset"
RAW_ROOT = DATASET_ROOT / "01_raw_videos"
METADATA_FILE = DATASET_ROOT / "metadata.csv"

SPLITS = ("train", "validation", "test")
TARGETS = {
    "train": 30,
    "validation": 10,
    "test": 10,
}

DEFAULT_SIGNER = "S01"
DEFAULT_RECORD_SECONDS = 4.0
COUNTDOWN_SECONDS = 3

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}

# Smart-import parser:
# <SIGN>__<SIGNER>__<SPLIT>__<COUNT>.<ext>
PHONE_NAME_RE = re.compile(
    r"^(?P<sign>.+)__(?P<signer>[^_]+)__(?P<split>train|validation|test)__(?P<count>\d+)$",
    re.IGNORECASE,
)

# Forbidden characters on Windows filenames.
FORBIDDEN_FILENAME_CHARS = r'<>:"/\|?*'


# --------------------------------- Utilities ---------------------------------

def safe_component(value: str) -> str:
    """
    Keep Unicode (including Sinhala) but remove characters illegal in Windows
    filenames and normalize whitespace.
    """
    value = value.strip()
    if not value:
        return ""
    value = "".join("_" if c in FORBIDDEN_FILENAME_CHARS else c for c in value)
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("._ ")


def video_files(folder: Path):
    if not folder.exists():
        return []
    return [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]


def get_video_info(path: Path):
    """Return duration, fps, frame_count, width, height as best-effort metadata."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0, 0.0, 0, 0, 0

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    duration = (frames / fps) if fps > 0 else 0.0
    return duration, fps, frames, width, height


def open_capture(index: int):
    """Use DirectShow on Windows where possible; normal backend elsewhere."""
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
    else:
        cap = cv2.VideoCapture(index)
    return cap


# -------------------------------- Main App -----------------------------------

class DatasetCollectorApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1280x780")
        self.root.minsize(1100, 700)

        self.cap: Optional[cv2.VideoCapture] = None
        self.camera_index: Optional[int] = None
        self.preview_photo = None

        self.recording = False
        self.record_start_time = 0.0
        self.record_writer = None
        self.record_output: Optional[Path] = None
        self.record_split = ""
        self.record_sign = ""
        self.record_signer = ""
        self.record_number = 0
        self.record_frame_count = 0
        self.record_fps = 30.0
        self.record_width = 0
        self.record_height = 0

        self.countdown_remaining = 0
        self.is_counting_down = False

        self._build_storage()
        self._build_ui()
        self._load_signs()
        self.scan_cameras()
        self.refresh_counts()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(20, self.update_preview)

    # ------------------------------ Storage ---------------------------------

    def _build_storage(self):
        DATASET_ROOT.mkdir(parents=True, exist_ok=True)
        RAW_ROOT.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            (RAW_ROOT / split).mkdir(parents=True, exist_ok=True)

        if not METADATA_FILE.exists():
            with METADATA_FILE.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "created_at",
                    "sign",
                    "split",
                    "signer_id",
                    "clip_number",
                    "filename",
                    "relative_path",
                    "source",
                    "original_filename",
                    "duration_seconds",
                    "fps",
                    "frame_count",
                    "width",
                    "height",
                    "camera_index",
                ])

    def append_metadata(
        self,
        *,
        path: Path,
        sign: str,
        split: str,
        signer: str,
        clip_number: int,
        source: str,
        original_filename: str = "",
        duration: float = 0.0,
        fps: float = 0.0,
        frames: int = 0,
        width: int = 0,
        height: int = 0,
        camera_index: str = "",
    ):
        try:
            rel = path.resolve().relative_to(BASE_DIR.resolve())
        except Exception:
            rel = path

        with METADATA_FILE.open("a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                sign,
                split,
                signer,
                clip_number,
                path.name,
                str(rel),
                source,
                original_filename,
                f"{duration:.3f}",
                f"{fps:.3f}",
                frames,
                width,
                height,
                camera_index,
            ])

    # -------------------------------- UI ------------------------------------

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=2)
        self.root.rowconfigure(0, weight=1)

        # Preview panel
        preview_frame = ttk.Frame(self.root, padding=12)
        preview_frame.grid(row=0, column=0, sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(1, weight=1)

        ttk.Label(
            preview_frame,
            text="Live Camera Preview",
            font=("Segoe UI", 16, "bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))

        self.preview_label = tk.Label(
            preview_frame,
            text="Open a camera to start preview",
            bg="#111111",
            fg="white",
            font=("Segoe UI", 14),
        )
        self.preview_label.grid(row=1, column=0, sticky="nsew")

        self.overlay_label = tk.Label(
            preview_frame,
            text="",
            bg="#222222",
            fg="white",
            font=("Segoe UI", 24, "bold"),
            padx=12,
            pady=6,
        )
        self.overlay_label.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        # Control panel
        controls = ttk.Frame(self.root, padding=16)
        controls.grid(row=0, column=1, sticky="nsew")
        controls.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(
            controls,
            text="Dataset Setup",
            font=("Segoe UI", 18, "bold")
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 12))

        row += 1
        ttk.Label(controls, text="Sign name:").grid(row=row, column=0, sticky="w", pady=5)
        self.sign_var = tk.StringVar()
        self.sign_combo = ttk.Combobox(
            controls,
            textvariable=self.sign_var,
            state="normal",
        )
        self.sign_combo.grid(row=row, column=1, sticky="ew", pady=5)
        self.sign_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_counts())
        self.sign_combo.bind("<KeyRelease>", lambda e: self.refresh_counts())

        row += 1
        ttk.Label(controls, text="Dataset split:").grid(row=row, column=0, sticky="w", pady=5)
        self.split_var = tk.StringVar(value="train")
        self.split_combo = ttk.Combobox(
            controls,
            textvariable=self.split_var,
            values=SPLITS,
            state="readonly",
        )
        self.split_combo.grid(row=row, column=1, sticky="ew", pady=5)
        self.split_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_counts())

        row += 1
        ttk.Label(controls, text="Signer ID:").grid(row=row, column=0, sticky="w", pady=5)
        self.signer_var = tk.StringVar(value=DEFAULT_SIGNER)
        self.signer_entry = ttk.Entry(controls, textvariable=self.signer_var)
        self.signer_entry.grid(row=row, column=1, sticky="ew", pady=5)

        row += 1
        ttk.Label(controls, text="Clip length (sec):").grid(row=row, column=0, sticky="w", pady=5)
        self.duration_var = tk.StringVar(value=str(DEFAULT_RECORD_SECONDS))
        self.duration_entry = ttk.Entry(controls, textvariable=self.duration_var)
        self.duration_entry.grid(row=row, column=1, sticky="ew", pady=5)

        row += 1
        self.prepare_sign_button = ttk.Button(
            controls,
            text="Add / Prepare Sign",
            command=self.prepare_sign,
        )
        self.prepare_sign_button.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(6, 12))

        ttk.Separator(controls).grid(
            row=row + 1, column=0, columnspan=2, sticky="ew", pady=8
        )
        row += 2

        ttk.Label(
            controls,
            text="Camera / Camo",
            font=("Segoe UI", 15, "bold")
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 8))

        row += 1
        ttk.Label(controls, text="Camera:").grid(row=row, column=0, sticky="w", pady=5)
        self.camera_var = tk.StringVar()
        self.camera_combo = ttk.Combobox(
            controls,
            textvariable=self.camera_var,
            state="readonly",
        )
        self.camera_combo.grid(row=row, column=1, sticky="ew", pady=5)

        row += 1
        self.scan_button = ttk.Button(controls, text="Scan Cameras", command=self.scan_cameras)
        self.scan_button.grid(row=row, column=0, sticky="ew", padx=(0, 4), pady=5)
        self.open_button = ttk.Button(controls, text="Open Selected Camera", command=self.open_selected_camera)
        self.open_button.grid(row=row, column=1, sticky="ew", pady=5)

        row += 1
        self.close_button = ttk.Button(controls, text="Close Camera", command=self.close_camera)
        self.close_button.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(5, 12))

        ttk.Separator(controls).grid(
            row=row + 1, column=0, columnspan=2, sticky="ew", pady=8
        )
        row += 2

        ttk.Label(
            controls,
            text="Recording Progress",
            font=("Segoe UI", 15, "bold")
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 8))

        row += 1
        self.selected_count_label = ttk.Label(
            controls,
            text="Next clip: --",
            font=("Segoe UI", 12, "bold")
        )
        self.selected_count_label.grid(row=row, column=0, columnspan=2, sticky="w", pady=4)

        row += 1
        self.all_counts_label = ttk.Label(
            controls,
            text="Train 0/30 | Validation 0/10 | Test 0/10",
            wraplength=420,
        )
        self.all_counts_label.grid(row=row, column=0, columnspan=2, sticky="w", pady=4)

        row += 1
        self.progress = ttk.Progressbar(
            controls,
            mode="determinate",
            maximum=100,
            value=0,
        )
        self.progress.grid(row=row, column=0, columnspan=2, sticky="ew", pady=8)

        row += 1
        self.start_button = ttk.Button(
            controls,
            text=f"Start Recording ({COUNTDOWN_SECONDS}s countdown)",
            command=self.start_recording,
        )
        self.start_button.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(4, 4))

        row += 1
        self.stop_button = ttk.Button(
            controls,
            text="Stop Recording Early",
            command=lambda: self.stop_recording(manual=True),
            state="disabled",
        )
        self.stop_button.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(0, 12))

        ttk.Separator(controls).grid(
            row=row + 1, column=0, columnspan=2, sticky="ew", pady=8
        )
        row += 2

        ttk.Label(
            controls,
            text="Import Videos from iPhone",
            font=("Segoe UI", 15, "bold")
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 8))

        row += 1
        ttk.Button(
            controls,
            text="Import to Current Sign / Split",
            command=self.import_current_selection,
        ).grid(row=row, column=0, columnspan=2, sticky="ew", pady=4)

        row += 1
        ttk.Button(
            controls,
            text="Smart Import Named Phone Videos",
            command=self.smart_import,
        ).grid(row=row, column=0, columnspan=2, sticky="ew", pady=4)

        row += 1
        ttk.Label(
            controls,
            text=(
                "Phone smart-name format:\n"
                "SIGN__SIGNER__TRAIN__001.MOV\n"
                "SIGN__SIGNER__VALIDATION__001.MOV\n"
                "SIGN__SIGNER__TEST__001.MOV"
            ),
            wraplength=420,
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(5, 0))

    # ------------------------------- Signs ----------------------------------

    def _load_signs(self):
        signs = set()
        for split in SPLITS:
            split_dir = RAW_ROOT / split
            if split_dir.exists():
                for p in split_dir.iterdir():
                    if p.is_dir():
                        signs.add(p.name)

        values = sorted(signs, key=str.casefold)
        self.sign_combo["values"] = values

    def prepare_sign(self):
        sign = safe_component(self.sign_var.get())
        if not sign:
            messagebox.showwarning("Sign required", "Type a sign name first.")
            return

        self.sign_var.set(sign)
        for split in SPLITS:
            (RAW_ROOT / split / sign).mkdir(parents=True, exist_ok=True)

        self._load_signs()
        self.refresh_counts()
        messagebox.showinfo(
            "Sign ready",
            f"Folders are ready for sign:\n{sign}\n\n"
            "You can add more signs at any time."
        )

    # ------------------------------- Counts ---------------------------------

    def count_for(self, sign: str, split: str) -> int:
        if not sign:
            return 0
        folder = RAW_ROOT / split / sign
        return len(video_files(folder))

    def used_clip_numbers(self, sign: str, split: str):
        """Numbers already used by ANY signer for this sign/split."""
        folder = RAW_ROOT / split / sign
        nums = set()
        for path in video_files(folder):
            m = re.search(r"__(\d+)$", path.stem)
            if m:
                nums.add(int(m.group(1)))
        return nums

    def next_clip_number(self, sign: str, split: str) -> int:
        nums = self.used_clip_numbers(sign, split)
        if nums:
            return max(nums) + 1
        return self.count_for(sign, split) + 1

    def refresh_counts(self):
        sign = safe_component(self.sign_var.get())
        split = self.split_var.get().lower().strip()
        if split not in SPLITS:
            split = "train"

        counts = {s: self.count_for(sign, s) for s in SPLITS}
        next_no = self.next_clip_number(sign, split) if sign else 1
        target = TARGETS[split]
        selected_count = counts[split]

        status = "target reached; extra clips are allowed" if selected_count >= target else f"{selected_count}/{target}"
        self.selected_count_label.config(
            text=f"Selected: {split.upper()} | Existing: {status} | Next clip: {next_no:03d}"
        )

        self.all_counts_label.config(
            text=(
                f"Train {counts['train']}/{TARGETS['train']}  |  "
                f"Validation {counts['validation']}/{TARGETS['validation']}  |  "
                f"Test {counts['test']}/{TARGETS['test']}"
            )
        )

    # ------------------------------ Cameras ---------------------------------

    def scan_cameras(self):
        camera_entries = []

        # Optional readable Windows camera names.
        device_names = []
        if sys.platform.startswith("win"):
            try:
                from pygrabber.dshow_graph import FilterGraph  # optional
                device_names = FilterGraph().get_input_devices()
            except Exception:
                device_names = []

        # Check a small practical range. Camo commonly appears as one of these.
        for idx in range(10):
            cap = open_capture(idx)
            ok = cap.isOpened()
            if ok:
                # Try a frame to avoid listing dead endpoints.
                frame_ok, _ = cap.read()
                ok = bool(frame_ok)
            cap.release()

            if ok:
                if idx < len(device_names):
                    camera_entries.append(f"{idx} - {device_names[idx]}")
                else:
                    camera_entries.append(f"{idx} - Camera {idx}")

        if not camera_entries:
            camera_entries = ["0 - Camera 0 (not verified)"]

        self.camera_combo["values"] = camera_entries
        self.camera_var.set(camera_entries[0])

    def parse_camera_index(self) -> int:
        text = self.camera_var.get().strip()
        m = re.match(r"(\d+)", text)
        return int(m.group(1)) if m else 0

    def open_selected_camera(self):
        if self.recording or self.is_counting_down:
            return

        self.close_camera()
        idx = self.parse_camera_index()
        cap = open_capture(idx)

        if not cap.isOpened():
            messagebox.showerror(
                "Camera error",
                f"Could not open camera index {idx}.\n\n"
                "Make sure Camo is running on the iPhone and laptop, both devices "
                "are connected, and no other app is using the camera."
            )
            return

        # Ask for a practical HD preview/recording size. The camera may choose another.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        self.cap = cap
        self.camera_index = idx
        self.overlay_label.config(text=f"Camera {idx} open")
        self.preview_label.config(text="")

    def close_camera(self):
        if self.recording:
            self.stop_recording(manual=True)

        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.camera_index = None
        self.preview_label.config(image="", text="Open a camera to start preview")
        self.overlay_label.config(text="")

    # ------------------------------ Recording -------------------------------

    def validate_recording_inputs(self):
        sign = safe_component(self.sign_var.get())
        split = self.split_var.get().lower().strip()
        signer = safe_component(self.signer_var.get())

        if not sign:
            messagebox.showwarning("Missing sign", "Type or select a sign name.")
            return None

        if split not in SPLITS:
            messagebox.showwarning("Invalid split", "Choose train, validation, or test.")
            return None

        if not signer:
            messagebox.showwarning("Missing signer", "Enter a signer ID, e.g. S01.")
            return None

        try:
            duration = float(self.duration_var.get())
        except ValueError:
            messagebox.showwarning("Invalid duration", "Clip length must be a number.")
            return None

        if duration < 1.0 or duration > 20.0:
            messagebox.showwarning(
                "Duration out of range",
                "Use a clip length between 1 and 20 seconds."
            )
            return None

        if self.cap is None or not self.cap.isOpened():
            messagebox.showwarning(
                "Camera not open",
                "Open the Camo/iPhone camera (or another camera) first."
            )
            return None

        return sign, split, signer, duration

    def start_recording(self):
        if self.recording or self.is_counting_down:
            return

        values = self.validate_recording_inputs()
        if not values:
            return

        sign, split, signer, duration = values

        # Ensure sign folders exist in all splits.
        for s in SPLITS:
            (RAW_ROOT / s / sign).mkdir(parents=True, exist_ok=True)

        self._load_signs()
        self.sign_var.set(sign)

        number = self.next_clip_number(sign, split)
        output_dir = RAW_ROOT / split / sign
        filename = f"{sign}__{signer}__{split.upper()}__{number:03d}.mp4"
        output_path = output_dir / filename

        self.record_sign = sign
        self.record_split = split
        self.record_signer = signer
        self.record_number = number
        self.record_output = output_path
        self.requested_duration = duration

        self.is_counting_down = True
        self.countdown_remaining = COUNTDOWN_SECONDS
        self.start_button.config(state="disabled")
        self.stop_button.config(state="disabled")
        self.progress["value"] = 0

        self._countdown_tick()

    def _countdown_tick(self):
        if not self.is_counting_down:
            return

        if self.countdown_remaining > 0:
            self.overlay_label.config(
                text=(
                    f"Get ready: {self.countdown_remaining}\n"
                    f"{self.record_sign} | {self.record_split.upper()} | "
                    f"clip {self.record_number:03d}"
                )
            )
            self.countdown_remaining -= 1
            self.root.after(1000, self._countdown_tick)
            return

        self.is_counting_down = False
        self._begin_writer()

    def _begin_writer(self):
        if self.cap is None or not self.cap.isOpened() or self.record_output is None:
            self.start_button.config(state="normal")
            return

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps < 5 or fps > 120:
            fps = 30.0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(self.record_output),
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():
            messagebox.showerror(
                "Recording error",
                "Could not create the MP4 output file."
            )
            self.start_button.config(state="normal")
            return

        self.record_writer = writer
        self.record_start_time = time.perf_counter()
        self.record_frame_count = 0
        self.record_fps = fps
        self.record_width = width
        self.record_height = height
        self.recording = True

        self.stop_button.config(state="normal")
        self.overlay_label.config(
            text=(
                f"● RECORDING  {self.record_sign}\n"
                f"{self.record_split.upper()} clip {self.record_number:03d}"
            )
        )

    def stop_recording(self, manual=False):
        if self.is_counting_down:
            self.is_counting_down = False
            self.overlay_label.config(text="Countdown cancelled")
            self.start_button.config(state="normal")
            self.stop_button.config(state="disabled")
            return

        if not self.recording:
            return

        elapsed = max(0.0, time.perf_counter() - self.record_start_time)

        self.recording = False
        if self.record_writer is not None:
            self.record_writer.release()
            self.record_writer = None

        if self.record_output is not None and self.record_output.exists():
            self.append_metadata(
                path=self.record_output,
                sign=self.record_sign,
                split=self.record_split,
                signer=self.record_signer,
                clip_number=self.record_number,
                source="live_camera",
                duration=elapsed,
                fps=self.record_fps,
                frames=self.record_frame_count,
                width=self.record_width,
                height=self.record_height,
                camera_index=str(self.camera_index if self.camera_index is not None else ""),
            )

        self.progress["value"] = 100
        self.overlay_label.config(
            text=(
                f"Saved: {self.record_output.name if self.record_output else ''}\n"
                f"{elapsed:.1f}s | {self.record_frame_count} frames"
            )
        )

        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.refresh_counts()

    # ------------------------------ Preview ---------------------------------

    def update_preview(self):
        try:
            if self.cap is not None and self.cap.isOpened():
                ok, frame = self.cap.read()
                if ok and frame is not None:
                    if self.recording and self.record_writer is not None:
                        self.record_writer.write(frame)
                        self.record_frame_count += 1

                        elapsed = time.perf_counter() - self.record_start_time
                        pct = min(100.0, 100.0 * elapsed / self.requested_duration)
                        self.progress["value"] = pct

                        self.overlay_label.config(
                            text=(
                                f"● RECORDING  {self.record_sign} | "
                                f"{self.record_split.upper()} | "
                                f"{elapsed:.1f}/{self.requested_duration:.1f}s"
                            )
                        )

                        if elapsed >= self.requested_duration:
                            self.stop_recording(manual=False)

                    # Preview conversion
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)

                    # Fit into a 16:9-ish preview area.
                    max_w, max_h = 820, 520
                    img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
                    self.preview_photo = ImageTk.PhotoImage(img)
                    self.preview_label.config(image=self.preview_photo, text="")
        finally:
            self.root.after(15, self.update_preview)

    # ------------------------------- Imports --------------------------------

    def _current_import_values(self):
        sign = safe_component(self.sign_var.get())
        split = self.split_var.get().lower().strip()
        signer = safe_component(self.signer_var.get())

        if not sign:
            messagebox.showwarning("Missing sign", "Type or select a sign before importing.")
            return None
        if split not in SPLITS:
            messagebox.showwarning("Invalid split", "Choose train, validation, or test.")
            return None
        if not signer:
            messagebox.showwarning("Missing signer", "Enter a signer ID.")
            return None

        return sign, split, signer

    def import_current_selection(self):
        values = self._current_import_values()
        if not values:
            return
        sign, split, signer = values

        paths = filedialog.askopenfilenames(
            title=f"Import videos → {sign} / {split}",
            filetypes=[
                ("Video files", "*.mp4 *.MP4 *.mov *.MOV *.m4v *.M4V *.avi *.AVI *.mkv *.MKV"),
                ("All files", "*.*"),
            ]
        )
        if not paths:
            return

        for s in SPLITS:
            (RAW_ROOT / s / sign).mkdir(parents=True, exist_ok=True)

        imported = 0
        for src_str in paths:
            src = Path(src_str)
            if src.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            number = self.next_clip_number(sign, split)
            dest = RAW_ROOT / split / sign / (
                f"{sign}__{signer}__{split.upper()}__{number:03d}{src.suffix.lower()}"
            )
            shutil.copy2(src, dest)

            duration, fps, frames, width, height = get_video_info(dest)
            self.append_metadata(
                path=dest,
                sign=sign,
                split=split,
                signer=signer,
                clip_number=number,
                source="phone_import_current_selection",
                original_filename=src.name,
                duration=duration,
                fps=fps,
                frames=frames,
                width=width,
                height=height,
            )
            imported += 1

        self._load_signs()
        self.refresh_counts()
        messagebox.showinfo(
            "Import complete",
            f"Imported {imported} video(s) into:\n{RAW_ROOT / split / sign}"
        )

    def smart_import(self):
        paths = filedialog.askopenfilenames(
            title="Smart Import Named Phone Videos",
            filetypes=[
                ("Video files", "*.mp4 *.MP4 *.mov *.MOV *.m4v *.M4V *.avi *.AVI *.mkv *.MKV"),
                ("All files", "*.*"),
            ]
        )
        if not paths:
            return

        imported = 0
        skipped = []

        for src_str in paths:
            src = Path(src_str)
            if src.suffix.lower() not in VIDEO_EXTENSIONS:
                skipped.append(f"{src.name} — unsupported extension")
                continue

            match = PHONE_NAME_RE.match(src.stem)
            if not match:
                skipped.append(f"{src.name} — filename does not match smart-import format")
                continue

            sign = safe_component(match.group("sign"))
            signer = safe_component(match.group("signer"))
            split = match.group("split").lower()
            requested_num = int(match.group("count"))

            if not sign or not signer or split not in SPLITS:
                skipped.append(f"{src.name} — invalid sign/signer/split")
                continue

            for s in SPLITS:
                (RAW_ROOT / s / sign).mkdir(parents=True, exist_ok=True)

            # Keep the phone's requested count only if that clip number is
            # unused by every signer for this sign/split. Counts are therefore
            # unique at the sign/split level.
            ext = src.suffix.lower()
            used_numbers = self.used_clip_numbers(sign, split)

            if requested_num in used_numbers:
                number = self.next_clip_number(sign, split)
            else:
                number = requested_num

            dest = RAW_ROOT / split / sign / (
                f"{sign}__{signer}__{split.upper()}__{number:03d}{ext}"
            )

            # Absolute final safeguard: never overwrite an existing file.
            while dest.exists():
                number = self.next_clip_number(sign, split)
                dest = RAW_ROOT / split / sign / (
                    f"{sign}__{signer}__{split.upper()}__{number:03d}{ext}"
                )

            shutil.copy2(src, dest)

            duration, fps, frames, width, height = get_video_info(dest)
            self.append_metadata(
                path=dest,
                sign=sign,
                split=split,
                signer=signer,
                clip_number=number,
                source="phone_smart_import",
                original_filename=src.name,
                duration=duration,
                fps=fps,
                frames=frames,
                width=width,
                height=height,
            )
            imported += 1

        self._load_signs()
        self.refresh_counts()

        msg = f"Imported {imported} video(s)."
        if skipped:
            preview = "\n".join(skipped[:10])
            if len(skipped) > 10:
                preview += f"\n...and {len(skipped) - 10} more."
            msg += f"\n\nSkipped:\n{preview}"

        messagebox.showinfo("Smart import complete", msg)

    # -------------------------------- Close ---------------------------------

    def on_close(self):
        try:
            if self.recording:
                self.stop_recording(manual=True)
            if self.cap is not None:
                self.cap.release()
        finally:
            self.root.destroy()


def main():
    root = tk.Tk()
    app = DatasetCollectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
