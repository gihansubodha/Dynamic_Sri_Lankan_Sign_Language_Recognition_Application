from __future__ import annotations

# Sinhala Sign Language App
# End-User Desktop Application UI v1.0.0
#
# IMPORTANT GOVERNANCE RULE
# -------------------------
# This file is an APPLICATION / UI layer around the already validated Phase 5E.1
# recognition implementation. It must NOT change Model v1, preprocessing, the RF
# serving gate, the gate threshold, temporal confirmation, pose-reset behaviour,
# label order, or the live inference stride used by the validated implementation.
#
# Frozen recognition contract preserved here:
#   Camera / Camo
#       -> frozen MediaPipe Holistic
#       -> frozen 64 x 258 body-centred preprocessing
#       -> frozen Compact Transformer Model v1
#       -> frozen 28-feature diagnostic Random Forest gate
#       -> gate probability >= 0.65
#       -> 3-prediction temporal window, persistence >= 0.60 (2-of-3)
#       -> 8-frame pose-loss reset
#       -> SIGN / UNCERTAIN / NO SIGN
#
# Additionally preserved from the validated Phase 5E.1 live implementation:
#   - inference stride = 4 accepted pose frames
#
# The Phase 5E.1 source is imported unchanged and its frozen-contract helpers,
# model class, feature construction, camera probing, and motion calculations are
# reused directly. This Phase 6 file changes presentation and application control,
# not the recognition algorithm.

import hashlib
import importlib.util
import json
import queue
import threading
import time
import traceback
import asyncio
import tempfile
import os
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import messagebox, ttk
import tkinter.font as tkfont


# =============================================================================
# Optional Sinhala TTS
# =============================================================================
# Uses Microsoft neural Sinhala voices through edge-tts and plays the generated
# MP3 through pygame. TTS is an application/output feature only and does not
# alter Model v1 or Policy v1.
try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except Exception:
    edge_tts = None
    EDGE_TTS_AVAILABLE = False

try:
    import pygame
    PYGAME_AVAILABLE = True
except Exception:
    pygame = None
    PYGAME_AVAILABLE = False

SINHALA_TTS_VOICE = "si-LK-ThiliniNeural"   # Female Sinhala (Sri Lanka)
SINHALA_TTS_RATE = "+0%"


# =============================================================================
# Phase 5E.1 source integrity
# =============================================================================

APP_DIR = Path(__file__).resolve().parent
PHASE5E1_SOURCE = APP_DIR / "phase_5e1_integrated_frozen_live_smoke_camera_fixed.py"

# SHA-256 of the exact Phase 5E.1 source supplied for Phase 6 integration.
# If that source changes, Phase 6 refuses to start rather than silently running a
# recognition implementation different from the one used as the validated base.
EXPECTED_PHASE5E1_SOURCE_SHA256 = (
    "75bf4a3fb8c7db8e382d36bbd55a081a7b564b1af795cb50e965f4f543a0b44b"
)

# This value is not exposed as a user setting because Phase 6 must preserve the
# validated live timing behaviour.
FROZEN_INFERENCE_STRIDE = 4
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720


# =============================================================================
# Utilities
# =============================================================================


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class Phase6Error(RuntimeError):
    pass


def import_phase5e1_module():
    if not PHASE5E1_SOURCE.exists():
        raise Phase6Error(
            "The preserved Phase 5E.1 source file is missing.\n\n"
            f"Expected beside this app:\n{PHASE5E1_SOURCE}"
        )

    observed = sha256_file(PHASE5E1_SOURCE)
    if observed != EXPECTED_PHASE5E1_SOURCE_SHA256:
        raise Phase6Error(
            "Phase 5E.1 source integrity check failed.\n\n"
            "Phase 6 must use the exact validated source supplied for integration.\n"
            f"Expected SHA-256: {EXPECTED_PHASE5E1_SOURCE_SHA256}\n"
            f"Observed SHA-256: {observed}"
        )

    spec = importlib.util.spec_from_file_location(
        "ssl_phase5e1_frozen_base",
        PHASE5E1_SOURCE,
    )
    if spec is None or spec.loader is None:
        raise Phase6Error(f"Could not import preserved Phase 5E.1 source:\n{PHASE5E1_SOURCE}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P5 = import_phase5e1_module()


# =============================================================================
# Sinhala / English UI mapping
# =============================================================================


def load_ui_label_mapping() -> tuple[dict, Path]:
    """Load a UI-only mapping without changing the frozen internal label order."""

    candidates = [
        P5.DATASET_DIR / "05_metadata" / "sinhala_labels_v1.json",
        APP_DIR / "sinhala_labels_v1.json",
    ]

    mapping_path = next((path for path in candidates if path.exists()), None)
    if mapping_path is None:
        raise Phase6Error(
            "Sinhala UI mapping file was not found.\n\n"
            "Expected either:\n"
            f"1. {candidates[0]}\n"
            f"2. {candidates[1]}"
        )

    with mapping_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    internal_order = data.get("internal_label_order")
    if internal_order != P5.EXPECTED_LABELS:
        raise Phase6Error(
            "sinhala_labels_v1.json internal label order does not match frozen Model v1.\n"
            "Do not reorder, add, or remove internal labels."
        )

    labels = data.get("labels")
    if not isinstance(labels, dict):
        raise Phase6Error("sinhala_labels_v1.json has no valid 'labels' mapping.")

    missing = [label for label in P5.EXPECTED_LABELS if label not in labels]
    extras = [label for label in labels if label not in P5.EXPECTED_LABELS]
    if missing or extras:
        raise Phase6Error(
            "sinhala_labels_v1.json label set does not match frozen Model v1.\n"
            f"Missing: {missing or 'none'}\n"
            f"Extra: {extras or 'none'}"
        )

    return data, mapping_path


# =============================================================================
# Frozen recognition engine — exact Policy v1 behaviour, GUI transport only
# =============================================================================


class FrozenRecognitionEngineV1:
    """
    Background live engine used by the Phase 6 GUI.

    Recognition decisions intentionally reproduce the Phase 5E.1 loop. The only
    additions are thread stop checks and queue publication for the Tkinter UI.
    """

    def __init__(
        self,
        camera_index: int,
        frame_queue: queue.Queue,
        control_queue: queue.Queue,
        stop_event: threading.Event,
    ):
        self.camera_index = int(camera_index)
        self.frame_queue = frame_queue
        self.control_queue = control_queue
        self.stop_event = stop_event
        self.cap = None

    def _control(self, event_type: str, **payload):
        self.control_queue.put({"type": event_type, **payload})

    def _publish_frame(self, payload: dict):
        # Keep only the newest preview/state packet so the UI cannot accumulate lag.
        try:
            while True:
                self.frame_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            self.frame_queue.put_nowait(payload)
        except queue.Full:
            pass

    @staticmethod
    def _validate_frozen_policy_values(
        gate_threshold: float,
        temporal_window: int,
        persistence_ratio: float,
        pose_reset_frames: int,
        feature_order: list[str],
    ):
        # These assertions prevent accidental Phase 6 drift from Policy v1.
        if abs(gate_threshold - 0.65) > 1e-12:
            raise Phase6Error(
                f"Frozen gate threshold drifted: expected 0.65, got {gate_threshold}."
            )
        if temporal_window != 3:
            raise Phase6Error(
                f"Frozen temporal window drifted: expected 3, got {temporal_window}."
            )
        if abs(persistence_ratio - 0.60) > 1e-12:
            raise Phase6Error(
                f"Frozen persistence ratio drifted: expected 0.60, got {persistence_ratio}."
            )
        if pose_reset_frames != 8:
            raise Phase6Error(
                f"Frozen pose-loss reset drifted: expected 8, got {pose_reset_frames}."
            )
        if len(feature_order) != 28:
            raise Phase6Error(
                f"Frozen RF feature count drifted: expected 28, got {len(feature_order)}."
            )
        if FROZEN_INFERENCE_STRIDE != 4:
            raise Phase6Error("Phase 6 inference stride must remain 4.")

    def run(self):
        log_prefix = "PHASE 6 FROZEN ENGINE"
        try:
            self._control("loading", message="Verifying frozen Model v1 and Policy v1...")

            (
                model_hashes,
                serving_manifest,
                serving_contract,
                feature_contract,
            ) = P5.verify_all_frozen_contracts()

            gate_threshold = float(
                serving_contract["gate"]["probability_threshold"]
            )
            temporal_window = int(
                serving_contract["temporal_confirmation"]["window_predictions"]
            )
            persistence_ratio = float(
                serving_contract["temporal_confirmation"]["required_persistence_ratio"]
            )
            pose_reset_frames = int(
                serving_contract["pose_and_buffer"]["pose_loss_reset_frames"]
            )
            feature_order = list(feature_contract["feature_order"])

            self._validate_frozen_policy_values(
                gate_threshold,
                temporal_window,
                persistence_ratio,
                pose_reset_frames,
                feature_order,
            )

            phase2b = P5.import_module_from_file(
                "ssl_frozen_phase2b_phase6",
                P5.FROZEN_PHASE2B_SOURCE,
            )
            phase2c = P5.import_module_from_file(
                "ssl_frozen_phase2c_phase6",
                P5.FROZEN_PHASE2C_SOURCE,
            )
            phase5c2 = P5.import_module_from_file(
                "ssl_frozen_phase5c2_phase6",
                P5.FROZEN_PHASE5C2_SOURCE,
            )

            phase2b.MODEL_PATH = P5.CANONICAL_MEDIAPIPE_MODEL

            if (
                phase2b.TOTAL_FEATURES != P5.FEATURE_WIDTH
                or phase2c.TOTAL_FEATURES != P5.FEATURE_WIDTH
                or phase2c.TARGET_FRAMES != P5.TARGET_FRAMES
            ):
                raise Phase6Error("Frozen preprocessing contract mismatch.")

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            transformer = P5.load_frozen_transformer(device)
            gate_model = joblib.load(P5.FROZEN_GATE)

            gate_feature_count = int(getattr(gate_model, "n_features_in_", -1))
            if gate_feature_count != len(feature_order):
                raise Phase6Error(
                    f"Frozen RF expects {gate_feature_count} features; "
                    f"contract declares {len(feature_order)}."
                )

            device_text = (
                f"CUDA {torch.cuda.get_device_name(0)}"
                if device.type == "cuda"
                else "CPU"
            )

            self._control(
                "verified",
                message="Frozen Model v1 + Policy v1 verified",
                policy_id=serving_manifest.get("policy_id", "Policy v1"),
                checkpoint_sha256=model_hashes["checkpoint"],
                device=device_text,
                gate_threshold=gate_threshold,
                temporal_window=temporal_window,
                persistence_ratio=persistence_ratio,
                pose_reset_frames=pose_reset_frames,
                inference_stride=FROZEN_INFERENCE_STRIDE,
            )

            if self.stop_event.is_set():
                self._control("stopped")
                return

            (
                self.cap,
                primed_camera_frame,
                camera_backend_name,
            ) = P5.open_camera(
                self.camera_index,
                CAMERA_WIDTH,
                CAMERA_HEIGHT,
            )

            self._control(
                "camera_opened",
                camera_index=self.camera_index,
                backend=camera_backend_name,
            )

            options = phase2b.build_holistic_options()
            Vision = mp.tasks.vision

            feature_buffer = deque(maxlen=P5.TARGET_FRAMES)
            mask_buffer = deque(maxlen=P5.TARGET_FRAMES)
            serving_history = deque(maxlen=temporal_window)
            raw_prediction_history = []

            consecutive_pose_missing = 0
            pose_reset_latched = False
            accepted_pose_frames = 0
            accepted_since_inference = 0
            rejected_pose_frames = 0
            prediction_count = 0
            camera_frame_number = 0
            warmup_done = False

            serving_state = "NO_SIGN"
            emitted_sign = ""
            last_inference_ms = None

            start_time = time.perf_counter()
            last_mp_timestamp_ms = -1

            fps_counter = 0
            fps_started = time.perf_counter()
            display_fps = 0.0

            with Vision.HolisticLandmarker.create_from_options(options) as landmarker:
                pending_primed_frame = primed_camera_frame
                consecutive_camera_read_failures = 0

                while not self.stop_event.is_set():
                    if pending_primed_frame is not None:
                        frame = pending_primed_frame
                        pending_primed_frame = None
                        ok = True
                    else:
                        ok, frame = self.cap.read()

                    if not ok or frame is None or frame.size == 0:
                        consecutive_camera_read_failures += 1
                        if consecutive_camera_read_failures <= 15:
                            time.sleep(0.05)
                            continue
                        raise Phase6Error(
                            "Camera frame read failed repeatedly "
                            f"({consecutive_camera_read_failures} consecutive reads)."
                        )

                    consecutive_camera_read_failures = 0
                    camera_frame_number += 1
                    fps_counter += 1

                    now = time.perf_counter()
                    elapsed_seconds = now - start_time
                    timestamp_ms = int(round(elapsed_seconds * 1000.0))

                    if timestamp_ms <= last_mp_timestamp_ms:
                        timestamp_ms = last_mp_timestamp_ms + 1
                    last_mp_timestamp_ms = timestamp_ms

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)

                    pose_values, pose_present = phase2b.extract_pose(result)
                    left_values, left_present = phase2b.extract_hand(
                        result.left_hand_landmarks
                    )
                    right_values, right_present = phase2b.extract_hand(
                        result.right_hand_landmarks
                    )

                    raw_features = np.concatenate(
                        [
                            pose_values.reshape(-1),
                            left_values.reshape(-1),
                            right_values.reshape(-1),
                        ],
                        axis=0,
                    ).astype(np.float32, copy=False)

                    frame_mask = np.asarray(
                        [pose_present, left_present, right_present],
                        dtype=np.uint8,
                    )

                    frame_accepted = False

                    # ---------------------------------------------------------
                    # EXACT FROZEN POSE-LOSS HANDLING FROM PHASE 5E.1
                    # ---------------------------------------------------------
                    if pose_present:
                        consecutive_pose_missing = 0
                        pose_reset_latched = False

                        try:
                            normalized, _ = phase2c.normalize_frame(
                                raw_features,
                                frame_mask,
                            )

                            feature_buffer.append(normalized)
                            mask_buffer.append(frame_mask)

                            accepted_pose_frames += 1
                            accepted_since_inference += 1
                            frame_accepted = True

                        except Exception:
                            rejected_pose_frames += 1

                    else:
                        consecutive_pose_missing += 1
                        rejected_pose_frames += 1

                        # Current pose absence suppresses output immediately.
                        serving_state = "NO_SIGN"
                        emitted_sign = ""

                        if (
                            consecutive_pose_missing >= pose_reset_frames
                            and not pose_reset_latched
                        ):
                            feature_buffer.clear()
                            mask_buffer.clear()
                            serving_history.clear()
                            raw_prediction_history.clear()

                            accepted_since_inference = 0
                            warmup_done = False
                            pose_reset_latched = True

                    buffer_full = len(feature_buffer) == P5.TARGET_FRAMES

                    # ---------------------------------------------------------
                    # EXACT MODEL WARM-UP AFTER STARTUP / RESET
                    # ---------------------------------------------------------
                    if pose_present and buffer_full and not warmup_done:
                        sequence = np.stack(feature_buffer, axis=0).astype(
                            np.float32,
                            copy=False,
                        )

                        tensor = torch.from_numpy(sequence).unsqueeze(0).to(device)

                        with torch.no_grad():
                            _ = transformer(tensor)

                        if device.type == "cuda":
                            torch.cuda.synchronize()

                        warmup_done = True
                        accepted_since_inference = 0
                        serving_state = "NO_SIGN"
                        emitted_sign = ""

                    should_infer = (
                        pose_present
                        and frame_accepted
                        and buffer_full
                        and warmup_done
                        and accepted_since_inference >= FROZEN_INFERENCE_STRIDE
                    )

                    if should_infer:
                        accepted_since_inference = 0

                        sequence = np.stack(feature_buffer, axis=0).astype(
                            np.float32,
                            copy=False,
                        )

                        if sequence.shape != (P5.TARGET_FRAMES, P5.FEATURE_WIDTH):
                            raise Phase6Error(
                                "Live feature buffer drifted from frozen 64x258."
                            )

                        tensor = torch.from_numpy(sequence).unsqueeze(0).to(device)

                        if device.type == "cuda":
                            torch.cuda.synchronize()

                        inference_started = time.perf_counter()

                        with torch.no_grad():
                            logits = transformer(tensor)
                            probabilities = torch.softmax(logits, dim=1)[0]

                        if device.type == "cuda":
                            torch.cuda.synchronize()

                        last_inference_ms = (
                            time.perf_counter() - inference_started
                        ) * 1000.0

                        probabilities_np = probabilities.detach().cpu().numpy()
                        top_indices = np.argsort(probabilities_np)[::-1][:3]

                        top1 = int(top_indices[0])
                        top2 = int(top_indices[1])
                        top3 = int(top_indices[2])

                        p1 = float(probabilities_np[top1])
                        p2 = float(probabilities_np[top2])
                        p3 = float(probabilities_np[top3])
                        margin = p1 - p2

                        masks = np.stack(mask_buffer, axis=0)
                        either_hand = np.logical_or(
                            masks[:, 1] == 1,
                            masks[:, 2] == 1,
                        )
                        both_hands = np.logical_and(
                            masks[:, 1] == 1,
                            masks[:, 2] == 1,
                        )

                        pose_motion, hand_motion, total_motion = P5.rolling_motion(
                            feature_buffer
                        )

                        current_prediction = {
                            "top1_label": P5.EXPECTED_LABELS[top1],
                            "top1_probability": p1,
                            "top2_label": P5.EXPECTED_LABELS[top2],
                            "top2_probability": p2,
                            "decision_margin": margin,
                            "top3_label": P5.EXPECTED_LABELS[top3],
                            "top3_probability": p3,
                            "rolling_any_hand_percent": float(either_hand.mean() * 100.0),
                            "rolling_both_hands_percent": float(both_hands.mean() * 100.0),
                            "rolling_pose_motion": pose_motion,
                            "rolling_hand_motion": hand_motion,
                            "rolling_total_motion": total_motion,
                        }

                        gate_vector = P5.build_current_gate_vector(
                            raw_prediction_history,
                            current_prediction,
                            phase5c2,
                            feature_order,
                        )

                        if gate_vector.shape != (1, len(feature_order)):
                            raise Phase6Error(
                                "Frozen RF live feature-vector width mismatch."
                            )

                        gate_probability = float(
                            gate_model.predict_proba(gate_vector)[0, 1]
                        )
                        prediction_count += 1

                        # -----------------------------------------------------
                        # EXACT FROZEN POLICY V1 SERVING RULE
                        # -----------------------------------------------------
                        if gate_probability < gate_threshold:
                            serving_history.clear()
                            serving_state = "NO_SIGN"
                            emitted_sign = ""

                        else:
                            raw_label = current_prediction["top1_label"]
                            serving_history.append(raw_label)

                            if len(serving_history) < temporal_window:
                                serving_state = "UNCERTAIN"
                                emitted_sign = ""

                            else:
                                counts = Counter(serving_history)
                                majority_label, majority_count = counts.most_common(1)[0]
                                persistence = majority_count / temporal_window

                                if (
                                    persistence >= persistence_ratio
                                    and majority_label == raw_label
                                ):
                                    serving_state = "SIGN"
                                    emitted_sign = raw_label
                                else:
                                    serving_state = "UNCERTAIN"
                                    emitted_sign = ""

                    # Current missing pose always overrides any stale sign.
                    if not pose_present:
                        serving_state = "NO_SIGN"
                        emitted_sign = ""

                    fps_elapsed = time.perf_counter() - fps_started
                    if fps_elapsed >= 1.0:
                        display_fps = fps_counter / fps_elapsed
                        fps_counter = 0
                        fps_started = time.perf_counter()

                    self._publish_frame(
                        {
                            "frame_bgr": frame.copy(),
                            "serving_state": serving_state,
                            "emitted_sign": emitted_sign,
                            "pose_present": bool(pose_present),
                            "left_hand_present": bool(left_present),
                            "right_hand_present": bool(right_present),
                            "buffer_frames": len(feature_buffer),
                            "warmup_done": bool(warmup_done),
                            "fps": float(display_fps),
                            "inference_ms": (
                                None
                                if last_inference_ms is None
                                else float(last_inference_ms)
                            ),
                            "device": device_text,
                            "camera_backend": camera_backend_name,
                        }
                    )

            self._control(
                "stopped",
                accepted_pose_frames=accepted_pose_frames,
                rejected_pose_frames=rejected_pose_frames,
                prediction_count=prediction_count,
            )

        except BaseException as exc:
            # Phase 5E.1 uses SystemExit for fail-fast contract checks. Convert any
            # such failure into a visible Phase 6 application error rather than
            # silently losing the background thread.
            detail = str(exc).strip() or exc.__class__.__name__
            print(f"\n{log_prefix} ERROR\n{detail}\n")
            traceback.print_exc()
            self._control("error", message=detail)

        finally:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None


# =============================================================================
# Professional end-user GUI
# =============================================================================

# =============================================================================
# Stable responsive end-user GUI
# =============================================================================

class SinhalaSignLanguageApp:
    """Responsive desktop UI around the frozen recognition engine.

    The UI intentionally hides ML internals from ordinary users.  Technical
    details remain available from the hamburger button in a separate window.
    Recognition logic is not changed here.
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
    APP_VERSION = "1.0.0"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Dynamic Sinhala Sign Language Recognition")
        self.root.configure(bg=self.BG)
        self.root.resizable(True, True)

        self.screen_width = max(900, int(self.root.winfo_screenwidth()))
        self.screen_height = max(650, int(self.root.winfo_screenheight()))
        self.compact_ui = self.screen_width < 1450 or self.screen_height < 850

        # Fit the usable desktop. On Windows, zoomed uses the work area and
        # therefore respects the taskbar better than a hard-coded resolution.
        fit_w = min(1600, max(980, int(self.screen_width * 0.94)))
        fit_h = min(940, max(650, int(self.screen_height * 0.90)))
        x = max(0, (self.screen_width - fit_w) // 2)
        y = max(0, (self.screen_height - fit_h) // 3)
        self.root.geometry(f"{fit_w}x{fit_h}+{x}+{y}")
        self.root.minsize(980, 640)
        try:
            if self.root.tk.call("tk", "windowingsystem") == "win32":
                self.root.state("zoomed")
        except tk.TclError:
            pass

        self.frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self.control_queue: queue.Queue = queue.Queue()
        self.stop_event: threading.Event | None = None
        self.engine_thread: threading.Thread | None = None
        self.engine_running = False
        self.preview_photo = None
        self.last_frame_bgr = None
        self._preview_resize_after = None

        self.previous_serving_state = "NO_SIGN"
        self.previous_emitted_sign = ""
        self.history_counts: Counter[str] = Counter()
        self.history_order: deque[str] = deque(maxlen=8)

        self.mapping_data, self.mapping_path = load_ui_label_mapping()
        self.label_map = self.mapping_data["labels"]
        self.sinhala_font_family = self._choose_sinhala_font()

        self.tech_popup = None
        self.help_popup = None
        self._closing = False
        self._poll_after_id = None


        # Sinhala TTS runs in a separate worker so camera / inference / Tkinter
        # never block while speech is generated or played.
        self.tts_enabled = True
        self.tts_queue: queue.Queue[str | None] = queue.Queue(maxsize=6)
        self.tts_stop_event = threading.Event()
        self.tts_last_text = ""
        self.tts_current_sinhala = ""
        self.tts_error_shown = False
        self.tts_thread = threading.Thread(
            target=self._tts_worker,
            name="SinhalaTTSWorker",
            daemon=True,
        )
        self.tts_thread.start()

        self.tech_vars = {
            "model_status": tk.StringVar(value="Not loaded"),
            "policy_status": tk.StringVar(value="Not loaded"),
            "preprocessing_status": tk.StringVar(value="Not verified"),
            "buffer_status": tk.StringVar(value="0 / 64"),
            "device": tk.StringVar(value="—"),
            "fps": tk.StringVar(value="0.0"),
            "inference_ms": tk.StringVar(value="—"),
            "camera_backend": tk.StringVar(value="—"),
            "camera_index": tk.StringVar(value="1"),
            "checkpoint_hash": tk.StringVar(value="—"),
            "tts_status": tk.StringVar(value="Ready" if (EDGE_TTS_AVAILABLE and PYGAME_AVAILABLE) else "Dependency missing"),
            "tts_voice": tk.StringVar(value=SINHALA_TTS_VOICE),
        }

        self._configure_styles()
        self._build_ui()
        self._set_recognition_state("NO_SIGN", "")
        self._set_preview_placeholder("Camera preview starts after Start")
        self._set_warmup(0, ready=False, pose_present=False)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._poll_after_id = self.root.after(30, self._poll_queues)

    # ------------------------------------------------------------------ fonts
    def _choose_sinhala_font(self) -> str:
        families = set(tkfont.families(self.root))
        for preferred in ("Nirmala UI", "Iskoola Pota", "Segoe UI"):
            if preferred in families:
                return preferred
        return "TkDefaultFont"

    def _configure_styles(self):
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
            background=self.CARD,
        )
        style.configure(
            "Warm.Horizontal.TProgressbar",
            troughcolor="#F8E8C7",
            background="#F4A000",
            bordercolor="#E6C57C",
            lightcolor="#F4A000",
            darkcolor="#F4A000",
            thickness=20,
        )
        style.configure(
            "Ready.Horizontal.TProgressbar",
            troughcolor="#E7F3E9",
            background=self.GREEN,
            bordercolor="#B8D9BE",
            lightcolor=self.GREEN,
            darkcolor=self.GREEN,
            thickness=20,
        )

    # ------------------------------------------------------------------- build
    def _build_ui(self):
        c = self.compact_ui

        # Header: hamburger + centred logo/title group.
        header_h = 66 if c else 84
        header = tk.Frame(self.root, bg=self.SURFACE, height=header_h)
        header.pack(fill="x")
        header.pack_propagate(False)

        self.menu_button = tk.Button(
            header,
            text="☰",
            command=self.toggle_technical_popup,
            bg=self.SURFACE,
            fg=self.ACCENT,
            activebackground="#FFF2D8",
            activeforeground=self.ACCENT_DARK,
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
            font=("Segoe UI Symbol", 26 if c else 32),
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
            text=f"Real-time sign language recognition and translation  •  v{self.APP_VERSION}",
            bg=self.SURFACE,
            fg="#4F4941",
            font=("Segoe UI", 9 if c else 11),
        ).pack(anchor="w", pady=(1, 0))

        # Main workspace.
        main = tk.Frame(self.root, bg=self.BG)
        main.pack(fill="both", expand=True, padx=10 if c else 18, pady=(5 if c else 8, 6 if c else 10))
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1, minsize=540 if c else 680)
        main.grid_columnconfigure(1, weight=0, minsize=310 if c else 360)

        left = tk.Frame(main, bg=self.BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6 if c else 10))
        left.grid_rowconfigure(0, weight=1)
        left.grid_columnconfigure(0, weight=1)

        right = tk.Frame(main, bg=self.BG, width=315 if c else 380)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_propagate(False)
        right.grid_columnconfigure(0, weight=1)

        # Camera card. Canvas prevents incoming image dimensions from changing
        # the layout; the frame is always letterboxed inside the available area.
        preview_card = tk.Frame(left, bg=self.CARD, highlightbackground=self.BORDER, highlightthickness=1)
        preview_card.grid(row=0, column=0, sticky="nsew")
        preview_card.grid_rowconfigure(0, weight=1)
        preview_card.grid_columnconfigure(0, weight=1)

        self.preview_canvas = tk.Canvas(preview_card, bg="#161616", highlightthickness=0, bd=0)
        self.preview_canvas.grid(row=0, column=0, sticky="nsew", padx=10 if c else 16, pady=10 if c else 16)
        self.preview_canvas.bind("<Configure>", self._on_preview_configure)

        self.running_badge = tk.Label(
            preview_card,
            text="●  READY",
            bg="#FFFDF8",
            fg=self.GREEN,
            font=("Segoe UI", 9 if c else 10, "bold"),
            padx=9,
            pady=4,
        )
        self.running_badge.place(x=22 if c else 28, y=20 if c else 26)

        # Warm-up / ready bar using a native ttk progress bar.
        warm = tk.Frame(left, bg=self.CARD, highlightbackground=self.BORDER, highlightthickness=1)
        warm.grid(row=1, column=0, sticky="ew", pady=(6 if c else 9, 6 if c else 9))
        warm.grid_columnconfigure(1, weight=1)
        tk.Label(warm, text="Getting Ready", bg=self.CARD, fg=self.TEXT,
                 font=("Segoe UI", 10 if c else 12, "bold")).grid(row=0, column=0, sticky="w", padx=(14,8), pady=(8,0))
        self.warmup_subtitle = tk.Label(warm, text="Preparing sign recognition...", bg=self.CARD, fg=self.MUTED,
                                        font=("Segoe UI", 8 if c else 9))
        self.warmup_subtitle.grid(row=1, column=0, sticky="w", padx=(14,8), pady=(0,8))

        progress_holder = tk.Frame(warm, bg=self.CARD, height=28)
        progress_holder.grid(row=0, column=1, rowspan=2, sticky="ew", padx=(8,8), pady=10)
        progress_holder.grid_propagate(False)
        self.warmup_progress = ttk.Progressbar(progress_holder, maximum=P5.TARGET_FRAMES, value=0,
                                               style="Warm.Horizontal.TProgressbar", mode="determinate")
        self.warmup_progress.place(relx=0, rely=0.5, relwidth=1, height=20, anchor="w")
        self.warmup_progress_text = tk.Label(progress_holder, text="WAIT...", bg="#F4A000", fg="white",
                                             font=("Segoe UI", 8, "bold"), padx=4)
        self.warmup_progress_text.place(relx=0.5, rely=0.5, anchor="center")
        self.warmup_count = tk.Label(warm, text="0 / 64", bg=self.CARD, fg="#4F4941",
                                     font=("Segoe UI", 9 if c else 10), width=7)
        self.warmup_count.grid(row=0, column=2, rowspan=2, padx=(4,12))

        # Controls aligned in one row.
        controls = tk.Frame(left, bg=self.BG)
        controls.grid(row=2, column=0, sticky="ew")
        controls.grid_columnconfigure(1, weight=1)
        controls.grid_columnconfigure(2, weight=1)
        controls.grid_columnconfigure(3, weight=0)

        camera_box = tk.Frame(controls, bg=self.CARD, highlightbackground=self.BORDER, highlightthickness=1)
        camera_box.grid(row=0, column=0, sticky="ew", padx=(0,8))
        tk.Label(camera_box, text="Camera", bg=self.CARD, fg="#514A43", font=("Segoe UI", 9 if c else 10, "bold")).pack(side="left", padx=(10,6))
        self.camera_var = tk.StringVar(value="1")
        self.camera_combo = ttk.Combobox(camera_box, textvariable=self.camera_var,
                                         values=[str(i) for i in range(10)], state="readonly",
                                         width=5, style="Camera.TCombobox")
        self.camera_combo.pack(side="left", padx=(0,8), pady=6)

        self.start_button = tk.Button(controls, text="▶  Start", command=self.start_recognition,
                                      bg=self.GREEN, fg="white", activebackground=self.GREEN_DARK,
                                      activeforeground="white", font=("Segoe UI", 11 if c else 12, "bold"),
                                      bd=0, relief="flat", cursor="hand2", padx=12, pady=8 if c else 10)
        self.start_button.grid(row=0, column=1, sticky="ew", padx=(0,8))

        self.stop_button = tk.Button(controls, text="■  Stop", command=self.stop_recognition,
                                     bg="#E6A8A3", fg="white", activebackground=self.RED_DARK,
                                     activeforeground="white", font=("Segoe UI", 11 if c else 12, "bold"),
                                     bd=0, relief="flat", cursor="hand2", padx=12, pady=8 if c else 10,
                                     state="disabled")
        self.stop_button.grid(row=0, column=2, sticky="ew", padx=(0,8))

        self.clear_result_button = tk.Button(controls, text="Clear", command=self.clear_display,
                                             bg=self.CARD, fg="#403A34", activebackground="#FFF3DC",
                                             font=("Segoe UI", 10 if c else 11, "bold"), bd=1,
                                             relief="solid", cursor="hand2", padx=14, pady=8 if c else 10)
        self.clear_result_button.grid(row=0, column=3, sticky="ew")

        # Right recognition card.
        result = tk.Frame(right, bg=self.CARD, highlightbackground=self.BORDER, highlightthickness=1)
        result.grid(row=0, column=0, sticky="ew")
        result.grid_columnconfigure(0, weight=1)

        state_row = tk.Frame(result, bg=self.CARD)
        state_row.grid(row=0, column=0, sticky="ew", padx=16, pady=(12,5))
        self.state_icon = tk.Label(state_row, text="●", bg=self.CARD, fg=self.GREY,
                                   font=("Segoe UI", 13 if c else 15, "bold"))
        self.state_icon.pack(side="left")
        self.state_text = tk.Label(state_row, text="READY", bg=self.CARD, fg=self.GREY,
                                   font=("Segoe UI", 10 if c else 11, "bold"))
        self.state_text.pack(side="left", padx=(8,0))

        self.voice_var = tk.BooleanVar(value=True)
        self.speak_button = tk.Button(
            state_row,
            text="🔊",
            command=self.speak_current_result,
            bg=self.CARD,
            fg=self.ACCENT_DARK,
            activebackground="#FFF2D8",
            activeforeground=self.ACCENT_DARK,
            font=("Segoe UI Emoji", 11 if c else 13),
            bd=0,
            relief="flat",
            cursor="hand2",
            padx=5,
            state="disabled",
        )
        self.speak_button.pack(side="right")

        self.voice_toggle = tk.Checkbutton(
            state_row,
            text="Voice",
            variable=self.voice_var,
            bg=self.CARD,
            fg="#514A43",
            activebackground=self.CARD,
            activeforeground=self.TEXT,
            selectcolor=self.CARD,
            font=("Segoe UI", 8 if c else 9),
            cursor="hand2",
        )
        self.voice_toggle.pack(side="right", padx=(0, 4))
        tk.Frame(result, bg=self.BORDER, height=1).grid(row=1, column=0, sticky="ew", padx=16)

        self.sinhala_result = tk.Label(result, text="—", bg=self.CARD, fg=self.BLACK,
                                       font=(self.sinhala_font_family, 27 if c else 34, "bold"),
                                       wraplength=280 if c else 340, justify="center")
        self.sinhala_result.grid(row=2, column=0, padx=16, pady=(10 if c else 16,0))
        self.sinhala_caption = tk.Label(result, text="Sinhala", bg=self.CARD, fg="#4D4740",
                                        font=("Segoe UI", 9 if c else 10), anchor="w")
        self.sinhala_caption.grid(row=3, column=0, sticky="ew", padx=18, pady=(0,7))
        tk.Frame(result, bg=self.BORDER, height=1).grid(row=4, column=0, sticky="ew", padx=16)

        self.english_result = tk.Label(result, text="Ready for a sign", bg=self.CARD, fg=self.BLACK,
                                       font=("Segoe UI", 20 if c else 25, "bold"),
                                       wraplength=280 if c else 340, justify="center")
        self.english_result.grid(row=5, column=0, padx=16, pady=(10 if c else 16,0))
        self.english_caption = tk.Label(result, text="English", bg=self.CARD, fg="#4D4740",
                                        font=("Segoe UI", 9 if c else 10), anchor="w")
        self.english_caption.grid(row=6, column=0, sticky="ew", padx=18, pady=(0,9))
        self.mapping_note = tk.Label(result, text="", bg=self.CARD, fg=self.ACCENT_DARK,
                                     font=("Segoe UI", 8), wraplength=280, justify="center")
        self.mapping_note.grid(row=7, column=0, padx=14, pady=(0,6))

        # Recent signs, repetition counts only.
        history = tk.Frame(right, bg=self.CARD, highlightbackground=self.BORDER, highlightthickness=1)
        history.grid(row=1, column=0, sticky="ew", pady=(7,0))
        history.grid_columnconfigure(0, weight=1)
        tk.Label(history, text="RECENT SIGNS", bg=self.CARD, fg="#3F3933",
                 font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0,column=0,sticky="ew",padx=14,pady=(9,5))
        self.history_rows = tk.Frame(history, bg=self.CARD)
        self.history_rows.grid(row=1,column=0,sticky="ew",padx=10,pady=(0,8))
        self._refresh_history_rows()

        # Real button: the whole card is clickable; no fragile child bindings.
        self.help_button = tk.Button(
            right,
            text="?   Need Help?\n    Click to learn how to use this application.",
            command=self.toggle_help_popup,
            bg=self.CARD,
            fg=self.TEXT,
            activebackground="#FFF2D8",
            activeforeground=self.TEXT,
            font=("Segoe UI", 9 if c else 10, "bold"),
            justify="left",
            anchor="w",
            bd=1,
            relief="solid",
            cursor="hand2",
            padx=12,
            pady=8 if c else 11,
        )
        self.help_button.grid(row=2,column=0,sticky="ew",pady=(7,0))

        self.status_bar = tk.Label(self.root, text="Choose a camera and click Start.",
                                   bg=self.BG, fg=self.MUTED, font=("Segoe UI", 8 if c else 9), anchor="w")
        self.status_bar.pack(fill="x", padx=14 if c else 22, pady=(0,4 if c else 7))

    # ------------------------------------------------------------ preview
    def _set_preview_placeholder(self, text: str):
        self.last_frame_bgr = None
        self.preview_photo = None
        self.preview_canvas.delete("all")
        w = max(100, self.preview_canvas.winfo_width())
        h = max(100, self.preview_canvas.winfo_height())
        self.preview_canvas.create_text(w/2, h/2, text=text, fill="#D2D2D2",
                                        font=("Segoe UI", 10 if self.compact_ui else 12),
                                        tags="placeholder")

    def _on_preview_configure(self, _event=None):
        if self._preview_resize_after is not None:
            try:
                self.root.after_cancel(self._preview_resize_after)
            except tk.TclError:
                pass
        self._preview_resize_after = self.root.after(60, self._redraw_preview)

    def _update_preview(self, frame_bgr: np.ndarray):
        self.last_frame_bgr = frame_bgr.copy()
        self._redraw_preview()

    def _redraw_preview(self):
        if self.last_frame_bgr is None or not self.preview_canvas.winfo_exists():
            return
        cw = max(2, int(self.preview_canvas.winfo_width()))
        ch = max(2, int(self.preview_canvas.winfo_height()))
        if cw < 40 or ch < 40:
            return
        rgb = cv2.cvtColor(self.last_frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        iw, ih = image.size
        scale = min(cw / iw, ch / ih)
        new_w = max(1, int(iw * scale))
        new_h = max(1, int(ih * scale))
        image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(image=image)
        self.preview_canvas.delete("preview")
        self.preview_canvas.delete("placeholder")
        self.preview_canvas.create_image(cw/2, ch/2, image=photo, anchor="center", tags="preview")
        self.preview_photo = photo

    # ------------------------------------------------------------ warmup
    def _set_warmup(self, buffer_frames: int, ready: bool, pose_present: bool):
        frames = max(0, min(P5.TARGET_FRAMES, int(buffer_frames)))
        self.warmup_progress.configure(value=frames,
                                       style="Ready.Horizontal.TProgressbar" if ready else "Warm.Horizontal.TProgressbar")
        self.warmup_count.configure(text=f"{frames} / {P5.TARGET_FRAMES}")
        self.tech_vars["buffer_status"].set(
            f"Ready ({frames}/{P5.TARGET_FRAMES})" if ready else f"{frames}/{P5.TARGET_FRAMES}"
        )
        if ready:
            self.warmup_progress_text.configure(text="READY", bg=self.GREEN, fg="white")
            self.warmup_subtitle.configure(text="Recognition is ready.")
        elif not pose_present and self.engine_running:
            self.warmup_progress_text.configure(text="WAIT...", bg="#F4A000", fg="white")
            self.warmup_subtitle.configure(text="Stand clearly in front of the camera.")
        else:
            self.warmup_progress_text.configure(text="WAIT...", bg="#F4A000", fg="white")
            self.warmup_subtitle.configure(text="Preparing sign recognition...")

    # --------------------------------------------------------- recognition UI
    def _set_recognition_state(self, serving_state: str, emitted_sign: str):
        if serving_state == "SIGN" and emitted_sign:
            entry = self.label_map.get(emitted_sign, {})
            english = str(entry.get("english") or emitted_sign.replace("_", " "))
            sinhala = str(entry.get("sinhala") or "").strip()
            self.state_icon.configure(text="●", fg=self.GREEN)
            self.state_text.configure(text="SIGN DETECTED", fg=self.GREEN_DARK)
            self.sinhala_result.configure(text=sinhala if sinhala else "—", fg=self.BLACK)
            self.english_result.configure(text=english, fg=self.BLACK)
            self.mapping_note.configure(text="" if sinhala else "Sinhala wording not yet verified")
            self.tts_current_sinhala = sinhala
            self.speak_button.configure(state="normal" if sinhala else "disabled")
        elif serving_state == "UNCERTAIN":
            self.state_icon.configure(text="●", fg=self.ACCENT)
            self.state_text.configure(text="UNCERTAIN", fg=self.ACCENT_DARK)
            # User-facing state text is bilingual. This does not alter Policy v1.
            self.sinhala_result.configure(text="කරුණාකර සංඥාව නැවත පෙන්වන්න", fg=self.BLACK)
            self.english_result.configure(text="Please repeat the sign", fg=self.BLACK)
            self.mapping_note.configure(text="")
            self.tts_current_sinhala = ""
            self.speak_button.configure(state="disabled")
        else:
            self.state_icon.configure(text="●", fg=self.GREY)
            self.state_text.configure(text="READY", fg=self.GREY)
            # NO_SIGN/READY is a UI state, not a model class, so its Sinhala
            # wording is intentionally defined here rather than in labels_v1.json.
            self.sinhala_result.configure(text="සංඥාවක් පෙන්වන්න", fg=self.BLACK)
            self.english_result.configure(text="Ready for a sign", fg=self.BLACK)
            self.mapping_note.configure(text="")
            self.tts_current_sinhala = ""
            self.speak_button.configure(state="disabled")

    def _record_history_event(self, serving_state: str, emitted_sign: str) -> bool:
        if serving_state != "SIGN" or not emitted_sign:
            return False
        new_event = self.previous_serving_state != "SIGN" or self.previous_emitted_sign != emitted_sign
        if not new_event:
            return False
        self.history_counts[emitted_sign] += 1
        if emitted_sign in self.history_order:
            self.history_order.remove(emitted_sign)
        self.history_order.appendleft(emitted_sign)
        self._refresh_history_rows()
        return True

    def _refresh_history_rows(self):
        if not hasattr(self, "history_rows"):
            return
        for child in self.history_rows.winfo_children():
            child.destroy()
        if not self.history_order:
            tk.Label(self.history_rows, text="No confirmed signs yet", bg=self.CARD, fg=self.MUTED,
                     font=("Segoe UI", 9)).pack(fill="x", padx=8, pady=8)
            return
        for label in list(self.history_order)[:4]:
            entry = self.label_map.get(label, {})
            english = str(entry.get("english") or label.replace("_", " "))
            row = tk.Frame(self.history_rows, bg="#FFFCF6", highlightbackground="#F1E0BB", highlightthickness=1)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=english, bg="#FFFCF6", fg=self.TEXT,
                     font=("Segoe UI", 9 if self.compact_ui else 10), anchor="w").pack(side="left", fill="x", expand=True, padx=10, pady=6)
            tk.Label(row, text=f"× {self.history_counts[label]}", bg="#FFFCF6", fg="#403A34",
                     font=("Segoe UI", 9 if self.compact_ui else 10)).pack(side="right", padx=10, pady=6)


    # --------------------------------------------------------------- Sinhala TTS
    def _enqueue_tts(self, text: str):
        text = str(text or "").strip()
        if not text:
            return
        if not (EDGE_TTS_AVAILABLE and PYGAME_AVAILABLE):
            self.tech_vars["tts_status"].set("Unavailable")
            if not self.tts_error_shown:
                self.tts_error_shown = True
                self.root.after(
                    0,
                    lambda: messagebox.showwarning(
                        "Sinhala voice unavailable",
                        "Sinhala text-to-speech needs two packages in .venv_ml:\\n\\n"
                        "pip install edge-tts pygame\\n\\n"
                        "The recognition system will continue to work normally.",
                    ),
                )
            return

        # Keep speech current: if the queue is full, remove the oldest pending item.
        try:
            self.tts_queue.put_nowait(text)
        except queue.Full:
            try:
                self.tts_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.tts_queue.put_nowait(text)
            except queue.Full:
                pass

    def speak_current_result(self):
        if self.tts_current_sinhala:
            self._enqueue_tts(self.tts_current_sinhala)

    def _speak_label_if_enabled(self, emitted_sign: str):
        if not self.voice_var.get():
            return
        entry = self.label_map.get(emitted_sign, {})
        sinhala = str(entry.get("sinhala") or "").strip()
        if sinhala:
            self._enqueue_tts(sinhala)

    def _tts_worker(self):
        audio_initialized = False
        while not self.tts_stop_event.is_set():
            try:
                text = self.tts_queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if text is None:
                break

            if not (EDGE_TTS_AVAILABLE and PYGAME_AVAILABLE):
                continue

            temp_path = None
            try:
                self.root.after(0, lambda: self.tech_vars["tts_status"].set("Speaking"))

                if not audio_initialized:
                    pygame.mixer.init()
                    audio_initialized = True

                fd, temp_name = tempfile.mkstemp(prefix="ssl_tts_", suffix=".mp3")
                os.close(fd)
                temp_path = Path(temp_name)

                communicate = edge_tts.Communicate(
                    text=text,
                    voice=SINHALA_TTS_VOICE,
                    rate=SINHALA_TTS_RATE,
                )
                communicate.save_sync(str(temp_path))

                pygame.mixer.music.load(str(temp_path))
                pygame.mixer.music.play()

                while pygame.mixer.music.get_busy() and not self.tts_stop_event.is_set():
                    time.sleep(0.05)

                try:
                    pygame.mixer.music.unload()
                except Exception:
                    pass

                self.tts_last_text = text
                self.root.after(0, lambda: self.tech_vars["tts_status"].set("Ready"))

            except Exception as exc:
                message = str(exc)
                self.root.after(0, lambda m=message: self.tech_vars["tts_status"].set("Error"))
                if not self.tts_error_shown:
                    self.tts_error_shown = True
                    self.root.after(
                        0,
                        lambda m=message: messagebox.showwarning(
                            "Sinhala voice error",
                            "Sinhala speech could not be generated.\\n\\n"
                            "Check the internet connection and TTS packages.\\n\\n"
                            f"Details: {m}",
                        ),
                    )
            finally:
                if temp_path is not None:
                    try:
                        temp_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                try:
                    self.tts_queue.task_done()
                except Exception:
                    pass

        if audio_initialized:
            try:
                pygame.mixer.music.stop()
                pygame.mixer.quit()
            except Exception:
                pass

    # -------------------------------------------------------------- popups
    def _place_popup(self, win: tk.Toplevel, width: int, height: int, side: str):
        self.root.update_idletasks()
        rw, rh = self.root.winfo_width(), self.root.winfo_height()
        rx, ry = self.root.winfo_rootx(), self.root.winfo_rooty()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width = min(width, max(420, rw - 80), sw - 80)
        height = min(height, max(420, rh - 100), sh - 100)
        x = rx + 30 if side == "left" else rx + rw - width - 30
        y = ry + 80
        x = max(20, min(x, sw - width - 20))
        y = max(20, min(y, sh - height - 20))
        win.geometry(f"{width}x{height}+{x}+{y}")

    def toggle_technical_popup(self):
        if self.tech_popup is not None and self.tech_popup.winfo_exists():
            self.tech_popup.destroy(); self.tech_popup = None; return
        self._open_technical_popup()

    def _open_technical_popup(self):
        win = tk.Toplevel(self.root)
        self.tech_popup = win
        win.title("System & Technical Details")
        win.transient(self.root)
        win.configure(bg=self.SURFACE)
        win.resizable(True, True)
        self._place_popup(win, 520, 580, "left")
        win.minsize(430, 420)
        win.protocol("WM_DELETE_WINDOW", self.toggle_technical_popup)

        notebook = ttk.Notebook(win)
        notebook.pack(fill="both", expand=True, padx=12, pady=12)

        def make_tab(title):
            frame = tk.Frame(notebook, bg=self.CARD)
            notebook.add(frame, text=title)
            return frame

        def add_rows(parent, rows):
            parent.grid_columnconfigure(1, weight=1)
            for r, (label, value) in enumerate(rows):
                tk.Label(parent, text=label, bg=self.CARD, fg="#514A43",
                         font=("Segoe UI", 9), anchor="w").grid(row=r,column=0,sticky="nw",padx=(14,10),pady=7)
                if isinstance(value, tk.StringVar):
                    tk.Label(parent, textvariable=value, bg=self.CARD, fg=self.TEXT,
                             font=("Segoe UI", 9, "bold"), anchor="e", justify="right",
                             wraplength=250).grid(row=r,column=1,sticky="ne",padx=(10,14),pady=7)
                else:
                    tk.Label(parent, text=str(value), bg=self.CARD, fg=self.TEXT,
                             font=("Segoe UI", 9, "bold"), anchor="e", justify="right",
                             wraplength=250).grid(row=r,column=1,sticky="ne",padx=(10,14),pady=7)
                tk.Frame(parent,bg="#F0E6D4",height=1).grid(row=r,column=0,columnspan=2,sticky="sew",padx=12)

        tab = make_tab("Status")
        add_rows(tab, [
            ("Model", self.tech_vars["model_status"]),
            ("Policy", self.tech_vars["policy_status"]),
            ("Preprocessing", self.tech_vars["preprocessing_status"]),
            ("Camera index", self.tech_vars["camera_index"]),
            ("Camera backend", self.tech_vars["camera_backend"]),
        ])
        tab = make_tab("Model")
        add_rows(tab, [
            ("Model type", "Compact Transformer"),
            ("Classes", "20"),
            ("Feature size", "258"),
            ("Sequence length", "64"),
            ("Parameters", "309,140"),
            ("Checkpoint SHA-256", self.tech_vars["checkpoint_hash"]),
        ])
        tab = make_tab("Policy")
        add_rows(tab, [
            ("Policy type", "Random Forest"),
            ("Diagnostic features", "28"),
            ("Gate threshold", "0.65"),
            ("Temporal confirmation", "2 of 3"),
            ("Pose-loss reset", "8 frames"),
        ])
        tab = make_tab("Performance")
        add_rows(tab, [
            ("Buffer", self.tech_vars["buffer_status"]),
            ("Inference stride", "4"),
            ("Device", self.tech_vars["device"]),
            ("Loop FPS", self.tech_vars["fps"]),
            ("Last Transformer inference", self.tech_vars["inference_ms"]),
        ])
        tab = make_tab("Application")
        add_rows(tab, [
            ("Application version", self.APP_VERSION),
            ("UI mapping file", self.mapping_path.name),
            ("Sinhala TTS", self.tech_vars["tts_status"]),
            ("Sinhala voice", self.tech_vars["tts_voice"]),
            ("TTS connection", "Online"),
        ])

    def toggle_help_popup(self):
        if self.help_popup is not None and self.help_popup.winfo_exists():
            self.help_popup.destroy(); self.help_popup = None; return
        self._open_help_popup()

    def _open_help_popup(self):
        win = tk.Toplevel(self.root)
        self.help_popup = win
        win.title("How to Use This App")
        win.transient(self.root)
        win.configure(bg=self.SURFACE)
        win.resizable(True, True)
        self._place_popup(win, 560, 640, "right")
        win.minsize(460, 460)
        win.protocol("WM_DELETE_WINDOW", self.toggle_help_popup)

        text = tk.Text(win, wrap="word", bg=self.CARD, fg=self.TEXT, relief="flat", bd=0,
                       padx=18, pady=16, font=("Segoe UI", 10))
        scroll = ttk.Scrollbar(win, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side="left", fill="both", expand=True, padx=(12,0), pady=12)
        scroll.pack(side="right", fill="y", padx=(0,12), pady=12)
        text.tag_configure("heading", font=("Segoe UI", 15, "bold"), foreground=self.TEXT, spacing3=8)
        text.tag_configure("siheading", font=(self.sinhala_font_family, 13, "bold"), foreground=self.ACCENT_DARK, spacing3=12)
        text.tag_configure("num", font=("Segoe UI", 10, "bold"), foreground=self.ACCENT_DARK)
        text.tag_configure("en", font=("Segoe UI", 10, "bold"), foreground=self.TEXT)
        text.tag_configure("si", font=(self.sinhala_font_family, 10), foreground="#554F48", spacing3=8)
        text.tag_configure("tips", font=(self.sinhala_font_family, 11, "bold"), foreground=self.ACCENT_DARK, spacing1=10, spacing3=6)

        text.insert("end", "How to Use This App\n", "heading")
        text.insert("end", "මෙම යෙදුම භාවිතා කරන ආකාරය\n\n", "siheading")
        steps = [
            ("Choose your camera.", "ඔබගේ කැමරාව තෝරන්න."),
            ("Click Start.", "Start බොත්තම ඔබන්න."),
            ("Face the camera clearly.", "කැමරාවට පැහැදිලිව මුහුණලා සිටින්න."),
            ("Show one sign at a time naturally.", "එක් වරකට එක් සංඥාවක් ස්වභාවිකව පෙන්වන්න."),
            ("Wait until recognition is ready.", "හඳුනාගැනීම සූදානම් වන තෙක් රැඳී සිටින්න."),
            ("Read the Sinhala and English result. A confirmed sign is also spoken in Sinhala.", "සිංහල සහ ඉංග්‍රීසි ප්‍රතිඵලය බලන්න. තහවුරු වූ සංඥාව සිංහලෙන් ශබ්දයෙන්ද කියවනු ලැබේ."),
            ("Use Clear to reset the display.", "ප්‍රදර්ශනය හිස් කිරීමට Clear භාවිතා කරන්න."),
            ("Click Stop when finished.", "අවසන් වූ විට Stop බොත්තම ඔබන්න."),
        ]
        for i, (en, si) in enumerate(steps, 1):
            text.insert("end", f"{i}.  ", "num")
            text.insert("end", en + "\n", "en")
            text.insert("end", "     " + si + "\n", "si")

        text.insert("end", "\nTips / උපදෙස්\n", "tips")
        tips = [
            ("Keep your hands visible.", "ඔබගේ අත් කැමරාවට පැහැදිලිව පෙනෙන ලෙස තබන්න."),
            ("Stand in good lighting.", "හොඳ ආලෝකයක් ඇති ස්ථානයක සිටින්න."),
            ("Pause briefly between signs.", "සංඥා අතර කෙටි විරාමයක් තබන්න."),
            ("Use the speaker button to hear the current Sinhala result again.", "වත්මන් සිංහල ප්‍රතිඵලය නැවත ඇසීමට ස්පීකර් බොත්තම භාවිතා කරන්න."),
        ]
        for en, si in tips:
            text.insert("end", "•  " + en + "\n", "en")
            text.insert("end", "   " + si + "\n", "si")
        text.configure(state="disabled")

    # ----------------------------------------------------------- app controls
    def start_recognition(self):
        if self.engine_running:
            return
        try:
            camera_index = int(self.camera_var.get())
        except ValueError:
            messagebox.showerror("Camera", "Select a valid camera index.")
            return

        self.tech_vars["camera_index"].set(str(camera_index))
        self.stop_event = threading.Event()
        self.engine_running = True
        self.start_button.configure(state="disabled", bg="#9BC7A5")
        self.stop_button.configure(state="normal", bg=self.RED)
        self.camera_combo.configure(state="disabled")
        self.running_badge.configure(text="●  STARTING", fg=self.ACCENT_DARK)
        self.status_bar.configure(text="Preparing recognition...")
        self.tech_vars["model_status"].set("Verifying")
        self.tech_vars["policy_status"].set("Verifying")
        self.tech_vars["preprocessing_status"].set("Verifying")
        self._set_recognition_state("NO_SIGN", "")
        self._set_warmup(0, ready=False, pose_present=False)

        engine = FrozenRecognitionEngineV1(camera_index=camera_index, frame_queue=self.frame_queue,
                                           control_queue=self.control_queue, stop_event=self.stop_event)
        self.engine_thread = threading.Thread(target=engine.run, name="FrozenRecognitionEngineV1", daemon=True)
        self.engine_thread.start()

    def stop_recognition(self):
        if not self.engine_running:
            return
        self.status_bar.configure(text="Stopping recognition...")
        self.running_badge.configure(text="●  STOPPING", fg=self.ACCENT_DARK)
        if self.stop_event is not None:
            self.stop_event.set()

    def clear_display(self):
        # UI-only clear. Frozen model/policy buffers are deliberately untouched.
        self._set_recognition_state("NO_SIGN", "")
        self.history_counts.clear()
        self.history_order.clear()
        self._refresh_history_rows()
        self.status_bar.configure(text="Display cleared. Recognition continues unchanged.")

    def _finish_stopped_ui(self):
        self.engine_running = False
        self.start_button.configure(state="normal", bg=self.GREEN)
        self.stop_button.configure(state="disabled", bg="#E6A8A3")
        self.camera_combo.configure(state="readonly")
        self.running_badge.configure(text="●  READY", fg=self.GREEN)
        self.status_bar.configure(text="Recognition stopped. Choose a camera and click Start when ready.")
        self._set_preview_placeholder("Camera preview stopped")
        self._set_recognition_state("NO_SIGN", "")
        self._set_warmup(0, ready=False, pose_present=False)
        self.previous_serving_state = "NO_SIGN"
        self.previous_emitted_sign = ""

    # ------------------------------------------------------------ engine events
    def _handle_control_event(self, event: dict):
        event_type = event.get("type")
        if event_type == "loading":
            self.status_bar.configure(text="Checking recognition components...")
        elif event_type == "verified":
            self.tech_vars["model_status"].set("Verified")
            self.tech_vars["policy_status"].set("Verified")
            self.tech_vars["preprocessing_status"].set("64×258 verified")
            self.tech_vars["device"].set(str(event.get("device", "—")))
            h = str(event.get("checkpoint_sha256", "—"))
            self.tech_vars["checkpoint_hash"].set(h[:18] + "…" if len(h) > 19 else h)
            self.status_bar.configure(text="System verified. Opening camera...")
        elif event_type == "camera_opened":
            self.running_badge.configure(text="●  RUNNING", fg=self.GREEN)
            self.tech_vars["camera_backend"].set(str(event.get("backend", "—")))
            self.status_bar.configure(text="Camera connected. Please wait for recognition to become ready.")
        elif event_type == "stopped":
            self._finish_stopped_ui()
        elif event_type == "error":
            self.engine_running = False
            self.start_button.configure(state="normal", bg=self.GREEN)
            self.stop_button.configure(state="disabled", bg="#E6A8A3")
            self.camera_combo.configure(state="readonly")
            self.running_badge.configure(text="●  ERROR", fg=self.RED)
            self.tech_vars["model_status"].set("Error")
            self.tech_vars["policy_status"].set("Error")
            self.tech_vars["preprocessing_status"].set("Unavailable")
            self.status_bar.configure(text="Recognition stopped because of an error.")
            self._set_preview_placeholder("Recognition unavailable")
            self._set_recognition_state("NO_SIGN", "")
            self._set_warmup(0, ready=False, pose_present=False)
            messagebox.showerror("Recognition error", event.get("message", "Unknown recognition error"))

    def _poll_queues(self):
        try:
            while True:
                self._handle_control_event(self.control_queue.get_nowait())
        except queue.Empty:
            pass

        latest = None
        try:
            while True:
                latest = self.frame_queue.get_nowait()
        except queue.Empty:
            pass

        if latest is not None and self.engine_running:
            frame = latest["frame_bgr"]
            serving_state = latest["serving_state"]
            emitted_sign = latest["emitted_sign"]
            self._update_preview(frame)
            self._set_recognition_state(serving_state, emitted_sign)
            new_sign_event = self._record_history_event(serving_state, emitted_sign)
            if new_sign_event:
                self._speak_label_if_enabled(emitted_sign)

            fps = float(latest.get("fps", 0.0))
            buffer_frames = int(latest.get("buffer_frames", 0))
            pose_present = bool(latest.get("pose_present", False))
            warmup_done = bool(latest.get("warmup_done", False))
            inference_ms = latest.get("inference_ms")
            self._set_warmup(buffer_frames, ready=warmup_done, pose_present=pose_present)
            self.tech_vars["fps"].set(f"{fps:.1f}")
            self.tech_vars["device"].set(str(latest.get("device", self.tech_vars["device"].get())))
            self.tech_vars["camera_backend"].set(str(latest.get("camera_backend", self.tech_vars["camera_backend"].get())))
            if inference_ms is not None:
                self.tech_vars["inference_ms"].set(f"{float(inference_ms):.2f} ms")

            if warmup_done:
                self.status_bar.configure(text="Recognition ready. Show one sign at a time naturally.")
            elif not pose_present:
                self.status_bar.configure(text="Please stand clearly in front of the camera.")
            else:
                self.status_bar.configure(text="Preparing recognition. Please wait...")

            self.previous_serving_state = serving_state
            self.previous_emitted_sign = emitted_sign

        if not self._closing and self.root.winfo_exists():
            self._poll_after_id = self.root.after(30, self._poll_queues)

    def on_close(self):
        self._closing = True
        self.tts_stop_event.set()
        try:
            self.tts_queue.put_nowait(None)
        except Exception:
            pass
        if self.stop_event is not None:
            self.stop_event.set()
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
        for popup in (self.tech_popup, self.help_popup):
            if popup is not None:
                try:
                    popup.destroy()
                except Exception:
                    pass
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        SinhalaSignLanguageApp(root)
    except Exception as exc:
        traceback.print_exc()
        try:
            messagebox.showerror("Application startup error", str(exc))
        except Exception:
            pass
        root.destroy()
        raise
    root.mainloop()


if __name__ == "__main__":
    main()
