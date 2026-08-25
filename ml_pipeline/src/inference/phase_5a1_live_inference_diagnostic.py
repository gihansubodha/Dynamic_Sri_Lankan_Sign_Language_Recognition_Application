from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5A.1 — Live Inference Diagnostic Smoke
# =============================================================================
#
# PURPOSE
# -------
# Connect the already-frozen Model v1 to a live camera/Camo stream WITHOUT
# changing Model v1 and WITHOUT choosing NO-SIGN/UNCERTAIN thresholds yet.
#
# This is a diagnostic integration stage only:
#   Camera -> frozen MediaPipe feature extraction -> exact frozen frame
#   normalization -> rolling 64-frame buffer -> frozen Transformer Model v1
#   -> raw top-class probabilities / confidence / decision margin.
#
# IMPORTANT
# ---------
# - Dataset v1 TEST is already consumed and is NOT read here.
# - Model v1 is not retrained, retuned or modified.
# - No confidence threshold is selected from TEST.
# - Raw argmax is displayed as DIAGNOSTIC ONLY, not as a validated live sign.
# - Video is NOT saved.
# - Optional CSV logging stores only diagnostic prediction metadata.
#
# Expected project placement:
#   Codes\ml_pipeline\src\inference\phase_5a1_live_inference_diagnostic.py
# =============================================================================

import argparse
import csv
import hashlib
import importlib.util
import json
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# Project / frozen contract paths
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

FINAL_FREEZE_DIR = (
    DATASET_DIR
    / "06_models"
    / "frozen"
    / "model_v1_final"
)

FINAL_FREEZE_MANIFEST = (
    FINAL_FREEZE_DIR
    / "FINAL_MODEL_V1_MANIFEST.json"
)

FINAL_CHECKPOINT = (
    FINAL_FREEZE_DIR
    / "best_transformer_model_v1.pt"
)

FROZEN_PHASE2B_SOURCE = (
    FINAL_FREEZE_DIR
    / "source"
    / "phase_2b1_extract_landmarks.py"
)

FROZEN_PHASE2C_SOURCE = (
    FINAL_FREEZE_DIR
    / "source"
    / "phase_2c1_prepare_sequences.py"
)

CANONICAL_MEDIAPIPE_MODEL = (
    ML_PIPELINE_DIR
    / "models"
    / "mediapipe"
    / "holistic_landmarker.task"
)

LOG_ROOT = (
    DATASET_DIR
    / "08_live_diagnostics"
    / "phase_5a1"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "7ee1e7cec70738aa20fc9af3b0b732f39875fe35cbc3679d7f85cc2e6b5f2f79"
)

EXPECTED_PHASE2B_SHA256 = (
    "442078da385aa6a5e9fcd6e9d98328a7a1c9a8e6fa6debc16c57750f23129341"
)

EXPECTED_PHASE2C_SHA256 = (
    "2be2da0949f9383feb9694c68f960799bd0484a312b8421aca386875adc9e3b1"
)

EXPECTED_MEDIAPIPE_MODEL_SHA256 = (
    "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"
)

EXPECTED_LABELS = [
    "Again",
    "Ayubowan",
    "Baby",
    "Dont_Know",
    "Food",
    "Help",
    "How_are_you",
    "How_many",
    "How_much",
    "I",
    "One",
    "Police",
    "Problem",
    "Road",
    "Small",
    "Thank_you",
    "Time",
    "Where",
    "Wrong",
    "You",
]

TARGET_FRAMES = 64
FEATURE_WIDTH = 258
FEATURE_VERSION = "ssl_v1_body_centered_64x258"

# Exact original selected Transformer architecture.
D_MODEL = 128
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 2
FFN_WIDTH = 256
INPUT_DROPOUT = 0.20
TRANSFORMER_DROPOUT = 0.20
CLASSIFIER_DROPOUT = 0.30
EXPECTED_PARAMETER_COUNT = 309_140


# =============================================================================
# Utilities / verification
# =============================================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


def fail(message):
    raise SystemExit(
        "\nPHASE 5A.1 LIVE DIAGNOSTIC ABORTED\n"
        "=================================\n"
        + message
    )


def import_module_from_file(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        fail(f"Could not import frozen source:\n{path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_frozen_contract():
    required = [
        FINAL_FREEZE_MANIFEST,
        FINAL_CHECKPOINT,
        FROZEN_PHASE2B_SOURCE,
        FROZEN_PHASE2C_SOURCE,
        CANONICAL_MEDIAPIPE_MODEL,
    ]

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        fail(
            "Required frozen artifact(s) missing:\n"
            + "\n".join(missing)
        )

    with FINAL_FREEZE_MANIFEST.open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    if manifest.get("freeze_status") != "FROZEN":
        fail("FINAL_MODEL_V1_MANIFEST.json does not report FROZEN.")

    selected = manifest.get("selected_model", {})

    if selected.get("labels") != EXPECTED_LABELS:
        fail("Frozen label order does not match expected Model v1 order.")

    if selected.get("input_shape") != [TARGET_FRAMES, FEATURE_WIDTH]:
        fail("Frozen input shape is not 64x258.")

    if selected.get("feature_version") != FEATURE_VERSION:
        fail("Frozen feature version mismatch.")

    hashes = {
        "checkpoint": sha256_file(FINAL_CHECKPOINT),
        "phase2b": sha256_file(FROZEN_PHASE2B_SOURCE),
        "phase2c": sha256_file(FROZEN_PHASE2C_SOURCE),
        "mediapipe_model": sha256_file(CANONICAL_MEDIAPIPE_MODEL),
    }

    expected = {
        "checkpoint": EXPECTED_CHECKPOINT_SHA256,
        "phase2b": EXPECTED_PHASE2B_SHA256,
        "phase2c": EXPECTED_PHASE2C_SHA256,
        "mediapipe_model": EXPECTED_MEDIAPIPE_MODEL_SHA256,
    }

    for key, actual in hashes.items():
        if actual != expected[key]:
            fail(
                f"{key} SHA-256 mismatch.\n"
                f"Expected: {expected[key]}\n"
                f"Actual:   {actual}"
            )

    return manifest, hashes


# =============================================================================
# Frozen Transformer
# =============================================================================

class CompactTransformerClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.input_projection = nn.Sequential(
            nn.Linear(
                FEATURE_WIDTH,
                D_MODEL,
            ),
            nn.GELU(),
            nn.Dropout(
                INPUT_DROPOUT
            ),
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                TARGET_FRAMES,
                D_MODEL,
            )
        )

        nn.init.normal_(
            self.position_embedding,
            mean=0.0,
            std=0.02,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NUM_HEADS,
            dim_feedforward=FFN_WIDTH,
            dropout=TRANSFORMER_DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_ENCODER_LAYERS,
            norm=nn.LayerNorm(
                D_MODEL
            ),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(
                CLASSIFIER_DROPOUT
            ),
            nn.Linear(
                D_MODEL,
                len(EXPECTED_LABELS),
            ),
        )

    def forward(self, x):
        x = self.input_projection(x)

        x = (
            x
            + self.position_embedding[
                :,
                :x.shape[1],
                :,
            ]
        )

        x = self.encoder(x)
        x = torch.mean(
            x,
            dim=1,
        )

        return self.classifier(x)


def load_frozen_model(device):
    checkpoint = torch.load(
        FINAL_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    if checkpoint.get("feature_version") != FEATURE_VERSION:
        fail("Checkpoint feature version mismatch.")

    if int(checkpoint.get("target_frames", -1)) != TARGET_FRAMES:
        fail("Checkpoint target_frames mismatch.")

    if int(checkpoint.get("feature_width", -1)) != FEATURE_WIDTH:
        fail("Checkpoint feature_width mismatch.")

    if checkpoint.get("labels") != EXPECTED_LABELS:
        fail("Checkpoint label order mismatch.")

    model = CompactTransformerClassifier().to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if parameter_count != EXPECTED_PARAMETER_COUNT:
        fail(
            f"Reconstructed parameter count {parameter_count} "
            f"!= expected {EXPECTED_PARAMETER_COUNT}."
        )

    state_dict = checkpoint.get("state_dict")

    if state_dict is None:
        fail("Checkpoint does not contain state_dict.")

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()
    return model, checkpoint


# =============================================================================
# Camera / live inference helpers
# =============================================================================

def open_camera(index: int, width: int | None, height: int | None):
    # DirectShow is usually the most reliable backend for Camo on Windows.
    cap = cv2.VideoCapture(
        index,
        cv2.CAP_DSHOW,
    )

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        fail(
            f"Could not open camera index {index}. "
            "Run with --list-cameras to inspect available indices."
        )

    if width is not None:
        cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            width,
        )

    if height is not None:
        cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            height,
        )

    return cap


def list_cameras(max_index: int = 10):
    print("Scanning camera indices...")

    found = []

    for index in range(max_index):
        cap = cv2.VideoCapture(
            index,
            cv2.CAP_DSHOW,
        )

        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)

        if cap.isOpened():
            ok, frame = cap.read()

            if ok and frame is not None:
                height, width = frame.shape[:2]

                print(
                    f"  index {index}: OPEN "
                    f"({width}x{height})"
                )

                found.append(index)

        cap.release()

    if not found:
        print("No camera indices opened successfully.")

    return found


def draw_text(
    frame,
    text,
    x,
    y,
    scale=0.62,
    thickness=2,
    background=True,
):
    font = cv2.FONT_HERSHEY_SIMPLEX

    if background:
        (width, height), baseline = cv2.getTextSize(
            text,
            font,
            scale,
            thickness,
        )

        cv2.rectangle(
            frame,
            (x - 5, y - height - 7),
            (x + width + 5, y + baseline + 5),
            (0, 0, 0),
            -1,
        )

    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def make_log_writer():
    LOG_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    path = (
        LOG_ROOT
        / f"live_diagnostic_{stamp}.csv"
    )

    file = path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    )

    fields = [
        "utc_time",
        "elapsed_seconds",
        "camera_frame_number",
        "buffer_frames",
        "top1_label",
        "top1_probability",
        "top2_label",
        "top2_probability",
        "decision_margin",
        "top3_label",
        "top3_probability",
        "inference_ms",
        "rolling_any_hand_percent",
        "rolling_both_hands_percent",
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fields,
    )

    writer.writeheader()

    return path, file, writer


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Live camera/Camo diagnostic inference using the frozen "
            "Sinhala Sign Language Transformer Model v1."
        )
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV camera index. Default: 0.",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested camera width. Default: 1280.",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested camera height. Default: 720.",
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=4,
        help=(
            "Run classifier every N accepted pose frames once the 64-frame "
            "buffer is full. Default: 4."
        ),
    )

    parser.add_argument(
        "--log",
        action="store_true",
        help=(
            "Write diagnostic prediction metadata to CSV. "
            "No video is saved."
        ),
    )

    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Scan camera indices 0-9 and exit.",
    )

    args = parser.parse_args()

    if args.list_cameras:
        list_cameras()
        return

    if args.stride <= 0:
        fail("--stride must be >= 1.")

    print("=" * 94)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5A.1 — LIVE INFERENCE DIAGNOSTIC SMOKE")
    print("=" * 94)
    print()

    manifest, hashes = verify_frozen_contract()

    # Import exact frozen preprocessing sources.
    phase2b = import_module_from_file(
        "ssl_frozen_phase2b",
        FROZEN_PHASE2B_SOURCE,
    )

    phase2c = import_module_from_file(
        "ssl_frozen_phase2c",
        FROZEN_PHASE2C_SOURCE,
    )

    # Rebind only the MediaPipe model path because the frozen source lives
    # inside the model freeze directory rather than its original project path.
    phase2b.MODEL_PATH = CANONICAL_MEDIAPIPE_MODEL

    if phase2b.TOTAL_FEATURES != FEATURE_WIDTH:
        fail("Frozen Phase 2B feature width is not 258.")

    if phase2c.TOTAL_FEATURES != FEATURE_WIDTH:
        fail("Frozen Phase 2C feature width is not 258.")

    if phase2c.TARGET_FRAMES != TARGET_FRAMES:
        fail("Frozen Phase 2C target length is not 64.")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, checkpoint = load_frozen_model(
        device
    )

    device_description = (
        f"CUDA - {torch.cuda.get_device_name(0)}"
        if device.type == "cuda"
        else "CPU"
    )

    print("Frozen model status       : VERIFIED")
    print(f"Checkpoint SHA-256        : {hashes['checkpoint']}")
    print(f"Frozen Phase 2B SHA-256   : {hashes['phase2b']}")
    print(f"Frozen Phase 2C SHA-256   : {hashes['phase2c']}")
    print(f"MediaPipe asset SHA-256   : {hashes['mediapipe_model']}")
    print(f"Device                    : {device_description}")
    print(f"Input contract            : {TARGET_FRAMES}x{FEATURE_WIDTH}")
    print(f"Camera index              : {args.camera}")
    print(f"Inference stride          : {args.stride}")
    print()
    print("IMPORTANT: raw argmax is DIAGNOSTIC ONLY.")
    print("NO-SIGN / UNCERTAIN thresholds are NOT selected in this stage.")
    print("Dataset v1 TEST is NOT read.")
    print()

    cap = open_camera(
        args.camera,
        args.width,
        args.height,
    )

    options = phase2b.build_holistic_options()
    Vision = mp.tasks.vision

    feature_buffer = deque(
        maxlen=TARGET_FRAMES
    )

    mask_buffer = deque(
        maxlen=TARGET_FRAMES
    )

    log_path = None
    log_file = None
    log_writer = None

    if args.log:
        (
            log_path,
            log_file,
            log_writer,
        ) = make_log_writer()

        print(f"Diagnostic CSV log       : {log_path}")
        print()

    start_time = time.perf_counter()
    last_mediapipe_timestamp_ms = -1

    camera_frame_number = 0
    accepted_pose_frames = 0
    rejected_pose_frames = 0
    prediction_count = 0

    last_prediction = None
    last_inference_ms = None

    display_fps = 0.0
    fps_counter = 0
    fps_started = time.perf_counter()

    try:
        with Vision.HolisticLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:
                ok, frame = cap.read()

                if not ok or frame is None:
                    print("Camera frame read failed.")
                    break

                camera_frame_number += 1
                fps_counter += 1

                now = time.perf_counter()
                elapsed_seconds = now - start_time

                # VIDEO mode requires monotonically increasing integer ms.
                timestamp_ms = int(
                    round(
                        elapsed_seconds
                        * 1000.0
                    )
                )

                if timestamp_ms <= last_mediapipe_timestamp_ms:
                    timestamp_ms = last_mediapipe_timestamp_ms + 1

                last_mediapipe_timestamp_ms = timestamp_ms

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                pose_values, pose_present = phase2b.extract_pose(
                    result
                )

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
                ).astype(
                    np.float32,
                    copy=False,
                )

                frame_mask = np.array(
                    [
                        pose_present,
                        left_present,
                        right_present,
                    ],
                    dtype=np.uint8,
                )

                frame_accepted = False

                # TRAIN/VALIDATION/TEST had pose available for all accepted
                # sequence frames. A live frame without pose cannot be
                # body-centred safely, so it is skipped rather than fabricated.
                if pose_present:
                    try:
                        normalized_features, _ = phase2c.normalize_frame(
                            raw_features,
                            frame_mask,
                        )

                        feature_buffer.append(
                            normalized_features
                        )

                        mask_buffer.append(
                            frame_mask
                        )

                        accepted_pose_frames += 1
                        frame_accepted = True

                    except Exception:
                        rejected_pose_frames += 1

                else:
                    rejected_pose_frames += 1

                buffer_full = (
                    len(feature_buffer)
                    == TARGET_FRAMES
                )

                should_infer = (
                    buffer_full
                    and frame_accepted
                    and (
                        accepted_pose_frames
                        % args.stride
                        == 0
                    )
                )

                if should_infer:
                    sequence = np.stack(
                        feature_buffer,
                        axis=0,
                    ).astype(
                        np.float32,
                        copy=False,
                    )

                    if sequence.shape != (
                        TARGET_FRAMES,
                        FEATURE_WIDTH,
                    ):
                        fail(
                            "Live rolling buffer shape drifted from 64x258."
                        )

                    tensor = torch.from_numpy(
                        sequence
                    ).unsqueeze(
                        0
                    ).to(
                        device
                    )

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    inference_started = time.perf_counter()

                    with torch.no_grad():
                        logits = model(
                            tensor
                        )

                        probabilities = torch.softmax(
                            logits,
                            dim=1,
                        )[0]

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    last_inference_ms = (
                        time.perf_counter()
                        - inference_started
                    ) * 1000.0

                    probabilities_np = (
                        probabilities
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    top_indices = np.argsort(
                        probabilities_np
                    )[::-1][:3]

                    top1 = int(top_indices[0])
                    top2 = int(top_indices[1])
                    top3 = int(top_indices[2])

                    confidence = float(
                        probabilities_np[
                            top1
                        ]
                    )

                    second_confidence = float(
                        probabilities_np[
                            top2
                        ]
                    )

                    margin = (
                        confidence
                        - second_confidence
                    )

                    rolling_masks = np.stack(
                        mask_buffer,
                        axis=0,
                    )

                    either_hand = np.logical_or(
                        rolling_masks[:, 1] == 1,
                        rolling_masks[:, 2] == 1,
                    )

                    both_hands = np.logical_and(
                        rolling_masks[:, 1] == 1,
                        rolling_masks[:, 2] == 1,
                    )

                    any_hand_percent = float(
                        either_hand.mean()
                        * 100.0
                    )

                    both_hands_percent = float(
                        both_hands.mean()
                        * 100.0
                    )

                    last_prediction = {
                        "top1_label":
                            EXPECTED_LABELS[
                                top1
                            ],

                        "top1_probability":
                            confidence,

                        "top2_label":
                            EXPECTED_LABELS[
                                top2
                            ],

                        "top2_probability":
                            second_confidence,

                        "decision_margin":
                            margin,

                        "top3_label":
                            EXPECTED_LABELS[
                                top3
                            ],

                        "top3_probability":
                            float(
                                probabilities_np[
                                    top3
                                ]
                            ),

                        "rolling_any_hand_percent":
                            any_hand_percent,

                        "rolling_both_hands_percent":
                            both_hands_percent,
                    }

                    prediction_count += 1

                    if log_writer is not None:
                        log_writer.writerow(
                            {
                                "utc_time":
                                    utc_now(),

                                "elapsed_seconds":
                                    round(
                                        elapsed_seconds,
                                        4,
                                    ),

                                "camera_frame_number":
                                    camera_frame_number,

                                "buffer_frames":
                                    len(
                                        feature_buffer
                                    ),

                                "top1_label":
                                    last_prediction[
                                        "top1_label"
                                    ],

                                "top1_probability":
                                    round(
                                        confidence,
                                        8,
                                    ),

                                "top2_label":
                                    last_prediction[
                                        "top2_label"
                                    ],

                                "top2_probability":
                                    round(
                                        second_confidence,
                                        8,
                                    ),

                                "decision_margin":
                                    round(
                                        margin,
                                        8,
                                    ),

                                "top3_label":
                                    last_prediction[
                                        "top3_label"
                                    ],

                                "top3_probability":
                                    round(
                                        last_prediction[
                                            "top3_probability"
                                        ],
                                        8,
                                    ),

                                "inference_ms":
                                    round(
                                        last_inference_ms,
                                        4,
                                    ),

                                "rolling_any_hand_percent":
                                    round(
                                        any_hand_percent,
                                        3,
                                    ),

                                "rolling_both_hands_percent":
                                    round(
                                        both_hands_percent,
                                        3,
                                    ),
                            }
                        )

                        log_file.flush()

                # FPS update roughly once/second.
                fps_elapsed = (
                    time.perf_counter()
                    - fps_started
                )

                if fps_elapsed >= 1.0:
                    display_fps = (
                        fps_counter
                        / fps_elapsed
                    )

                    fps_counter = 0
                    fps_started = time.perf_counter()

                # -----------------------------------------------------------------
                # Display
                # -----------------------------------------------------------------
                overlay = frame.copy()

                draw_text(
                    overlay,
                    "PHASE 5A.1 - DIAGNOSTIC ONLY",
                    15,
                    30,
                    scale=0.72,
                )

                draw_text(
                    overlay,
                    f"Buffer: {len(feature_buffer)}/{TARGET_FRAMES}",
                    15,
                    60,
                )

                draw_text(
                    overlay,
                    f"Camera/MediaPipe loop FPS: {display_fps:.1f}",
                    15,
                    90,
                )

                hand_state = (
                    f"Pose:{int(bool(pose_present))} "
                    f"L:{int(bool(left_present))} "
                    f"R:{int(bool(right_present))}"
                )

                draw_text(
                    overlay,
                    hand_state,
                    15,
                    120,
                )

                if not buffer_full:
                    draw_text(
                        overlay,
                        "Collecting rolling 64-frame context...",
                        15,
                        165,
                        scale=0.75,
                    )

                elif last_prediction is None:
                    draw_text(
                        overlay,
                        "Buffer ready - waiting for diagnostic inference...",
                        15,
                        165,
                        scale=0.72,
                    )

                else:
                    draw_text(
                        overlay,
                        (
                            "RAW ARGMAX: "
                            f"{last_prediction['top1_label']} "
                            f"{last_prediction['top1_probability'] * 100:.1f}%"
                        ),
                        15,
                        165,
                        scale=0.82,
                    )

                    draw_text(
                        overlay,
                        (
                            f"2nd: {last_prediction['top2_label']} "
                            f"{last_prediction['top2_probability'] * 100:.1f}%"
                        ),
                        15,
                        198,
                    )

                    draw_text(
                        overlay,
                        (
                            f"Margin: "
                            f"{last_prediction['decision_margin'] * 100:.1f}%"
                        ),
                        15,
                        228,
                    )

                    draw_text(
                        overlay,
                        (
                            f"Model inference: "
                            f"{last_inference_ms:.2f} ms"
                        ),
                        15,
                        258,
                    )

                    draw_text(
                        overlay,
                        (
                            "WARNING: not a validated SIGN / "
                            "NO-SIGN decision"
                        ),
                        15,
                        300,
                        scale=0.68,
                    )

                draw_text(
                    overlay,
                    "Press Q to quit",
                    15,
                    overlay.shape[0] - 20,
                    scale=0.58,
                )

                cv2.imshow(
                    "Sinhala Sign Language - Phase 5A.1 Live Diagnostic",
                    overlay,
                )

                key = (
                    cv2.waitKey(1)
                    & 0xFF
                )

                if key in (
                    ord("q"),
                    ord("Q"),
                    27,
                ):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

        if log_file is not None:
            log_file.close()

    print()
    print("=" * 94)
    print("PHASE 5A.1 LIVE DIAGNOSTIC CLOSED")
    print("=" * 94)
    print(f"Camera frames read         : {camera_frame_number}")
    print(f"Pose frames accepted       : {accepted_pose_frames}")
    print(f"Pose frames skipped        : {rejected_pose_frames}")
    print(f"Diagnostic predictions     : {prediction_count}")
    print("Dataset v1 TEST read       : NO")
    print("Model v1 modified          : NO")
    print("Threshold calibration done : NO")

    if log_path is not None:
        print(f"Diagnostic log:\n{log_path}")

    print()
    print("NEXT:")
    print(
        "If this integration works correctly, collect a separate live "
        "calibration dataset for SIGN / UNCERTAIN / NO-SIGN and temporal "
        "stability rules. Do not derive those thresholds from Dataset v1 TEST."
    )


if __name__ == "__main__":
    main()
