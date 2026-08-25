from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5B.3 — Full Live Calibration Collector — Protocol v1
# =============================================================================
#
# PURPOSE
# -------
# Collect a NEW, separate live-calibration dataset for the serving layer.
#
# This is NOT Dataset v1 and is NOT used to retrain Model v1.
# It is intended only to calibrate and evaluate:
#   - SIGN vs NO-SIGN / UNCERTAIN behaviour,
#   - temporal stability / persistence,
#   - pose-loss and stale-buffer handling,
#   - motion/activity gating,
#   - live transition behaviour.
#
# Supported scenarios
# -------------------
#   sign      : one known Dataset v1 sign per active window
#   idle      : remain neutral / no intentional sign
#   unknown   : perform a deliberate NON-vocabulary hand/arm gesture
#   no_person : leave the camera frame during the active window
#
# Each repetition uses:
#   3 s countdown -> 4 s labelled ACTIVE window -> 3 s recovery
#
# The collector:
#   - verifies the frozen Model v1 and preprocessing hashes,
#   - fills the rolling 64-frame buffer,
#   - performs an explicit warm-up inference before collection,
#   - runs the same frozen MediaPipe + 64x258 body-centred pipeline,
#   - logs every camera frame,
#   - logs every model prediction,
#   - stores the intended ground-truth scenario/label,
#   - optionally saves each 4-second active video clip for audit,
#   - NEVER reads Dataset v1 TEST,
#   - NEVER changes/retrains Model v1,
#   - NEVER selects thresholds.
#
# Example
# -------
#   python .\phase_5b1_live_calibration_collector.py --camera 0 \
#       --scenario sign --label You --repetitions 3
#
# Expected placement
# ------------------
#   Codes\ml_pipeline\src\inference\phase_5b1_live_calibration_collector.py
# =============================================================================

import argparse
import csv
import hashlib
import importlib.util
import json
import math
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
# Frozen project paths / contracts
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

FULL_CALIBRATION_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "full_protocol_v1"
)

# CAL-HOLDOUT is intentionally locked until serving rules are frozen in Phase 5C.
HOLDOUT_UNLOCK_MANIFEST = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c"
    / "FROZEN_SERVING_RULES_V1.json"
)

PROTOCOL_ID = "ssl_live_calibration_protocol_v1"

CALIBRATION_PROTOCOL = {
    "cal_dev": {
        "sign_repetitions_per_label": 5,
        "idle_repetitions": 20,
        "unknown_repetitions": 25,
        "no_person_repetitions": 12,
    },
    "cal_holdout": {
        "sign_repetitions_per_label": 3,
        "idle_repetitions": 10,
        "unknown_repetitions": 15,
        "no_person_repetitions": 8,
    },
}

PROTOCOL_TOTALS = {
    "cal_dev": 157,
    "cal_holdout": 93,
}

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

D_MODEL = 128
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 2
FFN_WIDTH = 256
INPUT_DROPOUT = 0.20
TRANSFORMER_DROPOUT = 0.20
CLASSIFIER_DROPOUT = 0.30
EXPECTED_PARAMETER_COUNT = 309_140

VALID_SCENARIOS = {
    "sign",
    "idle",
    "unknown",
    "no_person",
}

# Evidence clips are written at a fixed playback rate. Because MediaPipe makes
# the live processing loop slower than the camera's nominal 30 FPS when a
# person is present, frames are duplicated according to monotonic elapsed time
# so the saved 4-second clip also plays for approximately 4 real seconds.
EVIDENCE_VIDEO_FPS = 30.0


# =============================================================================
# General utilities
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
        "\nPHASE 5B.1 CALIBRATION COLLECTOR ABORTED\n"
        "========================================\n"
        + message
    )


def import_module_from_file(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        fail(f"Could not import source:\n{path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, data):
    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def draw_text(
    frame,
    text,
    x,
    y,
    scale=0.62,
    thickness=2,
):
    font = cv2.FONT_HERSHEY_SIMPLEX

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


def draw_center_banner(
    frame,
    main_text,
    sub_text="",
    main_scale=2.2,
    main_thickness=5,
    y_center=None,
):
    """
    Large, high-contrast central instruction banner designed to be readable
    from normal dataset-recording distance.
    """
    h, w = frame.shape[:2]

    if y_center is None:
        y_center = int(h * 0.52)

    font = cv2.FONT_HERSHEY_SIMPLEX

    (main_w, main_h), main_base = cv2.getTextSize(
        main_text,
        font,
        main_scale,
        main_thickness,
    )

    sub_scale = max(0.85, main_scale * 0.42)
    sub_thickness = max(2, int(main_thickness * 0.55))

    if sub_text:
        (sub_w, sub_h), sub_base = cv2.getTextSize(
            sub_text,
            font,
            sub_scale,
            sub_thickness,
        )
    else:
        sub_w = sub_h = sub_base = 0

    padding_x = 34
    padding_y = 24
    gap = 22 if sub_text else 0

    box_w = max(main_w, sub_w) + 2 * padding_x
    box_h = (
        main_h
        + main_base
        + padding_y * 2
        + (
            sub_h
            + sub_base
            + gap
            if sub_text
            else 0
        )
    )

    x1 = max(10, int((w - box_w) / 2))
    x2 = min(w - 10, x1 + box_w)

    y1 = max(10, int(y_center - box_h / 2))
    y2 = min(h - 10, y1 + box_h)

    # Strong black background for readability from distance.
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 0, 0),
        -1,
    )

    main_x = int((w - main_w) / 2)
    main_y = y1 + padding_y + main_h

    cv2.putText(
        frame,
        main_text,
        (main_x, main_y),
        font,
        main_scale,
        (255, 255, 255),
        main_thickness,
        cv2.LINE_AA,
    )

    if sub_text:
        sub_x = int((w - sub_w) / 2)
        sub_y = main_y + main_base + gap + sub_h

        cv2.putText(
            frame,
            sub_text,
            (sub_x, sub_y),
            font,
            sub_scale,
            (255, 255, 255),
            sub_thickness,
            cv2.LINE_AA,
        )


def draw_top_status_bar(
    frame,
    sample_number,
    repetitions,
    scenario_name,
    buffer_frames,
):
    """
    Large top status strip. Kept concise so the main instruction remains
    readable even when the user is several metres from the screen.
    """
    h, w = frame.shape[:2]
    bar_h = max(72, int(h * 0.10))

    cv2.rectangle(
        frame,
        (0, 0),
        (w, bar_h),
        (0, 0, 0),
        -1,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    left = (
        f"SAMPLE {sample_number}/{repetitions}"
        if sample_number > 0
        else "WARM-UP"
    )

    right = f"{scenario_name}    BUFFER {buffer_frames}/{TARGET_FRAMES}"

    cv2.putText(
        frame,
        left,
        (20, int(bar_h * 0.70)),
        font,
        1.05,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    (rw, _), _ = cv2.getTextSize(
        right,
        font,
        0.78,
        2,
    )

    cv2.putText(
        frame,
        right,
        (max(20, w - rw - 20), int(bar_h * 0.70)),
        font,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


# =============================================================================
# Frozen verification
# =============================================================================

def verify_frozen_contract():
    required_paths = [
        FINAL_FREEZE_MANIFEST,
        FINAL_CHECKPOINT,
        FROZEN_PHASE2B_SOURCE,
        FROZEN_PHASE2C_SOURCE,
        CANONICAL_MEDIAPIPE_MODEL,
    ]

    missing = [
        str(path)
        for path in required_paths
        if not path.exists()
    ]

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
        fail("Final Model v1 manifest does not report FROZEN.")

    selected = manifest.get("selected_model", {})

    if selected.get("labels") != EXPECTED_LABELS:
        fail("Frozen label order mismatch.")

    if selected.get("input_shape") != [TARGET_FRAMES, FEATURE_WIDTH]:
        fail("Frozen input shape mismatch.")

    if selected.get("feature_version") != FEATURE_VERSION:
        fail("Frozen feature version mismatch.")

    hashes = {
        "checkpoint":
            sha256_file(FINAL_CHECKPOINT),

        "phase2b":
            sha256_file(FROZEN_PHASE2B_SOURCE),

        "phase2c":
            sha256_file(FROZEN_PHASE2C_SOURCE),

        "mediapipe_model":
            sha256_file(CANONICAL_MEDIAPIPE_MODEL),
    }

    expected = {
        "checkpoint":
            EXPECTED_CHECKPOINT_SHA256,

        "phase2b":
            EXPECTED_PHASE2B_SHA256,

        "phase2c":
            EXPECTED_PHASE2C_SHA256,

        "mediapipe_model":
            EXPECTED_MEDIAPIPE_MODEL_SHA256,
    }

    for name, actual_hash in hashes.items():
        if actual_hash != expected[name]:
            fail(
                f"{name} SHA-256 mismatch.\n"
                f"Expected: {expected[name]}\n"
                f"Actual:   {actual_hash}"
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
            f"Model parameter count {parameter_count} != "
            f"{EXPECTED_PARAMETER_COUNT}."
        )

    state_dict = checkpoint.get("state_dict")

    if state_dict is None:
        fail("Frozen checkpoint has no state_dict.")

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    return model, checkpoint


# =============================================================================
# Camera / logging
# =============================================================================

def open_camera(
    index: int,
    width: int,
    height: int,
):
    cap = cv2.VideoCapture(
        index,
        cv2.CAP_DSHOW,
    )

    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        fail(f"Could not open camera index {index}.")

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        width,
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        height,
    )

    return cap


def make_csv_writer(
    path: Path,
    fieldnames: list[str],
):
    file = path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    )

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
    )

    writer.writeheader()

    return file, writer


def scenario_instruction(
    scenario: str,
    label: str | None,
):
    if scenario == "sign":
        return (
            f"ACTIVE: perform {label} ONCE, naturally, as in Dataset v1."
        )

    if scenario == "idle":
        return (
            "ACTIVE: stay neutral. Do not intentionally perform any sign."
        )

    if scenario == "unknown":
        return (
            "ACTIVE: perform one deliberate NON-vocabulary hand/arm gesture."
        )

    if scenario == "no_person":
        return (
            "ACTIVE: remain completely outside the camera frame."
        )

    return ""


def ground_truth_label(
    scenario: str,
    sign_label: str | None,
):
    if scenario == "sign":
        return sign_label

    if scenario == "idle":
        return "__IDLE__"

    if scenario == "unknown":
        return "__UNKNOWN__"

    if scenario == "no_person":
        return "__NO_PERSON__"

    return "__UNDEFINED__"


def formal_repetition_target(
    subset: str,
    scenario: str,
):
    plan = CALIBRATION_PROTOCOL[
        subset
    ]

    if scenario == "sign":
        return int(
            plan[
                "sign_repetitions_per_label"
            ]
        )

    if scenario == "idle":
        return int(
            plan[
                "idle_repetitions"
            ]
        )

    if scenario == "unknown":
        return int(
            plan[
                "unknown_repetitions"
            ]
        )

    if scenario == "no_person":
        return int(
            plan[
                "no_person_repetitions"
            ]
        )

    fail(
        f"Unsupported formal scenario: {scenario}"
    )


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Collect a new labelled live calibration dataset for serving-layer "
            "SIGN / UNCERTAIN / NO-SIGN and temporal stability calibration."
        )
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--subset",
        type=str,
        required=True,
        choices=[
            "cal_dev",
            "cal_holdout",
        ],
        help=(
            "Formal calibration subset. CAL-HOLDOUT is automatically locked "
            "until Phase 5C serving rules are frozen."
        ),
    )

    parser.add_argument(
        "--scenario",
        type=str,
        required=True,
        choices=sorted(VALID_SCENARIOS),
    )

    parser.add_argument(
        "--label",
        type=str,
        default=None,
        help="Required only when --scenario sign.",
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help=(
            "Optional explicit repetition count. For formal collection it must "
            "equal the frozen Protocol v1 target for the selected subset/scenario."
        ),
    )

    parser.add_argument(
        "--session-note",
        type=str,
        default="",
        help=(
            "Optional short note about lighting/background/clothing/distance. "
            "Stored as metadata only."
        ),
    )

    parser.add_argument(
        "--countdown-seconds",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--active-seconds",
        type=float,
        default=4.0,
    )

    parser.add_argument(
        "--recovery-seconds",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--warmup-neutral-seconds",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=1280,
    )

    parser.add_argument(
        "--height",
        type=int,
        default=720,
    )

    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save each 4-second labelled ACTIVE clip as MP4.",
    )

    args = parser.parse_args()

    # -----------------------------------------------------------------
    # Formal Protocol v1 repetition contract
    # -----------------------------------------------------------------
    target_repetitions = formal_repetition_target(
        args.subset,
        args.scenario,
    )

    if args.repetitions is None:
        args.repetitions = target_repetitions

    if args.repetitions != target_repetitions:
        fail(
            "Formal Protocol v1 repetition-count mismatch.\n"
            f"Subset:   {args.subset}\n"
            f"Scenario: {args.scenario}\n"
            f"Required: {target_repetitions}\n"
            f"Given:    {args.repetitions}\n\n"
            "Do not change formal calibration counts."
        )

    if args.subset == "cal_holdout":
        if not HOLDOUT_UNLOCK_MANIFEST.exists():
            fail(
                "CAL-HOLDOUT IS LOCKED.\n\n"
                "Complete CAL-DEV, calibrate serving rules, and freeze them in "
                "Phase 5C first. The required unlock manifest is missing:\n"
                f"{HOLDOUT_UNLOCK_MANIFEST}"
            )

    if args.stride <= 0:
        fail("--stride must be >= 1.")

    if args.scenario == "sign":
        if args.label is None:
            fail("--label is required when --scenario sign.")

        if args.label not in EXPECTED_LABELS:
            fail(
                "Unknown sign label.\n"
                "Allowed labels:\n"
                + ", ".join(EXPECTED_LABELS)
            )
    else:
        if args.label is not None:
            fail("--label should only be supplied for --scenario sign.")

    manifest, hashes = verify_frozen_contract()

    phase2b = import_module_from_file(
        "ssl_frozen_phase2b",
        FROZEN_PHASE2B_SOURCE,
    )

    phase2c = import_module_from_file(
        "ssl_frozen_phase2c",
        FROZEN_PHASE2C_SOURCE,
    )

    phase2b.MODEL_PATH = CANONICAL_MEDIAPIPE_MODEL

    if phase2b.TOTAL_FEATURES != FEATURE_WIDTH:
        fail("Frozen Phase 2B width mismatch.")

    if phase2c.TOTAL_FEATURES != FEATURE_WIDTH:
        fail("Frozen Phase 2C width mismatch.")

    if phase2c.TARGET_FRAMES != TARGET_FRAMES:
        fail("Frozen Phase 2C frame-length mismatch.")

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

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    scenario_name = (
        f"sign_{args.label}"
        if args.scenario == "sign"
        else args.scenario
    )

    session_dir = (
        FULL_CALIBRATION_ROOT
        / args.subset
        / f"{stamp}_{scenario_name}"
    )

    sample_video_dir = (
        session_dir
        / "active_clips"
    )

    session_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    if args.save_video:
        sample_video_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

    frame_log_path = (
        session_dir
        / "frame_log.csv"
    )

    prediction_log_path = (
        session_dir
        / "prediction_log.csv"
    )

    sample_summary_path = (
        session_dir
        / "sample_summary.csv"
    )

    config_path = (
        session_dir
        / "session_config.json"
    )

    frame_fields = [
        "utc_time",
        "elapsed_seconds",
        "camera_frame_number",
        "sample_number",
        "phase",
        "ground_truth_state",
        "ground_truth_label",
        "pose_present",
        "left_hand_present",
        "right_hand_present",
        "buffer_frames",
        "consecutive_pose_missing_frames",
        "latest_top1_label",
        "latest_top1_probability",
        "latest_decision_margin",
    ]

    prediction_fields = [
        "utc_time",
        "elapsed_seconds",
        "camera_frame_number",
        "sample_number",
        "phase",
        "ground_truth_state",
        "ground_truth_label",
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
        "rolling_pose_motion",
        "rolling_hand_motion",
        "rolling_total_motion",
        "consecutive_pose_missing_frames",
    ]

    frame_file, frame_writer = make_csv_writer(
        frame_log_path,
        frame_fields,
    )

    prediction_file, prediction_writer = make_csv_writer(
        prediction_log_path,
        prediction_fields,
    )

    config = {
        "phase":
            "Phase 5B.3 Full Live Calibration Collector — Protocol v1",

        "created_utc":
            utc_now(),

        "protocol_id":
            PROTOCOL_ID,

        "subset":
            args.subset,

        "formal_subset_total_samples":
            PROTOCOL_TOTALS[
                args.subset
            ],

        "scenario":
            args.scenario,

        "sign_label":
            args.label,

        "session_note":
            args.session_note,

        "ground_truth_label":
            ground_truth_label(
                args.scenario,
                args.label,
            ),

        "repetitions":
            args.repetitions,

        "timing_seconds": {
            "countdown":
                args.countdown_seconds,

            "active":
                args.active_seconds,

            "recovery":
                args.recovery_seconds,

            "warmup_neutral":
                args.warmup_neutral_seconds,
        },

        "camera": {
            "index":
                args.camera,

            "requested_width":
                args.width,

            "requested_height":
                args.height,
        },

        "inference_stride":
            args.stride,

        "save_active_video":
            bool(
                args.save_video
            ),

        "evidence_video": {
            "output_fps":
                EVIDENCE_VIDEO_FPS,

            "timing_method":
                "timestamp_based_frame_duplication",

            "purpose":
                (
                    "Preserve the labelled ACTIVE window's real-time playback "
                    "duration even when MediaPipe lowers processing-loop FPS."
                ),
        },

        "frozen_contract": {
            "model_v1_checkpoint_sha256":
                hashes["checkpoint"],

            "phase2b_sha256":
                hashes["phase2b"],

            "phase2c_sha256":
                hashes["phase2c"],

            "mediapipe_asset_sha256":
                hashes["mediapipe_model"],

            "feature_version":
                FEATURE_VERSION,

            "input_shape":
                [
                    TARGET_FRAMES,
                    FEATURE_WIDTH,
                ],
        },

        "methodology": {
            "dataset_v1_test_read":
                False,

            "model_v1_modified":
                False,

            "thresholds_selected":
                False,

            "purpose":
                (
                    "Separate live-calibration data for serving-layer "
                    "segmentation, motion, temporal stability and "
                    "SIGN/UNCERTAIN/NO-SIGN calibration only."
                ),
        },
    }

    write_json(
        config_path,
        config,
    )

    print("=" * 96)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5B.3 — FULL LIVE CALIBRATION COLLECTOR — PROTOCOL v1")
    print("=" * 96)
    print(f"Protocol                  : {PROTOCOL_ID}")
    print(f"Subset                    : {args.subset}")
    print(f"Formal subset total       : {PROTOCOL_TOTALS[args.subset]} samples")
    print(f"Scenario                  : {args.scenario}")
    if args.label is not None:
        print(f"Sign label                : {args.label}")
    print(f"Formal repetitions        : {args.repetitions}")
    print(f"Device                    : {device_description}")
    print(f"Input                     : {TARGET_FRAMES}x{FEATURE_WIDTH}")
    print(f"Checkpoint SHA-256        : {hashes['checkpoint']}")
    print(f"Session directory         : {session_dir}")
    print()
    print("Dataset v1 TEST           : NOT READ")
    print("Model v1                  : NOT MODIFIED")
    print("Threshold selection       : NOT PERFORMED")
    print()

    cap = open_camera(
        args.camera,
        args.width,
        args.height,
    )

    actual_width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    actual_height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    actual_fps = float(
        cap.get(
            cv2.CAP_PROP_FPS
        )
    )

    if (
        not math.isfinite(
            actual_fps
        )
        or actual_fps <= 1.0
    ):
        actual_fps = 30.0

    options = phase2b.build_holistic_options()
    Vision = mp.tasks.vision

    feature_buffer = deque(
        maxlen=TARGET_FRAMES
    )

    mask_buffer = deque(
        maxlen=TARGET_FRAMES
    )

    camera_frame_number = 0
    accepted_pose_frames = 0
    skipped_pose_frames = 0
    consecutive_pose_missing = 0
    prediction_count = 0

    last_prediction = None
    last_inference_ms = None

    start_time = time.perf_counter()
    last_mp_timestamp = -1

    # Session state machine.
    STATE_WARMUP_FILL = "WARMUP_FILL"
    STATE_WARMUP_NEUTRAL = "WARMUP_NEUTRAL"
    STATE_COUNTDOWN = "COUNTDOWN"
    STATE_ACTIVE = "ACTIVE"
    STATE_RECOVERY = "RECOVERY"
    STATE_COMPLETE = "COMPLETE"

    state = STATE_WARMUP_FILL
    state_started = time.perf_counter()
    current_sample = 0

    warmup_model_called = False

    sample_rows = []
    current_sample_stats = None

    video_writer = None
    current_video_path = None
    video_active_started_monotonic = None
    video_written_frames = 0
    video_last_frame = None

    def start_video_writer(sample_number):
        if not args.save_video:
            return None, None

        video_path = (
            sample_video_dir
            / f"{scenario_name}_{sample_number:03d}.mp4"
        )

        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )

        writer = cv2.VideoWriter(
            str(video_path),
            fourcc,
            EVIDENCE_VIDEO_FPS,
            (
                actual_width,
                actual_height,
            ),
        )

        if not writer.isOpened():
            fail(
                f"Could not create MP4 writer:\n{video_path}"
            )

        return writer, video_path

    def write_timed_video_frame(frame, now_monotonic):
        """
        Preserve real-time playback duration even when the MediaPipe processing
        loop runs below the camera's nominal FPS.

        We write/duplicate frames until the MP4 frame count catches up with the
        real elapsed ACTIVE-window time at EVIDENCE_VIDEO_FPS.
        """
        nonlocal video_written_frames
        nonlocal video_last_frame

        if (
            video_writer is None
            or video_active_started_monotonic is None
        ):
            return

        video_last_frame = frame.copy()

        elapsed = max(
            0.0,
            now_monotonic
            - video_active_started_monotonic,
        )

        desired_frames = max(
            1,
            int(
                math.floor(
                    elapsed
                    * EVIDENCE_VIDEO_FPS
                )
            )
            + 1,
        )

        while video_written_frames < desired_frames:
            video_writer.write(
                video_last_frame
            )

            video_written_frames += 1

    def close_video_writer(fill_to_seconds=None):
        nonlocal video_writer
        nonlocal video_written_frames
        nonlocal video_last_frame

        if video_writer is not None:
            if (
                fill_to_seconds is not None
                and video_last_frame is not None
            ):
                target_frames = max(
                    1,
                    int(
                        round(
                            float(fill_to_seconds)
                            * EVIDENCE_VIDEO_FPS
                        )
                    ),
                )

                while video_written_frames < target_frames:
                    video_writer.write(
                        video_last_frame
                    )

                    video_written_frames += 1

            video_writer.release()
            video_writer = None

    def begin_sample(sample_number):
        nonlocal current_sample_stats
        nonlocal video_writer
        nonlocal current_video_path
        nonlocal video_active_started_monotonic
        nonlocal video_written_frames
        nonlocal video_last_frame

        video_active_started_monotonic = time.perf_counter()
        video_written_frames = 0
        video_last_frame = None

        current_sample_stats = {
            "sample_number":
                sample_number,

            "scenario":
                args.scenario,

            "ground_truth_label":
                ground_truth_label(
                    args.scenario,
                    args.label,
                ),

            "active_start_utc":
                utc_now(),

            "active_camera_frames":
                0,

            "active_pose_present_frames":
                0,

            "active_prediction_rows":
                0,

            "top1_correct_sign_rows":
                0,

            "active_video":
                "",

            "video_output_fps":
                (
                    EVIDENCE_VIDEO_FPS
                    if args.save_video
                    else ""
                ),

            "video_timing_method":
                (
                    "timestamp_based_frame_duplication"
                    if args.save_video
                    else ""
                ),
        }

        (
            video_writer,
            current_video_path,
        ) = start_video_writer(
            sample_number
        )

        if current_video_path is not None:
            current_sample_stats[
                "active_video"
            ] = str(
                current_video_path
            )

    def end_sample():
        nonlocal current_sample_stats
        nonlocal video_active_started_monotonic

        # The labelled ACTIVE contract is args.active_seconds seconds. Fill the
        # final evidence clip to that same real-time duration.
        close_video_writer(
            fill_to_seconds=(
                args.active_seconds
                if args.save_video
                else None
            )
        )

        if current_sample_stats is not None:
            current_sample_stats[
                "active_end_utc"
            ] = utc_now()

            current_sample_stats[
                "video_written_frames"
            ] = (
                video_written_frames
                if args.save_video
                else ""
            )

            current_sample_stats[
                "video_playback_seconds"
            ] = (
                round(
                    video_written_frames
                    / EVIDENCE_VIDEO_FPS,
                    6,
                )
                if args.save_video
                else ""
            )

            sample_rows.append(
                current_sample_stats
            )

            current_sample_stats = None

        video_active_started_monotonic = None

    def rolling_motion(sequence):
        if len(sequence) < 2:
            return 0.0, 0.0, 0.0

        seq = np.stack(
            sequence,
            axis=0,
        ).astype(
            np.float32,
            copy=False,
        )

        deltas = np.abs(
            np.diff(
                seq,
                axis=0,
            )
        )

        pose_motion = float(
            np.mean(
                deltas[
                    :,
                    :132,
                ]
            )
        )

        hand_motion = float(
            np.mean(
                deltas[
                    :,
                    132:258,
                ]
            )
        )

        total_motion = float(
            np.mean(
                deltas
            )
        )

        return (
            pose_motion,
            hand_motion,
            total_motion,
        )

    window_name = "Sinhala Sign Language - Phase 5B.1 Calibration Collector"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL,
    )

    cv2.resizeWindow(
        window_name,
        1280,
        720,
    )

    try:
        with Vision.HolisticLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:
                ok, frame = cap.read()

                if not ok or frame is None:
                    print("Camera read failed.")
                    break

                camera_frame_number += 1

                now = time.perf_counter()
                elapsed_seconds = (
                    now
                    - start_time
                )

                timestamp_ms = int(
                    round(
                        elapsed_seconds
                        * 1000.0
                    )
                )

                if timestamp_ms <= last_mp_timestamp:
                    timestamp_ms = (
                        last_mp_timestamp
                        + 1
                    )

                last_mp_timestamp = timestamp_ms

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                (
                    pose_values,
                    pose_present,
                ) = phase2b.extract_pose(
                    result
                )

                (
                    left_values,
                    left_present,
                ) = phase2b.extract_hand(
                    result.left_hand_landmarks
                )

                (
                    right_values,
                    right_present,
                ) = phase2b.extract_hand(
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

                frame_mask = np.asarray(
                    [
                        pose_present,
                        left_present,
                        right_present,
                    ],
                    dtype=np.uint8,
                )

                frame_accepted = False

                if pose_present:
                    try:
                        normalized, _ = phase2c.normalize_frame(
                            raw_features,
                            frame_mask,
                        )

                        feature_buffer.append(
                            normalized
                        )

                        mask_buffer.append(
                            frame_mask
                        )

                        accepted_pose_frames += 1
                        consecutive_pose_missing = 0
                        frame_accepted = True

                    except Exception:
                        skipped_pose_frames += 1
                        consecutive_pose_missing += 1

                else:
                    skipped_pose_frames += 1
                    consecutive_pose_missing += 1

                buffer_full = (
                    len(feature_buffer)
                    == TARGET_FRAMES
                )

                # -------------------------------------------------------------
                # One explicit warm-up inference before labelled collection.
                # -------------------------------------------------------------
                if (
                    state == STATE_WARMUP_FILL
                    and buffer_full
                    and not warmup_model_called
                ):
                    sequence = np.stack(
                        feature_buffer,
                        axis=0,
                    ).astype(
                        np.float32,
                        copy=False,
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

                    warmup_started = time.perf_counter()

                    with torch.no_grad():
                        _ = model(
                            tensor
                        )

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    warmup_ms = (
                        time.perf_counter()
                        - warmup_started
                    ) * 1000.0

                    warmup_model_called = True
                    state = STATE_WARMUP_NEUTRAL
                    state_started = time.perf_counter()

                    print(
                        f"Warm-up inference complete : {warmup_ms:.2f} ms"
                    )

                # -------------------------------------------------------------
                # State timing
                # -------------------------------------------------------------
                state_elapsed = (
                    time.perf_counter()
                    - state_started
                )

                if (
                    state == STATE_WARMUP_NEUTRAL
                    and state_elapsed >= args.warmup_neutral_seconds
                ):
                    current_sample = 1
                    state = STATE_COUNTDOWN
                    state_started = time.perf_counter()

                elif (
                    state == STATE_COUNTDOWN
                    and state_elapsed >= args.countdown_seconds
                ):
                    state = STATE_ACTIVE
                    state_started = time.perf_counter()
                    begin_sample(
                        current_sample
                    )

                elif (
                    state == STATE_ACTIVE
                    and state_elapsed >= args.active_seconds
                ):
                    end_sample()
                    state = STATE_RECOVERY
                    state_started = time.perf_counter()

                elif (
                    state == STATE_RECOVERY
                    and state_elapsed >= args.recovery_seconds
                ):
                    if current_sample >= args.repetitions:
                        state = STATE_COMPLETE
                    else:
                        current_sample += 1
                        state = STATE_COUNTDOWN
                        state_started = time.perf_counter()

                # -------------------------------------------------------------
                # Frozen-model inference
                # -------------------------------------------------------------
                should_infer = (
                    buffer_full
                    and frame_accepted
                    and (
                        accepted_pose_frames
                        % args.stride
                        == 0
                    )
                    and state != STATE_WARMUP_FILL
                )

                if should_infer:
                    sequence = np.stack(
                        feature_buffer,
                        axis=0,
                    ).astype(
                        np.float32,
                        copy=False,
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

                    inference_ms = (
                        time.perf_counter()
                        - inference_started
                    ) * 1000.0

                    probabilities_np = (
                        probabilities
                        .cpu()
                        .numpy()
                    )

                    top_indices = np.argsort(
                        probabilities_np
                    )[::-1][:3]

                    top1 = int(
                        top_indices[
                            0
                        ]
                    )

                    top2 = int(
                        top_indices[
                            1
                        ]
                    )

                    top3 = int(
                        top_indices[
                            2
                        ]
                    )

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

                    masks = np.stack(
                        mask_buffer,
                        axis=0,
                    )

                    either_hand = np.logical_or(
                        masks[:, 1] == 1,
                        masks[:, 2] == 1,
                    )

                    both_hands = np.logical_and(
                        masks[:, 1] == 1,
                        masks[:, 2] == 1,
                    )

                    (
                        pose_motion,
                        hand_motion,
                        total_motion,
                    ) = rolling_motion(
                        feature_buffer
                    )

                    prediction_count += 1

                    latest_gt_state = (
                        args.scenario
                        if state == STATE_ACTIVE
                        else state.lower()
                    )

                    latest_gt_label = (
                        ground_truth_label(
                            args.scenario,
                            args.label,
                        )
                        if state == STATE_ACTIVE
                        else "__NOT_ACTIVE__"
                    )

                    last_prediction = {
                        "top1_label":
                            EXPECTED_LABELS[
                                top1
                            ],

                        "top1_probability":
                            confidence,

                        "decision_margin":
                            margin,
                    }

                    prediction_writer.writerow(
                        {
                            "utc_time":
                                utc_now(),

                            "elapsed_seconds":
                                round(
                                    elapsed_seconds,
                                    6,
                                ),

                            "camera_frame_number":
                                camera_frame_number,

                            "sample_number":
                                current_sample
                                if current_sample > 0
                                else 0,

                            "phase":
                                state,

                            "ground_truth_state":
                                latest_gt_state,

                            "ground_truth_label":
                                latest_gt_label,

                            "buffer_frames":
                                len(
                                    feature_buffer
                                ),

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

                            "inference_ms":
                                inference_ms,

                            "rolling_any_hand_percent":
                                float(
                                    either_hand.mean()
                                    * 100.0
                                ),

                            "rolling_both_hands_percent":
                                float(
                                    both_hands.mean()
                                    * 100.0
                                ),

                            "rolling_pose_motion":
                                pose_motion,

                            "rolling_hand_motion":
                                hand_motion,

                            "rolling_total_motion":
                                total_motion,

                            "consecutive_pose_missing_frames":
                                consecutive_pose_missing,
                        }
                    )

                    prediction_file.flush()

                    if (
                        state == STATE_ACTIVE
                        and current_sample_stats is not None
                    ):
                        current_sample_stats[
                            "active_prediction_rows"
                        ] += 1

                        if (
                            args.scenario == "sign"
                            and EXPECTED_LABELS[
                                top1
                            ] == args.label
                        ):
                            current_sample_stats[
                                "top1_correct_sign_rows"
                            ] += 1

                # -------------------------------------------------------------
                # Frame-level log
                # -------------------------------------------------------------
                frame_gt_state = (
                    args.scenario
                    if state == STATE_ACTIVE
                    else state.lower()
                )

                frame_gt_label = (
                    ground_truth_label(
                        args.scenario,
                        args.label,
                    )
                    if state == STATE_ACTIVE
                    else "__NOT_ACTIVE__"
                )

                frame_writer.writerow(
                    {
                        "utc_time":
                            utc_now(),

                        "elapsed_seconds":
                            round(
                                elapsed_seconds,
                                6,
                            ),

                        "camera_frame_number":
                            camera_frame_number,

                        "sample_number":
                            current_sample
                            if current_sample > 0
                            else 0,

                        "phase":
                            state,

                        "ground_truth_state":
                            frame_gt_state,

                        "ground_truth_label":
                            frame_gt_label,

                        "pose_present":
                            int(
                                bool(
                                    pose_present
                                )
                            ),

                        "left_hand_present":
                            int(
                                bool(
                                    left_present
                                )
                            ),

                        "right_hand_present":
                            int(
                                bool(
                                    right_present
                                )
                            ),

                        "buffer_frames":
                            len(
                                feature_buffer
                            ),

                        "consecutive_pose_missing_frames":
                            consecutive_pose_missing,

                        "latest_top1_label":
                            (
                                last_prediction[
                                    "top1_label"
                                ]
                                if last_prediction
                                else ""
                            ),

                        "latest_top1_probability":
                            (
                                last_prediction[
                                    "top1_probability"
                                ]
                                if last_prediction
                                else ""
                            ),

                        "latest_decision_margin":
                            (
                                last_prediction[
                                    "decision_margin"
                                ]
                                if last_prediction
                                else ""
                            ),
                    }
                )

                if camera_frame_number % 10 == 0:
                    frame_file.flush()

                # -------------------------------------------------------------
                # Save active sample video if requested
                # -------------------------------------------------------------
                if (
                    state == STATE_ACTIVE
                    and current_sample_stats is not None
                ):
                    current_sample_stats[
                        "active_camera_frames"
                    ] += 1

                    if pose_present:
                        current_sample_stats[
                            "active_pose_present_frames"
                        ] += 1

                    if video_writer is not None:
                        write_timed_video_frame(
                            frame,
                            time.perf_counter(),
                        )

                # -------------------------------------------------------------
                # Large, distance-readable overlay
                # -------------------------------------------------------------
                display = frame.copy()

                draw_top_status_bar(
                    display,
                    current_sample,
                    args.repetitions,
                    f"{args.subset}:{scenario_name}",
                    len(feature_buffer),
                )

                # Keep small technical data in the corner. The collection
                # instructions/countdown themselves are deliberately very large.
                draw_text(
                    display,
                    (
                        f"Pose:{int(bool(pose_present))} "
                        f"L:{int(bool(left_present))} "
                        f"R:{int(bool(right_present))}"
                    ),
                    18,
                    112,
                    scale=0.62,
                )

                if state == STATE_WARMUP_FILL:
                    draw_center_banner(
                        display,
                        "STAND READY",
                        f"WAIT FOR BUFFER {len(feature_buffer)}/{TARGET_FRAMES}",
                        main_scale=1.75,
                        main_thickness=4,
                    )

                elif state == STATE_WARMUP_NEUTRAL:
                    remaining = max(
                        0.0,
                        args.warmup_neutral_seconds
                        - state_elapsed,
                    )

                    countdown_number = max(
                        1,
                        int(
                            math.ceil(
                                remaining
                            )
                        ),
                    )

                    draw_center_banner(
                        display,
                        str(countdown_number),
                        "STAY NEUTRAL - WARM-UP",
                        main_scale=4.4,
                        main_thickness=8,
                    )

                elif state == STATE_COUNTDOWN:
                    remaining = max(
                        0.0,
                        args.countdown_seconds
                        - state_elapsed,
                    )

                    countdown_number = max(
                        1,
                        int(
                            math.ceil(
                                remaining
                            )
                        ),
                    )

                    if args.scenario == "sign":
                        sub_text = (
                            f"GET READY: {args.label} - DO NOT START YET"
                        )
                    elif args.scenario == "no_person":
                        sub_text = "MOVE OUT OF FRAME - ACTIVE STARTS AFTER COUNTDOWN"
                    elif args.scenario == "idle":
                        sub_text = "GET READY - STAY NEUTRAL"
                    else:
                        sub_text = "GET READY - NON-VOCABULARY GESTURE"

                    draw_center_banner(
                        display,
                        str(countdown_number),
                        sub_text,
                        main_scale=4.8,
                        main_thickness=9,
                    )

                elif state == STATE_ACTIVE:
                    remaining = max(
                        0.0,
                        args.active_seconds
                        - state_elapsed,
                    )

                    active_seconds_left = max(
                        1,
                        int(
                            math.ceil(
                                remaining
                            )
                        ),
                    )

                    if args.scenario == "sign":
                        main_text = str(args.label).upper()
                        sub_text = (
                            f"DO SIGN ONCE NOW    {active_seconds_left}s"
                        )
                    elif args.scenario == "idle":
                        main_text = "STAY NEUTRAL"
                        sub_text = (
                            f"NO INTENTIONAL SIGN    {active_seconds_left}s"
                        )
                    elif args.scenario == "unknown":
                        main_text = "UNKNOWN GESTURE"
                        sub_text = (
                            f"DO ONE NON-VOCABULARY GESTURE    {active_seconds_left}s"
                        )
                    else:
                        main_text = "NO PERSON"
                        sub_text = (
                            f"STAY OUT OF FRAME    {active_seconds_left}s"
                        )

                    draw_center_banner(
                        display,
                        main_text,
                        sub_text,
                        main_scale=2.6,
                        main_thickness=6,
                    )

                elif state == STATE_RECOVERY:
                    remaining = max(
                        0.0,
                        args.recovery_seconds
                        - state_elapsed,
                    )

                    recovery_seconds_left = max(
                        1,
                        int(
                            math.ceil(
                                remaining
                            )
                        ),
                    )

                    if args.scenario == "no_person":
                        sub_text = "RETURN TO CAMERA"
                    else:
                        sub_text = "RETURN TO NEUTRAL"

                    draw_center_banner(
                        display,
                        str(recovery_seconds_left),
                        sub_text,
                        main_scale=4.2,
                        main_thickness=8,
                    )

                else:
                    draw_center_banner(
                        display,
                        "COMPLETE",
                        "PRESS Q TO FINISH",
                        main_scale=2.8,
                        main_thickness=6,
                    )

                # Raw prediction stays small on purpose: users should follow
                # the labelled collection instruction, not react to the model.
                if last_prediction is not None:
                    draw_text(
                        display,
                        (
                            "RAW diagnostic: "
                            f"{last_prediction['top1_label']} "
                            f"{last_prediction['top1_probability'] * 100:.1f}%"
                        ),
                        18,
                        display.shape[0] - 50,
                        scale=0.58,
                    )

                draw_text(
                    display,
                    "Q = quit",
                    18,
                    display.shape[0] - 18,
                    scale=0.55,
                )

                cv2.imshow(
                    window_name,
                    display,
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
                    if state == STATE_ACTIVE:
                        end_sample()
                    break

                if state == STATE_COMPLETE:
                    # Do not auto-close immediately; user can visually confirm
                    # completion and press Q.
                    pass

    finally:
        close_video_writer()

        cap.release()
        cv2.destroyAllWindows()

        frame_file.flush()
        prediction_file.flush()

        frame_file.close()
        prediction_file.close()

    # -------------------------------------------------------------------------
    # Sample summary
    # -------------------------------------------------------------------------
    sample_fields = [
        "sample_number",
        "scenario",
        "ground_truth_label",
        "active_start_utc",
        "active_end_utc",
        "active_camera_frames",
        "active_pose_present_frames",
        "active_prediction_rows",
        "top1_correct_sign_rows",
        "active_video",
        "video_output_fps",
        "video_timing_method",
        "video_written_frames",
        "video_playback_seconds",
    ]

    with sample_summary_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=sample_fields,
        )

        writer.writeheader()
        writer.writerows(
            sample_rows
        )

    completed_samples = len(
        sample_rows
    )

    final_summary = {
        "phase":
            "Phase 5B.3 Full Live Calibration Collector — Protocol v1",

        "generated_utc":
            utc_now(),

        "session_directory":
            str(
                session_dir
            ),

        "protocol_id":
            PROTOCOL_ID,

        "subset":
            args.subset,

        "formal_subset_total_samples":
            PROTOCOL_TOTALS[
                args.subset
            ],

        "scenario":
            args.scenario,

        "sign_label":
            args.label,

        "ground_truth_label":
            ground_truth_label(
                args.scenario,
                args.label,
            ),

        "requested_repetitions":
            args.repetitions,

        "completed_samples":
            completed_samples,

        "camera_frames_read":
            camera_frame_number,

        "pose_frames_accepted":
            accepted_pose_frames,

        "pose_frames_skipped":
            skipped_pose_frames,

        "prediction_rows":
            prediction_count,

        "dataset_v1_test_read":
            False,

        "model_v1_modified":
            False,

        "threshold_selection_performed":
            False,

        "evidence_files": {
            "session_config":
                str(
                    config_path
                ),

            "frame_log":
                str(
                    frame_log_path
                ),

            "prediction_log":
                str(
                    prediction_log_path
                ),

            "sample_summary":
                str(
                    sample_summary_path
                ),
        },
    }

    summary_json = (
        session_dir
        / "collection_summary.json"
    )

    write_json(
        summary_json,
        final_summary,
    )

    print()
    print("=" * 96)
    print("PHASE 5B.3 CALIBRATION SESSION CLOSED")
    print("=" * 96)
    print(f"Scenario                  : {scenario_name}")
    print(f"Completed samples         : {completed_samples}/{args.repetitions}")
    print(f"Camera frames read        : {camera_frame_number}")
    print(f"Pose frames accepted      : {accepted_pose_frames}")
    print(f"Pose frames skipped       : {skipped_pose_frames}")
    print(f"Prediction rows           : {prediction_count}")
    print("Dataset v1 TEST           : NO")
    print("Model v1 modified         : NO")
    print("Thresholds selected       : NO")
    print()
    print(f"Session evidence:\n{session_dir}")
    print()
    print("NEXT:")
    if args.subset == "cal_dev":
        print(
            "Continue CAL-DEV according to Protocol v1. Do not collect "
            "CAL-HOLDOUT and do not select thresholds until CAL-DEV is complete "
            "and independently audited."
        )
    else:
        print(
            "Continue CAL-HOLDOUT only under the already-frozen serving rules. "
            "Do not change serving rules after inspecting CAL-HOLDOUT."
        )


if __name__ == "__main__":
    main()
