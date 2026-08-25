from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5E.1 — Integrated Live Frozen-Policy Smoke Application
# =============================================================================
#
# PURPOSE
# -------
# Run the complete already-frozen live recognition pipeline in real time:
#
#   Camera / Camo
#       -> frozen MediaPipe Holistic
#       -> frozen body-centred 64 x 258 preprocessing
#       -> frozen Transformer Model v1
#       -> frozen diagnostic-only Random Forest serving gate
#       -> frozen temporal confirmation
#       -> SIGN / UNCERTAIN / NO_SIGN
#
# This is an INTEGRATION / FUNCTIONAL SMOKE stage after CAL-HOLDOUT has already
# been consumed. It is NOT a new calibration or performance-tuning stage.
#
# Frozen serving-policy contract
# ------------------------------
# - gate family                : rf_diag
# - gate probability threshold: read from SERVING_POLICY_V1.json (0.65)
# - temporal window           : read from SERVING_POLICY_V1.json (3)
# - persistence ratio         : read from SERVING_POLICY_V1.json (0.60)
# - pose-loss reset           : read from SERVING_POLICY_V1.json (8 frames)
#
# Safety / governance
# -------------------
# - Dataset v1 TEST is not read.
# - CAL-DEV and CAL-HOLDOUT are not read.
# - No threshold is selected.
# - Model v1 is not modified.
# - RF gate is not retrained.
# - CAL-HOLDOUT must already have a final-consumed marker before this app runs.
#
# UI
# --
# Large live state:
#   NO SIGN      - no serving output
#   UNCERTAIN    - gate passed but temporal confirmation is incomplete/unstable
#   <SIGN LABEL> - frozen serving policy emitted a sign
#
# Keys:
#   Q or ESC  -> close
#
# Example:
#   python .\phase_5e1_integrated_frozen_live_smoke.py --camera 0 --log
# =============================================================================

import argparse
import csv
import hashlib
import importlib.util
import json
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# =============================================================================
# Project paths / frozen contracts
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

PHASE_5C_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c"
)

FROZEN_SERVING_MANIFEST = (
    PHASE_5C_ROOT
    / "FROZEN_SERVING_RULES_V1.json"
)

FROZEN_SERVING_DIR = (
    PHASE_5C_ROOT
    / "serving_policy_v1"
)

FROZEN_GATE = (
    FROZEN_SERVING_DIR
    / "second_stage_gate_rf_diag.joblib"
)

FROZEN_FEATURE_CONTRACT = (
    FROZEN_SERVING_DIR
    / "GATE_FEATURE_CONTRACT.json"
)

FROZEN_SERVING_CONTRACT = (
    FROZEN_SERVING_DIR
    / "SERVING_POLICY_V1.json"
)

FROZEN_PHASE5C2_SOURCE = (
    FROZEN_SERVING_DIR
    / "source"
    / "phase_5c2_second_stage_serving_gate_comparison.py"
)

FINAL_HOLDOUT_MARKER = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5d2"
    / "CAL_HOLDOUT_FINAL_EVALUATION_COMPLETE.json"
)

LIVE_LOG_ROOT = (
    DATASET_DIR
    / "08_live_diagnostics"
    / "phase_5e1"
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

D_MODEL = 128
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 2
FFN_WIDTH = 256
INPUT_DROPOUT = 0.20
TRANSFORMER_DROPOUT = 0.20
CLASSIFIER_DROPOUT = 0.30
EXPECTED_PARAMETER_COUNT = 309_140


# =============================================================================
# Utilities
# =============================================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def fail(message: str):
    raise SystemExit(
        "\nPHASE 5E.1 LIVE INTEGRATION ABORTED\n"
        "==================================\n"
        + message
    )


def sha256_file(path: Path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def load_json(path: Path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def import_module_from_file(
    module_name: str,
    path: Path,
):
    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        fail(
            f"Could not import frozen source:\n{path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


# =============================================================================
# Frozen Model v1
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
                len(
                    EXPECTED_LABELS
                ),
            ),
        )

    def forward(
        self,
        x,
    ):
        x = self.input_projection(
            x
        )

        x = (
            x
            + self.position_embedding[
                :,
                :x.shape[
                    1
                ],
                :,
            ]
        )

        x = self.encoder(
            x
        )

        x = torch.mean(
            x,
            dim=1,
        )

        return self.classifier(
            x
        )


def load_frozen_transformer(
    device,
):
    checkpoint = torch.load(
        FINAL_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    if (
        checkpoint.get(
            "feature_version"
        )
        != FEATURE_VERSION
    ):
        fail(
            "Checkpoint feature version mismatch."
        )

    if int(
        checkpoint.get(
            "target_frames",
            -1,
        )
    ) != TARGET_FRAMES:
        fail(
            "Checkpoint target-frame mismatch."
        )

    if int(
        checkpoint.get(
            "feature_width",
            -1,
        )
    ) != FEATURE_WIDTH:
        fail(
            "Checkpoint feature-width mismatch."
        )

    if (
        checkpoint.get(
            "labels"
        )
        != EXPECTED_LABELS
    ):
        fail(
            "Checkpoint label order mismatch."
        )

    model = CompactTransformerClassifier().to(
        device
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if (
        parameter_count
        != EXPECTED_PARAMETER_COUNT
    ):
        fail(
            f"Transformer parameter count {parameter_count} "
            f"!= frozen contract {EXPECTED_PARAMETER_COUNT}."
        )

    state_dict = checkpoint.get(
        "state_dict"
    )

    if state_dict is None:
        fail(
            "Frozen checkpoint contains no state_dict."
        )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    return model


# =============================================================================
# Frozen contract verification
# =============================================================================

def verify_all_frozen_contracts():
    required = [
        FINAL_FREEZE_MANIFEST,
        FINAL_CHECKPOINT,
        FROZEN_PHASE2B_SOURCE,
        FROZEN_PHASE2C_SOURCE,
        CANONICAL_MEDIAPIPE_MODEL,
        FROZEN_SERVING_MANIFEST,
        FROZEN_GATE,
        FROZEN_FEATURE_CONTRACT,
        FROZEN_SERVING_CONTRACT,
        FROZEN_PHASE5C2_SOURCE,
        FINAL_HOLDOUT_MARKER,
    ]

    missing = [
        str(
            path
        )
        for path in required
        if not path.exists()
    ]

    if missing:
        fail(
            "Missing required frozen/final artifact(s):\n"
            + "\n".join(
                missing
            )
        )

    model_manifest = load_json(
        FINAL_FREEZE_MANIFEST
    )

    if (
        model_manifest.get(
            "freeze_status"
        )
        != "FROZEN"
    ):
        fail(
            "Model v1 manifest is not FROZEN."
        )

    selected_model = model_manifest.get(
        "selected_model",
        {},
    )

    if (
        selected_model.get(
            "labels"
        )
        != EXPECTED_LABELS
    ):
        fail(
            "Frozen Model v1 label order mismatch."
        )

    if (
        selected_model.get(
            "input_shape"
        )
        != [
            TARGET_FRAMES,
            FEATURE_WIDTH,
        ]
    ):
        fail(
            "Frozen Model v1 input shape mismatch."
        )

    model_hashes = {
        "checkpoint":
            sha256_file(
                FINAL_CHECKPOINT
            ),

        "phase2b":
            sha256_file(
                FROZEN_PHASE2B_SOURCE
            ),

        "phase2c":
            sha256_file(
                FROZEN_PHASE2C_SOURCE
            ),

        "mediapipe":
            sha256_file(
                CANONICAL_MEDIAPIPE_MODEL
            ),
    }

    expected_model_hashes = {
        "checkpoint":
            EXPECTED_CHECKPOINT_SHA256,

        "phase2b":
            EXPECTED_PHASE2B_SHA256,

        "phase2c":
            EXPECTED_PHASE2C_SHA256,

        "mediapipe":
            EXPECTED_MEDIAPIPE_MODEL_SHA256,
    }

    for name, observed in model_hashes.items():
        expected = expected_model_hashes[
            name
        ]

        if observed != expected:
            fail(
                f"{name} SHA-256 mismatch.\n"
                f"Expected: {expected}\n"
                f"Observed: {observed}"
            )

    serving_manifest = load_json(
        FROZEN_SERVING_MANIFEST
    )

    if (
        serving_manifest.get(
            "freeze_status"
        )
        != "FROZEN"
    ):
        fail(
            "Serving policy manifest is not FROZEN."
        )

    integrity = serving_manifest.get(
        "integrity_sha256",
        {},
    )

    serving_hash_mapping = {
        "gate_artifact_sha256":
            FROZEN_GATE,

        "feature_contract_sha256":
            FROZEN_FEATURE_CONTRACT,

        "serving_policy_contract_sha256":
            FROZEN_SERVING_CONTRACT,

        "model_v1_checkpoint_sha256":
            FINAL_CHECKPOINT,
    }

    for key, path in serving_hash_mapping.items():
        expected = integrity.get(
            key
        )

        observed = sha256_file(
            path
        )

        if expected != observed:
            fail(
                f"Frozen serving integrity mismatch: {key}\n"
                f"Expected: {expected}\n"
                f"Observed: {observed}"
            )

    holdout_marker = load_json(
        FINAL_HOLDOUT_MARKER
    )

    if (
        holdout_marker.get(
            "status"
        )
        != "CAL_HOLDOUT_FINAL_EVALUATION_COMPLETE"
    ):
        fail(
            "CAL-HOLDOUT final-consumed marker is invalid."
        )

    serving_contract = load_json(
        FROZEN_SERVING_CONTRACT
    )

    feature_contract = load_json(
        FROZEN_FEATURE_CONTRACT
    )

    if (
        serving_contract.get(
            "status"
        )
        != "FROZEN"
    ):
        fail(
            "SERVING_POLICY_V1.json does not report FROZEN."
        )

    return (
        model_hashes,
        serving_manifest,
        serving_contract,
        feature_contract,
    )


# =============================================================================
# Camera helpers
# =============================================================================

def open_camera(
    index: int,
    width: int,
    height: int,
):
    """
    Open and PROBE the camera, not merely isOpened().

    Some Windows virtual cameras (including Camo on some systems) can return
    isOpened() == True through DirectShow but fail on the very first read().
    The Phase 5B collector worked through OpenCV's normal/default backend, so
    prefer that path first and only then try Windows-specific fallbacks.
    """

    backend_candidates = [
        ("DEFAULT", None),
        ("MSMF", cv2.CAP_MSMF),
        ("DSHOW", cv2.CAP_DSHOW),
    ]

    errors = []

    for backend_name, backend in backend_candidates:
        cap = (
            cv2.VideoCapture(index)
            if backend is None
            else cv2.VideoCapture(index, backend)
        )

        if not cap.isOpened():
            errors.append(
                f"{backend_name}: could not open"
            )
            cap.release()
            continue

        cap.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            width,
        )

        cap.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            height,
        )

        first_frame = None

        for _ in range(20):
            ok, frame = cap.read()

            if (
                ok
                and frame is not None
                and frame.size > 0
            ):
                first_frame = frame
                break

            time.sleep(0.10)

        if first_frame is None:
            errors.append(
                f"{backend_name}: opened but no readable frames"
            )
            cap.release()
            continue

        actual_height, actual_width = (
            first_frame.shape[:2]
        )

        print(
            f"Camera backend              : {backend_name}"
        )

        print(
            f"Camera first readable frame : "
            f"{actual_width}x{actual_height}"
        )

        return cap, first_frame, backend_name

    fail(
        f"Camera index {index} opened with no usable backend.\n"
        + "\n".join(errors)
        + "\n\nClose OBS/Camera/Teams/Zoom and confirm Camo Studio preview "
          "is active, then retry."
    )


def list_cameras(
    max_index: int = 10,
):
    print(
        "Scanning camera indices..."
    )

    found = []

    for index in range(
        max_index
    ):
        cap = cv2.VideoCapture(
            index,
            cv2.CAP_DSHOW,
        )

        if not cap.isOpened():
            cap.release()

            cap = cv2.VideoCapture(
                index
            )

        if cap.isOpened():
            ok, frame = cap.read()

            if (
                ok
                and frame is not None
            ):
                height, width = (
                    frame.shape[
                        :2
                    ]
                )

                print(
                    f"  index {index}: OPEN "
                    f"({width}x{height})"
                )

                found.append(
                    index
                )

        cap.release()

    if not found:
        print(
            "No camera indices opened successfully."
        )

    return found


# =============================================================================
# Gate feature construction
# =============================================================================

def rolling_motion(
    feature_buffer,
):
    if len(
        feature_buffer
    ) < 2:
        return (
            0.0,
            0.0,
            0.0,
        )

    sequence = np.stack(
        feature_buffer,
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    deltas = np.abs(
        np.diff(
            sequence,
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


def build_current_gate_vector(
    raw_prediction_history,
    current_prediction,
    phase5c2,
    feature_order,
):
    """
    Reproduce the exact Phase 5C.2 diagnostic-only RF feature contract.

    The temporal features are causal and use only current/prior raw live
    predictions since the most recent serving-policy reset.
    """

    raw_prediction_history.append(
        current_prediction.copy()
    )

    history_frame = pd.DataFrame(
        raw_prediction_history
    )

    temporal_frame = (
        phase5c2.causal_temporal_features(
            history_frame
        )
    )

    temporal = (
        temporal_frame.iloc[
            -1
        ].to_dict()
    )

    p1 = float(
        current_prediction[
            "top1_probability"
        ]
    )

    p2 = float(
        current_prediction[
            "top2_probability"
        ]
    )

    p3 = float(
        current_prediction[
            "top3_probability"
        ]
    )

    top3_sum = (
        p1
        + p2
        + p3
    )

    current_features = {
        "top1_probability":
            p1,

        "top2_probability":
            p2,

        "top3_probability":
            p3,

        "decision_margin":
            float(
                current_prediction[
                    "decision_margin"
                ]
            ),

        "top1_top3_gap":
            p1
            - p3,

        "top3_probability_sum":
            top3_sum,

        "top3_residual_probability":
            max(
                0.0,
                1.0
                - top3_sum,
            ),

        "probability_entropy_4bin":
            float(
                phase5c2.entropy_four_bins(
                    p1,
                    p2,
                    p3,
                )
            ),

        "rolling_pose_motion":
            float(
                current_prediction[
                    "rolling_pose_motion"
                ]
            ),

        "rolling_hand_motion":
            float(
                current_prediction[
                    "rolling_hand_motion"
                ]
            ),

        "rolling_total_motion":
            float(
                current_prediction[
                    "rolling_total_motion"
                ]
            ),

        "rolling_any_hand_percent":
            float(
                current_prediction[
                    "rolling_any_hand_percent"
                ]
            ),

        "rolling_both_hands_percent":
            float(
                current_prediction[
                    "rolling_both_hands_percent"
                ]
            ),

        **{
            key:
                float(
                    value
                )
            for key, value in temporal.items()
        },
    }

    missing = [
        feature
        for feature in feature_order
        if feature not in current_features
    ]

    if missing:
        fail(
            "Missing frozen RF feature(s): "
            + ", ".join(
                missing
            )
        )

    vector = np.asarray(
        [
            float(
                current_features[
                    feature
                ]
            )
            for feature in feature_order
        ],
        dtype=np.float64,
    ).reshape(
        1,
        -1,
    )

    return vector


# =============================================================================
# Logging
# =============================================================================

def make_log_writer():
    LIVE_LOG_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    path = (
        LIVE_LOG_ROOT
        / f"frozen_live_smoke_{stamp}.csv"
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
        "pose_present",
        "left_hand_present",
        "right_hand_present",
        "buffer_frames",
        "consecutive_pose_missing_frames",
        "raw_top1_label",
        "raw_top1_probability",
        "raw_top2_label",
        "raw_top2_probability",
        "decision_margin",
        "raw_top3_label",
        "raw_top3_probability",
        "rolling_any_hand_percent",
        "rolling_both_hands_percent",
        "rolling_pose_motion",
        "rolling_hand_motion",
        "rolling_total_motion",
        "transformer_inference_ms",
        "gate_probability",
        "serving_state",
        "emitted_sign",
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fields,
    )

    writer.writeheader()

    return (
        path,
        file,
        writer,
    )


# =============================================================================
# UI helpers
# =============================================================================

def draw_top_bar(
    frame,
    buffer_frames,
    pose_present,
    device_text,
    fps,
):
    h, w = frame.shape[
        :2
    ]

    bar_h = max(
        78,
        int(
            h
            * 0.105
        ),
    )

    cv2.rectangle(
        frame,
        (
            0,
            0,
        ),
        (
            w,
            bar_h,
        ),
        (
            18,
            18,
            18,
        ),
        -1,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        frame,
        "SINHALA SIGN LANGUAGE - FROZEN POLICY v1",
        (
            20,
            int(
                bar_h
                * 0.45
            ),
        ),
        font,
        0.86,
        (
            255,
            255,
            255,
        ),
        2,
        cv2.LINE_AA,
    )

    status = (
        f"Buffer {buffer_frames}/{TARGET_FRAMES}   "
        f"Pose {int(bool(pose_present))}   "
        f"Loop {fps:.1f} FPS   {device_text}"
    )

    cv2.putText(
        frame,
        status,
        (
            20,
            int(
                bar_h
                * 0.82
            ),
        ),
        font,
        0.58,
        (
            220,
            220,
            220,
        ),
        1,
        cv2.LINE_AA,
    )


def draw_state_banner(
    frame,
    serving_state,
    emitted_sign,
):
    h, w = frame.shape[
        :2
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX

    if serving_state == "SIGN":
        text = emitted_sign.replace(
            "_",
            " ",
        )

        subtitle = "SIGN RECOGNIZED"

        box_color = (
            30,
            115,
            30,
        )

    elif serving_state == "UNCERTAIN":
        text = "UNCERTAIN"
        subtitle = "Hold the sign naturally"

        box_color = (
            20,
            100,
            160,
        )

    else:
        text = "NO SIGN"
        subtitle = "Ready"

        box_color = (
            40,
            40,
            40,
        )

    main_scale = 2.0
    main_thickness = 5

    (
        main_width,
        main_height,
    ), main_baseline = cv2.getTextSize(
        text,
        font,
        main_scale,
        main_thickness,
    )

    sub_scale = 0.72
    sub_thickness = 2

    (
        sub_width,
        sub_height,
    ), sub_baseline = cv2.getTextSize(
        subtitle,
        font,
        sub_scale,
        sub_thickness,
    )

    padding_x = 35
    padding_y = 25
    gap = 22

    box_width = max(
        main_width,
        sub_width,
    ) + (
        padding_x
        * 2
    )

    box_height = (
        main_height
        + main_baseline
        + sub_height
        + sub_baseline
        + (
            padding_y
            * 2
        )
        + gap
    )

    center_y = int(
        h
        * 0.78
    )

    x1 = int(
        (
            w
            - box_width
        )
        / 2
    )

    y1 = int(
        center_y
        - box_height
        / 2
    )

    x2 = x1 + box_width
    y2 = y1 + box_height

    cv2.rectangle(
        frame,
        (
            x1,
            y1,
        ),
        (
            x2,
            y2,
        ),
        box_color,
        -1,
    )

    main_x = int(
        (
            w
            - main_width
        )
        / 2
    )

    main_y = (
        y1
        + padding_y
        + main_height
    )

    cv2.putText(
        frame,
        text,
        (
            main_x,
            main_y,
        ),
        font,
        main_scale,
        (
            255,
            255,
            255,
        ),
        main_thickness,
        cv2.LINE_AA,
    )

    sub_x = int(
        (
            w
            - sub_width
        )
        / 2
    )

    sub_y = (
        main_y
        + main_baseline
        + gap
        + sub_height
    )

    cv2.putText(
        frame,
        subtitle,
        (
            sub_x,
            sub_y,
        ),
        font,
        sub_scale,
        (
            245,
            245,
            245,
        ),
        sub_thickness,
        cv2.LINE_AA,
    )


def draw_diagnostics(
    frame,
    raw_prediction,
    gate_probability,
):
    if raw_prediction is None:
        return

    h, w = frame.shape[
        :2
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX

    text = (
        f"Raw: {raw_prediction['top1_label']} "
        f"{raw_prediction['top1_probability']:.2f}   "
        f"Gate: "
        f"{gate_probability:.2f}"
        if gate_probability is not None
        else (
            f"Raw: {raw_prediction['top1_label']} "
            f"{raw_prediction['top1_probability']:.2f}"
        )
    )

    (
        text_width,
        text_height,
    ), baseline = cv2.getTextSize(
        text,
        font,
        0.55,
        1,
    )

    x = 15
    y = h - 18

    cv2.rectangle(
        frame,
        (
            x - 5,
            y
            - text_height
            - 7,
        ),
        (
            x
            + text_width
            + 5,
            y
            + baseline
            + 4,
        ),
        (
            0,
            0,
            0,
        ),
        -1,
    )

    cv2.putText(
        frame,
        text,
        (
            x,
            y,
        ),
        font,
        0.55,
        (
            255,
            255,
            255,
        ),
        1,
        cv2.LINE_AA,
    )


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Integrated live Sinhala sign recognition using the frozen "
            "Model v1 + frozen serving policy v1."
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
            "Run Transformer every N accepted pose frames once the 64-frame "
            "buffer is full. Default: 4, matching live calibration."
        ),
    )

    parser.add_argument(
        "--log",
        action="store_true",
        help=(
            "Write a functional smoke CSV. This is NOT performance tuning."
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
        fail(
            "--stride must be >= 1."
        )

    print("=" * 100)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5E.1 — INTEGRATED LIVE FROZEN-POLICY SMOKE")
    print("=" * 100)
    print()

    (
        model_hashes,
        serving_manifest,
        serving_contract,
        feature_contract,
    ) = verify_all_frozen_contracts()

    gate_threshold = float(
        serving_contract[
            "gate"
        ][
            "probability_threshold"
        ]
    )

    temporal_window = int(
        serving_contract[
            "temporal_confirmation"
        ][
            "window_predictions"
        ]
    )

    persistence_ratio = float(
        serving_contract[
            "temporal_confirmation"
        ][
            "required_persistence_ratio"
        ]
    )

    pose_reset_frames = int(
        serving_contract[
            "pose_and_buffer"
        ][
            "pose_loss_reset_frames"
        ]
    )

    feature_order = list(
        feature_contract[
            "feature_order"
        ]
    )

    if len(
        feature_order
    ) != 28:
        fail(
            f"Frozen gate feature count is {len(feature_order)}, expected 28."
        )

    phase2b = import_module_from_file(
        "ssl_frozen_phase2b_live",
        FROZEN_PHASE2B_SOURCE,
    )

    phase2c = import_module_from_file(
        "ssl_frozen_phase2c_live",
        FROZEN_PHASE2C_SOURCE,
    )

    phase5c2 = import_module_from_file(
        "ssl_frozen_phase5c2_live",
        FROZEN_PHASE5C2_SOURCE,
    )

    phase2b.MODEL_PATH = (
        CANONICAL_MEDIAPIPE_MODEL
    )

    if (
        phase2b.TOTAL_FEATURES
        != FEATURE_WIDTH
        or phase2c.TOTAL_FEATURES
        != FEATURE_WIDTH
        or phase2c.TARGET_FRAMES
        != TARGET_FRAMES
    ):
        fail(
            "Frozen preprocessing contract mismatch."
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    transformer = load_frozen_transformer(
        device
    )

    gate_model = joblib.load(
        FROZEN_GATE
    )

    gate_feature_count = int(
        getattr(
            gate_model,
            "n_features_in_",
            -1,
        )
    )

    if (
        gate_feature_count
        != len(
            feature_order
        )
    ):
        fail(
            f"Frozen RF expects {gate_feature_count} features; "
            f"contract declares {len(feature_order)}."
        )

    device_text = (
        f"CUDA {torch.cuda.get_device_name(0)}"
        if device.type == "cuda"
        else "CPU"
    )

    print(
        "Frozen Model v1             : VERIFIED"
    )

    print(
        f"Checkpoint SHA-256          : {model_hashes['checkpoint']}"
    )

    print(
        "Frozen serving policy       : VERIFIED"
    )

    print(
        f"Policy ID                   : {serving_manifest['policy_id']}"
    )

    print(
        f"Gate                        : rf_diag @ {gate_threshold:.2f}"
    )

    print(
        f"Temporal confirmation       : {temporal_window} / {persistence_ratio:.2f}"
    )

    print(
        f"Pose-loss reset             : {pose_reset_frames} frames"
    )

    print(
        f"Gate feature contract       : {len(feature_order)} features"
    )

    print(
        f"Device                      : {device_text}"
    )

    print(
        f"Inference stride            : {args.stride}"
    )

    print(
        "CAL-HOLDOUT                 : ALREADY CONSUMED — NOT READ HERE"
    )

    print(
        "Dataset v1 TEST             : NOT READ"
    )

    print(
        "Training / tuning           : NONE"
    )

    print()

    (
        cap,
        primed_camera_frame,
        camera_backend_name,
    ) = open_camera(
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

    serving_history = deque(
        maxlen=temporal_window
    )

    # Raw prediction history is required by the exact frozen causal temporal
    # gate features. It is cleared by the frozen reset conditions.
    raw_prediction_history = []

    consecutive_pose_missing = 0
    pose_reset_latched = False

    camera_frame_number = 0
    accepted_pose_frames = 0
    accepted_since_inference = 0
    rejected_pose_frames = 0
    prediction_count = 0

    warmup_done = False

    serving_state = "NO_SIGN"
    emitted_sign = ""
    last_raw_prediction = None
    last_gate_probability = None
    last_inference_ms = None

    start_time = time.perf_counter()
    last_mp_timestamp_ms = -1

    fps_counter = 0
    fps_started = time.perf_counter()
    display_fps = 0.0

    log_path = None
    log_file = None
    log_writer = None

    if args.log:
        (
            log_path,
            log_file,
            log_writer,
        ) = make_log_writer()

        print(
            f"Functional smoke log        : {log_path}"
        )

        print()

    window_name = (
        "Sinhala Sign Language - Frozen Live Recognition"
    )

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL,
    )

    cv2.resizeWindow(
        window_name,
        args.width,
        args.height,
    )

    try:
        with Vision.HolisticLandmarker.create_from_options(
            options
        ) as landmarker:

            pending_primed_frame = primed_camera_frame
            consecutive_camera_read_failures = 0

            while True:
                if pending_primed_frame is not None:
                    frame = pending_primed_frame
                    pending_primed_frame = None
                    ok = True
                else:
                    ok, frame = cap.read()

                if (
                    not ok
                    or frame is None
                    or frame.size == 0
                ):
                    consecutive_camera_read_failures += 1

                    if consecutive_camera_read_failures <= 15:
                        time.sleep(0.05)
                        continue

                    print(
                        "Camera frame read failed repeatedly "
                        f"({consecutive_camera_read_failures} consecutive reads)."
                    )

                    break

                consecutive_camera_read_failures = 0

                camera_frame_number += 1
                fps_counter += 1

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

                if (
                    timestamp_ms
                    <= last_mp_timestamp_ms
                ):
                    timestamp_ms = (
                        last_mp_timestamp_ms
                        + 1
                    )

                last_mp_timestamp_ms = (
                    timestamp_ms
                )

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
                        pose_values.reshape(
                            -1
                        ),
                        left_values.reshape(
                            -1
                        ),
                        right_values.reshape(
                            -1
                        ),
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

                # -------------------------------------------------------------
                # Frozen pose-loss state handling
                # -------------------------------------------------------------
                if pose_present:
                    consecutive_pose_missing = 0
                    pose_reset_latched = False

                    try:
                        (
                            normalized,
                            _,
                        ) = phase2c.normalize_frame(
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
                        accepted_since_inference += 1
                        frame_accepted = True

                    except Exception:
                        rejected_pose_frames += 1

                else:
                    consecutive_pose_missing += 1
                    rejected_pose_frames += 1

                    # Current-pose suppression is immediate.
                    serving_state = "NO_SIGN"
                    emitted_sign = ""
                    last_gate_probability = None

                    # At the exact frozen reset point, clear stale temporal and
                    # raw sequence state. Latch prevents repeated clearing while
                    # pose remains absent.
                    if (
                        consecutive_pose_missing
                        >= pose_reset_frames
                        and not pose_reset_latched
                    ):
                        feature_buffer.clear()
                        mask_buffer.clear()
                        serving_history.clear()
                        raw_prediction_history.clear()

                        last_raw_prediction = None
                        accepted_since_inference = 0
                        warmup_done = False

                        pose_reset_latched = True

                buffer_full = (
                    len(
                        feature_buffer
                    )
                    == TARGET_FRAMES
                )

                # -------------------------------------------------------------
                # Explicit model warm-up after startup or pose-loss reset
                # -------------------------------------------------------------
                if (
                    pose_present
                    and buffer_full
                    and not warmup_done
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

                    with torch.no_grad():
                        _ = transformer(
                            tensor
                        )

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
                    and accepted_since_inference
                    >= args.stride
                )

                if should_infer:
                    accepted_since_inference = 0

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
                            "Live feature buffer drifted from 64x258."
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

                    inference_started = (
                        time.perf_counter()
                    )

                    with torch.no_grad():
                        logits = transformer(
                            tensor
                        )

                        probabilities = torch.softmax(
                            logits,
                            dim=1,
                        )[
                            0
                        ]

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                    last_inference_ms = (
                        time.perf_counter()
                        - inference_started
                    ) * 1000.0

                    probabilities_np = (
                        probabilities.detach()
                        .cpu()
                        .numpy()
                    )

                    top_indices = np.argsort(
                        probabilities_np
                    )[
                        ::-1
                    ][
                        :3
                    ]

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

                    p1 = float(
                        probabilities_np[
                            top1
                        ]
                    )

                    p2 = float(
                        probabilities_np[
                            top2
                        ]
                    )

                    p3 = float(
                        probabilities_np[
                            top3
                        ]
                    )

                    margin = (
                        p1
                        - p2
                    )

                    masks = np.stack(
                        mask_buffer,
                        axis=0,
                    )

                    either_hand = np.logical_or(
                        masks[
                            :,
                            1
                        ]
                        == 1,
                        masks[
                            :,
                            2
                        ]
                        == 1,
                    )

                    both_hands = np.logical_and(
                        masks[
                            :,
                            1
                        ]
                        == 1,
                        masks[
                            :,
                            2
                        ]
                        == 1,
                    )

                    (
                        pose_motion,
                        hand_motion,
                        total_motion,
                    ) = rolling_motion(
                        feature_buffer
                    )

                    current_prediction = {
                        "top1_label":
                            EXPECTED_LABELS[
                                top1
                            ],

                        "top1_probability":
                            p1,

                        "top2_label":
                            EXPECTED_LABELS[
                                top2
                            ],

                        "top2_probability":
                            p2,

                        "decision_margin":
                            margin,

                        "top3_label":
                            EXPECTED_LABELS[
                                top3
                            ],

                        "top3_probability":
                            p3,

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
                    }

                    gate_vector = (
                        build_current_gate_vector(
                            raw_prediction_history,
                            current_prediction,
                            phase5c2,
                            feature_order,
                        )
                    )

                    if gate_vector.shape != (
                        1,
                        len(
                            feature_order
                        ),
                    ):
                        fail(
                            "Frozen RF live feature-vector width mismatch."
                        )

                    gate_probability = float(
                        gate_model.predict_proba(
                            gate_vector
                        )[
                            0,
                            1,
                        ]
                    )

                    last_raw_prediction = (
                        current_prediction
                    )

                    last_gate_probability = (
                        gate_probability
                    )

                    prediction_count += 1

                    # ---------------------------------------------------------
                    # Exact frozen serving rule
                    # ---------------------------------------------------------
                    if (
                        gate_probability
                        < gate_threshold
                    ):
                        serving_history.clear()

                        serving_state = "NO_SIGN"
                        emitted_sign = ""

                    else:
                        raw_label = (
                            current_prediction[
                                "top1_label"
                            ]
                        )

                        serving_history.append(
                            raw_label
                        )

                        if (
                            len(
                                serving_history
                            )
                            < temporal_window
                        ):
                            serving_state = "UNCERTAIN"
                            emitted_sign = ""

                        else:
                            counts = Counter(
                                serving_history
                            )

                            (
                                majority_label,
                                majority_count,
                            ) = counts.most_common(
                                1
                            )[
                                0
                            ]

                            persistence = (
                                majority_count
                                / temporal_window
                            )

                            if (
                                persistence
                                >= persistence_ratio
                                and majority_label
                                == raw_label
                            ):
                                serving_state = "SIGN"
                                emitted_sign = (
                                    raw_label
                                )

                            else:
                                serving_state = "UNCERTAIN"
                                emitted_sign = ""

                    if (
                        log_writer is not None
                    ):
                        log_writer.writerow(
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

                                "raw_top1_label":
                                    current_prediction[
                                        "top1_label"
                                    ],

                                "raw_top1_probability":
                                    p1,

                                "raw_top2_label":
                                    current_prediction[
                                        "top2_label"
                                    ],

                                "raw_top2_probability":
                                    p2,

                                "decision_margin":
                                    margin,

                                "raw_top3_label":
                                    current_prediction[
                                        "top3_label"
                                    ],

                                "raw_top3_probability":
                                    p3,

                                "rolling_any_hand_percent":
                                    current_prediction[
                                        "rolling_any_hand_percent"
                                    ],

                                "rolling_both_hands_percent":
                                    current_prediction[
                                        "rolling_both_hands_percent"
                                    ],

                                "rolling_pose_motion":
                                    pose_motion,

                                "rolling_hand_motion":
                                    hand_motion,

                                "rolling_total_motion":
                                    total_motion,

                                "transformer_inference_ms":
                                    last_inference_ms,

                                "gate_probability":
                                    gate_probability,

                                "serving_state":
                                    serving_state,

                                "emitted_sign":
                                    emitted_sign,
                            }
                        )

                        log_file.flush()

                # No pose always overrides a stale sign immediately.
                if not pose_present:
                    serving_state = "NO_SIGN"
                    emitted_sign = ""

                # -------------------------------------------------------------
                # FPS
                # -------------------------------------------------------------
                fps_elapsed = (
                    time.perf_counter()
                    - fps_started
                )

                if (
                    fps_elapsed
                    >= 1.0
                ):
                    display_fps = (
                        fps_counter
                        / fps_elapsed
                    )

                    fps_counter = 0
                    fps_started = (
                        time.perf_counter()
                    )

                # -------------------------------------------------------------
                # Display
                # -------------------------------------------------------------
                display = frame.copy()

                draw_top_bar(
                    display,
                    len(
                        feature_buffer
                    ),
                    pose_present,
                    device_text,
                    display_fps,
                )

                draw_state_banner(
                    display,
                    serving_state,
                    emitted_sign,
                )

                draw_diagnostics(
                    display,
                    last_raw_prediction,
                    last_gate_probability,
                )

                cv2.imshow(
                    window_name,
                    display,
                )

                key = (
                    cv2.waitKey(
                        1
                    )
                    & 0xFF
                )

                if key in (
                    ord(
                        "q"
                    ),
                    ord(
                        "Q"
                    ),
                    27,
                ):
                    break

    finally:
        cap.release()

        cv2.destroyAllWindows()

        if (
            log_file is not None
        ):
            log_file.flush()
            log_file.close()

    print()
    print("=" * 100)
    print("PHASE 5E.1 LIVE SMOKE CLOSED")
    print("=" * 100)

    print(
        f"Camera backend              : {camera_backend_name}"
    )

    print(
        f"Camera frames read          : {camera_frame_number}"
    )

    print(
        f"Pose frames accepted        : {accepted_pose_frames}"
    )

    print(
        f"Pose frames skipped         : {rejected_pose_frames}"
    )

    print(
        f"Raw Transformer predictions : {prediction_count}"
    )

    print(
        "Frozen Model v1 modified    : NO"
    )

    print(
        "Frozen RF gate modified     : NO"
    )

    print(
        "Threshold/rules changed     : NO"
    )

    print(
        "Dataset v1 TEST read        : NO"
    )

    print(
        "CAL-HOLDOUT read            : NO"
    )

    if log_path is not None:
        print(
            f"Functional smoke log:\n{log_path}"
        )


if __name__ == "__main__":
    main()
