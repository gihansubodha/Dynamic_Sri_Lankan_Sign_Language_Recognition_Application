from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5D.2 — ONE-TIME Frozen Serving-Policy CAL-HOLDOUT Evaluation
# =============================================================================
#
# PURPOSE
# -------
# Evaluate the already-frozen serving policy ONCE on the independently audited
# 93-sample CAL-HOLDOUT.
#
# Governance:
# - Requires Phase 5D.1 audit PASS.
# - Requires frozen serving-policy hashes to match.
# - Does NOT read Dataset v1 TEST.
# - Does NOT train/tune/modify Model v1 or the RF gate.
# - Does NOT choose a new threshold or temporal rule.
# - Refuses to run again after a successful final-evaluation marker exists.
#
# Frozen serving policy:
# - Transformer Model v1: unchanged, raw predictions already captured live.
# - Second-stage gate: rf_diag.
# - Gate probability threshold: 0.65.
# - Temporal confirmation: 3 accepted predictions, >= 60% persistence
#   (therefore at least 2/3 labels), current label must equal majority.
# - Current pose absent => NO_SIGN.
# - 8 consecutive missing-pose frames => clear temporal history and treat the
#   upstream 64-frame buffer as requiring refill before a raw prediction can
#   become serving-eligible.
#
# IMPORTANT LIMITATION
# --------------------
# CAL-HOLDOUT was collected as live diagnostic logs before the frozen serving
# state machine was physically inserted into the collector. Therefore the
# replay can exactly apply gate/temporal/pose suppression to logged raw
# predictions, and can enforce the 64-pose-frame refill eligibility after a
# pose reset, but it cannot reconstruct the hidden 258-feature contents of a
# reset raw Transformer buffer. This primarily affects rare no-person
# MediaPipe false-positive pose runs. The limitation is reported explicitly.
# =============================================================================

import csv
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# Paths
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

CAL_HOLDOUT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "full_protocol_v1"
    / "cal_holdout"
)

PHASE_5D1_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5d1"
)

PHASE_5C_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c"
)

FROZEN_POLICY_DIR = (
    PHASE_5C_ROOT
    / "serving_policy_v1"
)

UNLOCK_MANIFEST = (
    PHASE_5C_ROOT
    / "FROZEN_SERVING_RULES_V1.json"
)

GATE_PATH = (
    FROZEN_POLICY_DIR
    / "second_stage_gate_rf_diag.joblib"
)

FEATURE_CONTRACT_PATH = (
    FROZEN_POLICY_DIR
    / "GATE_FEATURE_CONTRACT.json"
)

SERVING_CONTRACT_PATH = (
    FROZEN_POLICY_DIR
    / "SERVING_POLICY_V1.json"
)

FROZEN_PHASE5C2_SOURCE = (
    FROZEN_POLICY_DIR
    / "source"
    / "phase_5c2_second_stage_serving_gate_comparison.py"
)

OUTPUT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5d2"
)

FINAL_MARKER = (
    OUTPUT_ROOT
    / "CAL_HOLDOUT_FINAL_EVALUATION_COMPLETE.json"
)

LABELS = [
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

EXPECTED_TOTAL = 93
POSE_BUFFER_LENGTH = 64
BOOTSTRAP_ITERATIONS = 10000
BOOTSTRAP_SEED = 42


# =============================================================================
# Helpers
# =============================================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def fail(message: str):
    raise SystemExit(
        "\nPHASE 5D.2 FINAL CAL-HOLDOUT EVALUATION ABORTED\n"
        "================================================\n"
        + message
    )


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return

    fields = []

    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    normalized = [
        {
            key: row.get(key, "")
            for key in fields
        }
        for row in rows
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(normalized)


def sha256_file(path: Path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(chunk_size)
            if not block:
                break
            digest.update(block)

    return digest.hexdigest()


def import_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        fail(
            f"Cannot import frozen source:\n{path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def latest_pass_audit():
    paths = sorted(
        PHASE_5D1_ROOT.glob(
            "cal_holdout_audit_*/CAL_HOLDOUT_AUDIT_SUMMARY.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for path in paths:
        data = load_json(path)

        if (
            data.get("final_audit_status") == "PASS"
            and int(
                data.get(
                    "observed_total_samples",
                    -1,
                )
            )
            == EXPECTED_TOTAL
            and int(
                data.get(
                    "critical_failure_count",
                    -1,
                )
            )
            == 0
            and data.get(
                "frozen_policy_integrity_pass"
            )
            is True
            and data.get(
                "cal_holdout_performance_evaluated"
            )
            is False
        ):
            return path, data

    fail(
        "No PASS Phase 5D.1 CAL-HOLDOUT audit was found."
    )


def verify_frozen_policy():
    required = [
        UNLOCK_MANIFEST,
        GATE_PATH,
        FEATURE_CONTRACT_PATH,
        SERVING_CONTRACT_PATH,
        FROZEN_PHASE5C2_SOURCE,
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        fail(
            "Missing frozen serving artifacts:\n"
            + "\n".join(missing)
        )

    manifest = load_json(
        UNLOCK_MANIFEST
    )

    if manifest.get(
        "freeze_status"
    ) != "FROZEN":
        fail(
            "Serving-policy manifest is not FROZEN."
        )

    integrity = manifest.get(
        "integrity_sha256",
        {},
    )

    mapping = {
        "gate_artifact_sha256":
            GATE_PATH,

        "feature_contract_sha256":
            FEATURE_CONTRACT_PATH,

        "serving_policy_contract_sha256":
            SERVING_CONTRACT_PATH,
    }

    for key, path in mapping.items():
        expected = integrity.get(
            key
        )

        observed = sha256_file(
            path
        )

        if expected != observed:
            fail(
                f"Frozen artifact hash mismatch: {key}"
            )

    policy = load_json(
        SERVING_CONTRACT_PATH
    )

    if policy.get(
        "status"
    ) != "FROZEN":
        fail(
            "SERVING_POLICY_V1.json is not FROZEN."
        )

    gate_threshold = float(
        policy[
            "gate"
        ][
            "probability_threshold"
        ]
    )

    temporal_window = int(
        policy[
            "temporal_confirmation"
        ][
            "window_predictions"
        ]
    )

    persistence_ratio = float(
        policy[
            "temporal_confirmation"
        ][
            "required_persistence_ratio"
        ]
    )

    pose_reset_frames = int(
        policy[
            "pose_and_buffer"
        ][
            "pose_loss_reset_frames"
        ]
    )

    if (
        abs(
            gate_threshold
            - 0.65
        )
        > 1e-12
        or temporal_window
        != 3
        or abs(
            persistence_ratio
            - 0.60
        )
        > 1e-12
        or pose_reset_frames
        != 8
    ):
        fail(
            "Frozen serving-policy parameters differ from the registered v1 policy."
        )

    return (
        manifest,
        policy,
    )


# =============================================================================
# Frozen gate feature reconstruction
# =============================================================================

def build_gate_rows_for_sample(
    prediction_rows: pd.DataFrame,
    phase5c2,
    feature_order: list[str],
):
    """
    Reconstruct the same Phase 5C.2 diagnostic feature contract from ACTIVE
    live prediction rows. No ground-truth variable is used in the features.
    """

    frame = prediction_rows.sort_values(
        "elapsed_seconds"
    ).reset_index(
        drop=True
    )

    if len(frame) == 0:
        return frame

    temporal = phase5c2.causal_temporal_features(
        frame
    )

    numeric = pd.DataFrame(
        {
            "top1_probability":
                pd.to_numeric(
                    frame[
                        "top1_probability"
                    ],
                    errors="coerce",
                ),

            "top2_probability":
                pd.to_numeric(
                    frame[
                        "top2_probability"
                    ],
                    errors="coerce",
                ),

            "top3_probability":
                pd.to_numeric(
                    frame[
                        "top3_probability"
                    ],
                    errors="coerce",
                ),

            "decision_margin":
                pd.to_numeric(
                    frame[
                        "decision_margin"
                    ],
                    errors="coerce",
                ),

            "rolling_pose_motion":
                pd.to_numeric(
                    frame[
                        "rolling_pose_motion"
                    ],
                    errors="coerce",
                ),

            "rolling_hand_motion":
                pd.to_numeric(
                    frame[
                        "rolling_hand_motion"
                    ],
                    errors="coerce",
                ),

            "rolling_total_motion":
                pd.to_numeric(
                    frame[
                        "rolling_total_motion"
                    ],
                    errors="coerce",
                ),

            "rolling_any_hand_percent":
                pd.to_numeric(
                    frame[
                        "rolling_any_hand_percent"
                    ],
                    errors="coerce",
                ),

            "rolling_both_hands_percent":
                pd.to_numeric(
                    frame[
                        "rolling_both_hands_percent"
                    ],
                    errors="coerce",
                ),
        }
    ).reset_index(
        drop=True
    )

    numeric[
        "top1_top3_gap"
    ] = (
        numeric[
            "top1_probability"
        ]
        - numeric[
            "top3_probability"
        ]
    )

    numeric[
        "top3_probability_sum"
    ] = (
        numeric[
            "top1_probability"
        ]
        + numeric[
            "top2_probability"
        ]
        + numeric[
            "top3_probability"
        ]
    )

    numeric[
        "top3_residual_probability"
    ] = np.maximum(
        0.0,
        1.0
        - numeric[
            "top3_probability_sum"
        ],
    )

    numeric[
        "probability_entropy_4bin"
    ] = [
        phase5c2.entropy_four_bins(
            p1,
            p2,
            p3,
        )
        for p1, p2, p3 in zip(
            numeric[
                "top1_probability"
            ],
            numeric[
                "top2_probability"
            ],
            numeric[
                "top3_probability"
            ],
        )
    ]

    # IMPORTANT:
    # `frame` already contains the nine raw diagnostic columns that are also
    # present in `numeric`. Concatenating the full frame + numeric would create
    # duplicate column names. With pandas, selecting `built[feature_order]`
    # would then return BOTH copies of each duplicated label, expanding the
    # frozen 28-feature contract to 37 columns. Keep only the metadata required
    # by the serving replay and combine it with ONE canonical feature table.
    metadata_columns = [
        "camera_frame_number",
        "top1_label",
        "elapsed_seconds",
    ]

    missing_metadata = [
        column
        for column in metadata_columns
        if column not in frame.columns
    ]

    if missing_metadata:
        fail(
            "Prediction log is missing serving-replay metadata: "
            + ", ".join(missing_metadata)
        )

    metadata = frame[
        metadata_columns
    ].reset_index(
        drop=True
    )

    feature_table = pd.concat(
        [
            numeric,
            temporal,
        ],
        axis=1,
    )

    built = pd.concat(
        [
            metadata,
            feature_table,
        ],
        axis=1,
    )

    missing = [
        feature
        for feature in feature_order
        if feature not in built.columns
    ]

    if missing:
        fail(
            "Frozen gate feature reconstruction is missing: "
            + ", ".join(missing)
        )

    # Guard against any accidental duplicate feature names. The frozen RF must
    # always receive exactly the 28 features declared by GATE_FEATURE_CONTRACT.
    duplicate_feature_names = [
        feature
        for feature in feature_order
        if list(
            built.columns
        ).count(
            feature
        )
        != 1
    ]

    if duplicate_feature_names:
        fail(
            "Duplicate or ambiguous frozen gate features detected: "
            + ", ".join(
                sorted(
                    set(
                        duplicate_feature_names
                    )
                )
            )
        )

    if built[
        feature_order
    ].isna().any().any():
        fail(
            "NaN detected in reconstructed frozen gate features."
        )

    if built[
        feature_order
    ].shape[
        1
    ] != len(
        feature_order
    ):
        fail(
            "Frozen gate feature-width mismatch after reconstruction: "
            f"{built[feature_order].shape[1]} != {len(feature_order)}"
        )

    return built


# =============================================================================
# Serving replay
# =============================================================================

def replay_sample(
    active_frames: pd.DataFrame,
    gate_rows: pd.DataFrame,
    gate_model,
    feature_order,
    gate_threshold,
    temporal_window,
    persistence_ratio,
    pose_reset_frames,
):
    """
    Replay the frozen serving layer in camera-frame order.
    """

    frames = active_frames.sort_values(
        "camera_frame_number"
    ).reset_index(
        drop=True
    )

    gate_rows = gate_rows.sort_values(
        "camera_frame_number"
    ).reset_index(
        drop=True
    )

    prediction_by_frame = {}

    if len(gate_rows):
        X = gate_rows[
            feature_order
        ].to_numpy(
            dtype=np.float64
        )

        expected_gate_features = int(
            getattr(
                gate_model,
                "n_features_in_",
                len(
                    feature_order
                ),
            )
        )

        if X.shape[
            1
        ] != expected_gate_features:
            fail(
                "Frozen RF input-width mismatch before predict_proba: "
                f"X has {X.shape[1]} features, RF expects "
                f"{expected_gate_features}."
            )

        probabilities = gate_model.predict_proba(
            X
        )[
            :,
            1,
        ]

        for row_index, (
            _,
            row,
        ) in enumerate(
            gate_rows.iterrows()
        ):
            prediction_by_frame[
                int(
                    row[
                        "camera_frame_number"
                    ]
                )
            ] = {
                "raw_label":
                    str(
                        row[
                            "top1_label"
                        ]
                    ),

                "gate_probability":
                    float(
                        probabilities[
                            row_index
                        ]
                    ),
            }

    accepted_history = deque(
        maxlen=temporal_window
    )

    emitted_signs = []
    event_rows = []

    reset_active = False
    pose_frames_since_reset = POSE_BUFFER_LENGTH

    for _, frame in frames.iterrows():
        camera_frame = int(
            frame[
                "camera_frame_number"
            ]
        )

        pose_present = bool(
            int(
                frame[
                    "pose_present"
                ]
            )
        )

        consecutive_missing = int(
            frame[
                "consecutive_pose_missing_frames"
            ]
        )

        visible_state = "NO_SIGN"
        emitted_label = ""

        if not pose_present:
            visible_state = "NO_SIGN"

            if (
                consecutive_missing
                >= pose_reset_frames
            ):
                accepted_history.clear()
                reset_active = True
                pose_frames_since_reset = 0

        else:
            if reset_active:
                pose_frames_since_reset += 1

            raw = prediction_by_frame.get(
                camera_frame
            )

            buffer_eligible = (
                not reset_active
                or pose_frames_since_reset
                >= POSE_BUFFER_LENGTH
            )

            if (
                raw is not None
                and buffer_eligible
            ):
                gate_probability = raw[
                    "gate_probability"
                ]

                raw_label = raw[
                    "raw_label"
                ]

                if (
                    gate_probability
                    < gate_threshold
                ):
                    accepted_history.clear()
                    visible_state = "NO_SIGN"

                else:
                    accepted_history.append(
                        raw_label
                    )

                    if len(
                        accepted_history
                    ) < temporal_window:
                        visible_state = "UNCERTAIN"

                    else:
                        counts = Counter(
                            accepted_history
                        )

                        majority_label, majority_count = (
                            counts.most_common(
                                1
                            )[
                                0
                            ]
                        )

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
                            visible_state = "SIGN"
                            emitted_label = raw_label
                            emitted_signs.append(
                                raw_label
                            )

                        else:
                            visible_state = "UNCERTAIN"

                if (
                    reset_active
                    and pose_frames_since_reset
                    >= POSE_BUFFER_LENGTH
                ):
                    # Buffer has now refilled enough to become eligible.
                    reset_active = False

            elif raw is not None:
                # A logged raw prediction exists, but the frozen serving policy
                # would still be refilling after an 8-frame pose reset.
                visible_state = "NO_SIGN"

        event_rows.append(
            {
                "camera_frame_number":
                    camera_frame,

                "pose_present":
                    int(
                        pose_present
                    ),

                "consecutive_pose_missing_frames":
                    consecutive_missing,

                "buffer_refill_guard_active":
                    int(
                        reset_active
                    ),

                "pose_frames_since_reset":
                    pose_frames_since_reset
                    if reset_active
                    else "",

                "visible_state":
                    visible_state,

                "emitted_label":
                    emitted_label,
            }
        )

    return (
        emitted_signs,
        event_rows,
    )


# =============================================================================
# Metrics
# =============================================================================

def bootstrap_proportion(
    values,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=BOOTSTRAP_SEED,
):
    values = np.asarray(
        values,
        dtype=float,
    )

    if len(
        values
    ) == 0:
        return {
            "estimate": None,
            "ci95_low": None,
            "ci95_high": None,
        }

    estimate = float(
        values.mean()
    )

    if len(
        values
    ) == 1:
        return {
            "estimate": estimate,
            "ci95_low": estimate,
            "ci95_high": estimate,
        }

    rng = np.random.default_rng(
        seed
    )

    indices = rng.integers(
        0,
        len(
            values
        ),
        size=(
            iterations,
            len(
                values
            ),
        ),
    )

    means = values[
        indices
    ].mean(
        axis=1
    )

    low, high = np.quantile(
        means,
        [
            0.025,
            0.975,
        ],
    )

    return {
        "estimate":
            estimate,

        "ci95_low":
            float(
                low
            ),

        "ci95_high":
            float(
                high
            ),
    }


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 104)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5D.2 — ONE-TIME FROZEN SERVING-POLICY CAL-HOLDOUT EVALUATION")
    print("=" * 104)
    print()

    if FINAL_MARKER.exists():
        fail(
            "Final CAL-HOLDOUT evaluation marker already exists.\n"
            "This holdout has already been consumed. Refusing to evaluate again:\n"
            f"{FINAL_MARKER}"
        )

    audit_path, audit = latest_pass_audit()

    manifest, policy = verify_frozen_policy()

    feature_contract = load_json(
        FEATURE_CONTRACT_PATH
    )

    feature_order = list(
        feature_contract[
            "feature_order"
        ]
    )

    gate_threshold = float(
        policy[
            "gate"
        ][
            "probability_threshold"
        ]
    )

    temporal_window = int(
        policy[
            "temporal_confirmation"
        ][
            "window_predictions"
        ]
    )

    persistence_ratio = float(
        policy[
            "temporal_confirmation"
        ][
            "required_persistence_ratio"
        ]
    )

    pose_reset_frames = int(
        policy[
            "pose_and_buffer"
        ][
            "pose_loss_reset_frames"
        ]
    )

    print(
        f"Verified holdout audit       : PASS 93/93"
    )

    print(
        f"Frozen policy                : {manifest['policy_id']}"
    )

    print(
        f"Gate                          : rf_diag @ {gate_threshold:.2f}"
    )

    print(
        f"Temporal confirmation         : "
        f"{temporal_window} predictions / {persistence_ratio:.2f}"
    )

    print(
        f"Pose-loss reset               : {pose_reset_frames} frames"
    )

    print(
        "Dataset v1 TEST              : NOT READ"
    )

    print(
        "Policy/model modification     : NONE"
    )

    print()
    print(
        "This run CONSUMES CAL-HOLDOUT for final serving-policy evaluation."
    )
    print()

    phase5c2 = import_module_from_path(
        "ssl_frozen_phase5c2_eval",
        FROZEN_PHASE5C2_SOURCE,
    )

    gate_model = joblib.load(
        GATE_PATH
    )

    output_dir = (
        OUTPUT_ROOT
        / f"final_holdout_eval_{datetime.now():%Y%m%d_%H%M%S}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    sample_rows = []
    event_rows_all = []

    sign_results = []
    idle_results = []
    unknown_results = []
    no_person_results = []

    per_sign = defaultdict(
        lambda: {
            "samples": 0,
            "correct": 0,
            "clean_correct": 0,
            "wrong": 0,
        }
    )

    session_summaries = sorted(
        CAL_HOLDOUT_ROOT.glob(
            "*/collection_summary.json"
        )
    )

    evaluated_samples = 0

    for summary_path in session_summaries:
        session_dir = (
            summary_path.parent
        )

        summary = load_json(
            summary_path
        )

        if summary.get(
            "subset"
        ) != "cal_holdout":
            continue

        scenario = str(
            summary[
                "scenario"
            ]
        )

        sign_label = (
            str(
                summary.get(
                    "sign_label"
                )
            )
            if scenario == "sign"
            else ""
        )

        completed = int(
            summary[
                "completed_samples"
            ]
        )

        frames = pd.read_csv(
            session_dir
            / "frame_log.csv"
        )

        predictions = pd.read_csv(
            session_dir
            / "prediction_log.csv"
        )

        active_frames_all = frames[
            frames[
                "phase"
            ].astype(str)
            == "ACTIVE"
        ].copy()

        active_predictions_all = predictions[
            predictions[
                "phase"
            ].astype(str)
            == "ACTIVE"
        ].copy()

        for sample_number in range(
            1,
            completed
            + 1,
        ):
            evaluated_samples += 1

            active_frames = active_frames_all[
                pd.to_numeric(
                    active_frames_all[
                        "sample_number"
                    ],
                    errors="coerce",
                )
                == sample_number
            ].copy()

            active_predictions = active_predictions_all[
                pd.to_numeric(
                    active_predictions_all[
                        "sample_number"
                    ],
                    errors="coerce",
                )
                == sample_number
            ].copy()

            gate_rows = build_gate_rows_for_sample(
                active_predictions,
                phase5c2,
                feature_order,
            )

            emitted_signs, event_rows = replay_sample(
                active_frames,
                gate_rows,
                gate_model,
                feature_order,
                gate_threshold,
                temporal_window,
                persistence_ratio,
                pose_reset_frames,
            )

            unique_emitted = sorted(
                set(
                    emitted_signs
                )
            )

            correct_emitted = False
            wrong_emitted = False

            if scenario == "sign":
                correct_emitted = (
                    sign_label
                    in emitted_signs
                )

                wrong_emitted = any(
                    label
                    != sign_label
                    for label in emitted_signs
                )

                clean_correct = (
                    correct_emitted
                    and not wrong_emitted
                )

                per_sign[
                    sign_label
                ][
                    "samples"
                ] += 1

                per_sign[
                    sign_label
                ][
                    "correct"
                ] += int(
                    correct_emitted
                )

                per_sign[
                    sign_label
                ][
                    "clean_correct"
                ] += int(
                    clean_correct
                )

                per_sign[
                    sign_label
                ][
                    "wrong"
                ] += int(
                    wrong_emitted
                )

                sign_results.append(
                    {
                        "correct":
                            int(
                                correct_emitted
                            ),

                        "clean_correct":
                            int(
                                clean_correct
                            ),

                        "wrong":
                            int(
                                wrong_emitted
                            ),
                    }
                )

            else:
                false_positive = bool(
                    emitted_signs
                )

                if scenario == "idle":
                    idle_results.append(
                        int(
                            not false_positive
                        )
                    )

                elif scenario == "unknown":
                    unknown_results.append(
                        int(
                            not false_positive
                        )
                    )

                elif scenario == "no_person":
                    no_person_results.append(
                        int(
                            not false_positive
                        )
                    )

            pose_present_frames = int(
                pd.to_numeric(
                    active_frames[
                        "pose_present"
                    ],
                    errors="coerce",
                )
                .fillna(0)
                .sum()
            )

            sample_row = {
                "session":
                    session_dir.name,

                "scenario":
                    scenario,

                "sign_label":
                    sign_label,

                "sample_number":
                    sample_number,

                "active_frame_rows":
                    len(
                        active_frames
                    ),

                "raw_prediction_rows":
                    len(
                        active_predictions
                    ),

                "pose_present_frames":
                    pose_present_frames,

                "serving_emission_rows":
                    len(
                        emitted_signs
                    ),

                "unique_emitted_signs":
                    "|".join(
                        unique_emitted
                    ),

                "correct_sign_emitted":
                    int(
                        correct_emitted
                    )
                    if scenario
                    == "sign"
                    else "",

                "wrong_sign_emitted":
                    int(
                        wrong_emitted
                    )
                    if scenario
                    == "sign"
                    else "",

                "non_sign_rejected":
                    (
                        int(
                            len(
                                emitted_signs
                            )
                            == 0
                        )
                        if scenario
                        != "sign"
                        else ""
                    ),
            }

            sample_rows.append(
                sample_row
            )

            for event in event_rows:
                event_rows_all.append(
                    {
                        "session":
                            session_dir.name,

                        "scenario":
                            scenario,

                        "sign_label":
                            sign_label,

                        "sample_number":
                            sample_number,

                        **event,
                    }
                )

    if evaluated_samples != EXPECTED_TOTAL:
        fail(
            f"Expected 93 evaluated samples, got {evaluated_samples}."
        )

    if len(
        sign_results
    ) != 60:
        fail(
            f"Expected 60 sign samples, got {len(sign_results)}."
        )

    if len(
        idle_results
    ) != 10:
        fail(
            f"Expected 10 idle samples, got {len(idle_results)}."
        )

    if len(
        unknown_results
    ) != 15:
        fail(
            f"Expected 15 unknown samples, got {len(unknown_results)}."
        )

    if len(
        no_person_results
    ) != 8:
        fail(
            f"Expected 8 no-person samples, got {len(no_person_results)}."
        )

    sign_correct_values = [
        row[
            "correct"
        ]
        for row in sign_results
    ]

    sign_clean_values = [
        row[
            "clean_correct"
        ]
        for row in sign_results
    ]

    sign_wrong_values = [
        row[
            "wrong"
        ]
        for row in sign_results
    ]

    sign_correct_ci = bootstrap_proportion(
        sign_correct_values
    )

    sign_clean_ci = bootstrap_proportion(
        sign_clean_values
    )

    sign_wrong_ci = bootstrap_proportion(
        sign_wrong_values
    )

    idle_ci = bootstrap_proportion(
        idle_results
    )

    unknown_ci = bootstrap_proportion(
        unknown_results
    )

    no_person_ci = bootstrap_proportion(
        no_person_results
    )

    non_sign_all = (
        idle_results
        + unknown_results
        + no_person_results
    )

    non_sign_ci = bootstrap_proportion(
        non_sign_all
    )

    # Overall sample-level "safe outcome":
    # known sign -> correct emitted AND no wrong emitted
    # non-sign -> no SIGN emitted
    overall_safe_values = (
        sign_clean_values
        + non_sign_all
    )

    overall_safe_ci = bootstrap_proportion(
        overall_safe_values
    )

    per_sign_rows = []

    for label in LABELS:
        stats = per_sign[
            label
        ]

        if stats[
            "samples"
        ] != 3:
            fail(
                f"Per-sign sample count mismatch for {label}: "
                f"{stats['samples']} != 3"
            )

        per_sign_rows.append(
            {
                "sign":
                    label,

                "samples":
                    stats[
                        "samples"
                    ],

                "correct_samples":
                    stats[
                        "correct"
                    ],

                "correct_sample_fraction":
                    stats[
                        "correct"
                    ]
                    / stats[
                        "samples"
                    ],

                "clean_correct_samples":
                    stats[
                        "clean_correct"
                    ],

                "clean_correct_fraction":
                    stats[
                        "clean_correct"
                    ]
                    / stats[
                        "samples"
                    ],

                "wrong_emission_samples":
                    stats[
                        "wrong"
                    ],

                "wrong_emission_fraction":
                    stats[
                        "wrong"
                    ]
                    / stats[
                        "samples"
                    ],
            }
        )

    macro_sign_success = float(
        np.mean(
            [
                row[
                    "correct_sample_fraction"
                ]
                for row in per_sign_rows
            ]
        )
    )

    worst_sign_success = float(
        min(
            row[
                "correct_sample_fraction"
            ]
            for row in per_sign_rows
        )
    )

    # no_person pose-only descriptive baseline
    no_person_sample_rows = [
        row
        for row in sample_rows
        if row[
            "scenario"
        ]
        == "no_person"
    ]

    no_person_zero_pose_fraction = float(
        np.mean(
            [
                int(
                    row[
                        "pose_present_frames"
                    ]
                    == 0
                )
                for row in no_person_sample_rows
            ]
        )
    )

    # Save evidence.
    write_csv(
        output_dir
        / "final_holdout_sample_results.csv",
        sample_rows,
    )

    write_csv(
        output_dir
        / "final_holdout_per_sign_results.csv",
        per_sign_rows,
    )

    write_csv(
        output_dir
        / "final_holdout_serving_event_replay.csv",
        event_rows_all,
    )

    metric_rows = [
        {
            "metric":
                "known_sign_correct_sample_success",

            **sign_correct_ci,
        },
        {
            "metric":
                "known_sign_clean_correct_sample_success",

            **sign_clean_ci,
        },
        {
            "metric":
                "known_sign_wrong_emission_rate",

            **sign_wrong_ci,
        },
        {
            "metric":
                "idle_rejection",

            **idle_ci,
        },
        {
            "metric":
                "unknown_rejection",

            **unknown_ci,
        },
        {
            "metric":
                "no_person_rejection",

            **no_person_ci,
        },
        {
            "metric":
                "all_non_sign_rejection",

            **non_sign_ci,
        },
        {
            "metric":
                "overall_safe_sample_outcome",

            **overall_safe_ci,
        },
    ]

    write_csv(
        output_dir
        / "final_holdout_metrics_with_bootstrap_ci.csv",
        metric_rows,
    )

    # Figures.
    plt.figure(
        figsize=(
            13,
            6,
        )
    )

    plt.bar(
        [
            row[
                "sign"
            ]
            for row in per_sign_rows
        ],
        [
            row[
                "correct_sample_fraction"
            ]
            for row in per_sign_rows
        ],
    )

    plt.ylim(
        0,
        1.0,
    )

    plt.ylabel(
        "Correct serving success (3 holdout samples/sign)"
    )

    plt.xlabel(
        "Sign"
    )

    plt.title(
        "Phase 5D.2 — Frozen Serving Policy on CAL-HOLDOUT\n"
        "Per-sign sample success"
    )

    plt.xticks(
        rotation=55,
        ha="right",
    )

    plt.tight_layout()

    per_sign_png = (
        output_dir
        / "final_holdout_per_sign_success.png"
    )

    plt.savefig(
        per_sign_png,
        dpi=180,
    )

    plt.close()

    category_names = [
        "Known sign\ncorrect",
        "Known sign\nclean correct",
        "Idle\nrejection",
        "Unknown\nrejection",
        "No-person\nrejection",
        "All non-sign\nrejection",
    ]

    category_values = [
        sign_correct_ci[
            "estimate"
        ],
        sign_clean_ci[
            "estimate"
        ],
        idle_ci[
            "estimate"
        ],
        unknown_ci[
            "estimate"
        ],
        no_person_ci[
            "estimate"
        ],
        non_sign_ci[
            "estimate"
        ],
    ]

    plt.figure(
        figsize=(
            11,
            6,
        )
    )

    plt.bar(
        category_names,
        category_values,
    )

    plt.ylim(
        0,
        1.0,
    )

    plt.ylabel(
        "Sample-level fraction"
    )

    plt.title(
        "Phase 5D.2 — Final Frozen Serving-Policy CAL-HOLDOUT Results"
    )

    plt.tight_layout()

    category_png = (
        output_dir
        / "final_holdout_category_metrics.png"
    )

    plt.savefig(
        category_png,
        dpi=180,
    )

    plt.close()

    development_metrics = manifest.get(
        "development_evidence",
        {}
    )

    summary = {
        "phase":
            "Phase 5D.2 One-Time Frozen Serving-Policy CAL-HOLDOUT Evaluation",

        "generated_utc":
            utc_now(),

        "evaluation_status":
            "FINAL_COMPLETE",

        "cal_holdout_consumed":
            True,

        "verified_phase_5d1_audit":
            str(
                audit_path
            ),

        "frozen_policy_id":
            manifest[
                "policy_id"
            ],

        "frozen_policy_parameters": {
            "gate_model":
                "rf_diag",

            "gate_probability_threshold":
                gate_threshold,

            "temporal_window":
                temporal_window,

            "persistence_ratio":
                persistence_ratio,

            "pose_loss_reset_frames":
                pose_reset_frames,
        },

        "sample_counts": {
            "known_sign":
                60,

            "idle":
                10,

            "unknown":
                15,

            "no_person":
                8,

            "total":
                93,
        },

        "final_holdout_metrics": {
            "known_sign_correct_sample_success":
                sign_correct_ci,

            "known_sign_clean_correct_sample_success":
                sign_clean_ci,

            "known_sign_wrong_emission_rate":
                sign_wrong_ci,

            "macro_per_sign_sample_success":
                macro_sign_success,

            "worst_sign_sample_success":
                worst_sign_success,

            "idle_rejection":
                idle_ci,

            "unknown_rejection":
                unknown_ci,

            "no_person_rejection":
                no_person_ci,

            "all_non_sign_rejection":
                non_sign_ci,

            "overall_safe_sample_outcome":
                overall_safe_ci,

            "no_person_zero_pose_sample_fraction_descriptive":
                no_person_zero_pose_fraction,
        },

        "cal_dev_reference_only_not_retuned": {
            "sign_sample_success":
                development_metrics.get(
                    "sign_sample_success"
                ),

            "worst_sign_sample_success":
                development_metrics.get(
                    "worst_sign_sample_success"
                ),

            "wrong_sign_sample_emission":
                development_metrics.get(
                    "wrong_sign_sample_emission"
                ),

            "idle_rejection":
                development_metrics.get(
                    "idle_rejection"
                ),

            "unknown_rejection":
                development_metrics.get(
                    "unknown_rejection"
                ),
        },

        "replay_limitation":
            (
                "The holdout collector logged raw live predictions before the "
                "frozen serving state machine was physically integrated into "
                "the collector. Gate, temporal confirmation, current-pose "
                "suppression, and 64-pose-frame eligibility after an 8-frame "
                "pose reset are replayed. Hidden 258-feature contents after a "
                "hypothetical raw-buffer reset cannot be reconstructed from "
                "the logs; this limitation primarily concerns no-person "
                "MediaPipe false-positive pose runs."
            ),

        "governance": {
            "dataset_v1_test_read":
                False,

            "model_v1_modified":
                False,

            "rf_gate_modified":
                False,

            "threshold_or_rule_selection_performed":
                False,

            "policy_changed_after_holdout":
                False,

            "holdout_may_be_used_for_future_tuning":
                False,
        },

        "next_stage":
            (
                "CAL-HOLDOUT is now consumed. Preserve these results as final "
                "serving-policy evidence. Any future serving-policy change "
                "requires a separately versioned policy and a new untouched "
                "holdout rather than reusing this CAL-HOLDOUT."
            ),

        "evidence_files": {
            "sample_results_csv":
                str(
                    output_dir
                    / "final_holdout_sample_results.csv"
                ),

            "per_sign_csv":
                str(
                    output_dir
                    / "final_holdout_per_sign_results.csv"
                ),

            "metrics_ci_csv":
                str(
                    output_dir
                    / "final_holdout_metrics_with_bootstrap_ci.csv"
                ),

            "event_replay_csv":
                str(
                    output_dir
                    / "final_holdout_serving_event_replay.csv"
                ),

            "per_sign_png":
                str(
                    per_sign_png
                ),

            "category_png":
                str(
                    category_png
                ),
        },
    }

    summary_path = (
        output_dir
        / "FINAL_CAL_HOLDOUT_EVALUATION_SUMMARY.json"
    )

    write_json(
        summary_path,
        summary,
    )

    # Write marker LAST so an interrupted run is not mistaken for completed.
    marker = {
        "status":
            "CAL_HOLDOUT_FINAL_EVALUATION_COMPLETE",

        "completed_utc":
            utc_now(),

        "holdout_samples":
            93,

        "final_summary":
            str(
                summary_path
            ),

        "final_summary_sha256":
            sha256_file(
                summary_path
            ),

        "policy_id":
            manifest[
                "policy_id"
            ],

        "future_rule_tuning_on_this_holdout_forbidden":
            True,
    }

    write_json(
        FINAL_MARKER,
        marker,
    )

    print()
    print("=" * 104)
    print("FINAL CAL-HOLDOUT EVALUATION COMPLETE — HOLDOUT NOW CONSUMED")
    print("=" * 104)

    print(
        f"Known-sign correct success     : "
        f"{sign_correct_ci['estimate']:.2%}"
    )

    print(
        f"Known-sign clean success       : "
        f"{sign_clean_ci['estimate']:.2%}"
    )

    print(
        f"Known-sign wrong-emission rate : "
        f"{sign_wrong_ci['estimate']:.2%}"
    )

    print(
        f"Macro per-sign success         : "
        f"{macro_sign_success:.2%}"
    )

    print(
        f"Worst-sign success             : "
        f"{worst_sign_success:.2%}"
    )

    print(
        f"Idle rejection                 : "
        f"{idle_ci['estimate']:.2%}"
    )

    print(
        f"Unknown rejection              : "
        f"{unknown_ci['estimate']:.2%}"
    )

    print(
        f"No-person rejection            : "
        f"{no_person_ci['estimate']:.2%}"
    )

    print(
        f"All non-sign rejection         : "
        f"{non_sign_ci['estimate']:.2%}"
    )

    print(
        f"Overall safe sample outcome    : "
        f"{overall_safe_ci['estimate']:.2%}"
    )

    print()
    print(
        "Dataset v1 TEST                : NOT READ"
    )

    print(
        "Model / gate modified          : NO"
    )

    print(
        "Threshold/rule selection       : NO"
    )

    print(
        "CAL-HOLDOUT                    : CONSUMED — DO NOT RETUNE ON IT"
    )

    print()
    print(
        f"Final evidence:\n{output_dir}"
    )


if __name__ == "__main__":
    main()

