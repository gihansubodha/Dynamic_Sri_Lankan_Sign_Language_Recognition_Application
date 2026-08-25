from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5C.2 — Second-Stage Serving-Gate Comparison
# =============================================================================
#
# PURPOSE
# -------
# Compare lightweight binary serving gates using CAL-DEV ONLY.
#
# The frozen Transformer still decides WHICH of the 20 signs is predicted.
# The serving gate learns only whether the current raw Transformer prediction
# is safe enough to expose:
#
#   ACCEPT = labelled sign window AND raw top-1 == labelled sign
#   REJECT = wrong raw sign OR idle OR unknown gesture
#
# The gate therefore does NOT "correct" a wrong Transformer class. It can only
# accept or suppress the raw class.
#
# Leakage controls
# ----------------
# - Cross-validation split unit = COMPLETE 4-second calibration sample.
# - Rows from the same sample never appear in both train and validation folds.
# - Dataset v1 TEST is never read.
# - CAL-HOLDOUT is never read.
# - Model v1 is never modified.
#
# Compared model families
# -----------------------
# Diagnostic-only and class-aware versions of:
#   1) Logistic Regression
#   2) Shallow Decision Tree
#   3) Small Random Forest
#
# Class-aware variants add one-hot RAW predicted-class identity. This allows
# class-specific calibration while keeping the frozen 20-way classifier intact.
#
# After out-of-fold gate probabilities are created, this script evaluates
# temporal persistence settings on those OOF probabilities. It does NOT freeze
# the final policy. Phase 5C.3 will explicitly review/freeze one complete policy.
# =============================================================================

import csv
import json
import math
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# =============================================================================
# Paths / protocol
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

CAL_DEV_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "full_protocol_v1"
    / "cal_dev"
)

AUDIT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5b4"
)

TRADEOFF_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c1b"
)

OUTPUT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c2"
)

PROTOCOL_ID = "ssl_live_calibration_protocol_v1"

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

EXPECTED_COUNTS = {
    "sign": 100,
    "idle": 20,
    "unknown": 25,
    "no_person": 12,
}

# Serving-policy search on OOF gate probabilities.
GATE_PROB_THRESHOLDS = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
]

STABILITY_WINDOWS = [3, 5, 7]
STABILITY_RATIOS = [0.60, 0.75, 1.00]

# Same diagnostic review targets used in Phase 5C.1b.
# These are review targets, not yet frozen production requirements.
DIAGNOSTIC_TARGETS = {
    "idle_rejection_min": 0.95,
    "unknown_rejection_min": 0.80,
    "worst_sign_sample_success_min": 0.40,
    "wrong_sign_sample_emission_max": 0.15,
}

RANDOM_STATE = 42
N_SPLITS = 5


# =============================================================================
# Helpers
# =============================================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def fail(message: str):
    raise SystemExit(
        "\nPHASE 5C.2 SERVING-GATE COMPARISON ABORTED\n"
        "=========================================\n"
        + message
    )


def load_json(path: Path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def write_csv(
    path: Path,
    rows: list[dict],
):
    if not rows:
        return

    # Some audit tables intentionally contain heterogeneous row types.
    # Example: no_person sample rows include pose_positive_frames, while
    # person-present sample rows contain safe_accept_rows/reject_rows.
    # Build the CSV schema from the UNION of keys across all rows rather than
    # assuming every row has exactly the same keys as rows[0].
    fieldnames = []

    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    normalized_rows = [
        {
            field: row.get(field, "")
            for field in fieldnames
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
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(
            normalized_rows
        )


def latest_pass_cal_dev_audit():
    paths = sorted(
        AUDIT_ROOT.glob(
            "cal_dev_audit_*/CAL_DEV_AUDIT_SUMMARY.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for path in paths:
        data = load_json(
            path
        )

        if (
            data.get(
                "final_audit_status"
            )
            == "PASS"
            and int(
                data.get(
                    "observed_total_samples",
                    -1,
                )
            )
            == 157
            and data.get(
                "cal_holdout_accessed"
            )
            is False
        ):
            return path, data

    fail(
        "No PASS Phase 5B.4 CAL-DEV audit found."
    )


def latest_threshold_rejection_audit():
    paths = sorted(
        TRADEOFF_ROOT.glob(
            "tradeoff_audit_*/PHASE_5C1B_TRADEOFF_AUDIT.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for path in paths:
        data = load_json(
            path
        )

        if (
            data.get(
                "decision"
            )
            == "DO_NOT_FREEZE_THRESHOLD_ONLY_RULE"
            and data.get(
                "cal_holdout_accessed"
            )
            is False
        ):
            return path, data

    fail(
        "No Phase 5C.1b threshold-only rejection audit found."
    )


def entropy_four_bins(
    p1: float,
    p2: float,
    p3: float,
):
    residual = max(
        0.0,
        1.0
        - p1
        - p2
        - p3,
    )

    probs = np.asarray(
        [
            p1,
            p2,
            p3,
            residual,
        ],
        dtype=float,
    )

    probs = probs[
        probs > 0
    ]

    if len(
        probs
    ) == 0:
        return 0.0

    return float(
        -np.sum(
            probs
            * np.log(
                probs
            )
        )
    )


def causal_temporal_features(
    frame: pd.DataFrame,
):
    """
    Compute causal features in prediction order within one complete sample.
    Ground truth is NOT used.
    """

    raw_labels = (
        frame[
            "top1_label"
        ]
        .astype(str)
        .tolist()
    )

    confidence = pd.to_numeric(
        frame[
            "top1_probability"
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    margin = pd.to_numeric(
        frame[
            "decision_margin"
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    total_motion = pd.to_numeric(
        frame[
            "rolling_total_motion"
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    any_hand = pd.to_numeric(
        frame[
            "rolling_any_hand_percent"
        ],
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    rows = []

    same_run = 0
    previous = None

    for index, label in enumerate(
        raw_labels
    ):
        if label == previous:
            same_run += 1
        else:
            same_run = 1
            previous = label

        def label_persistence(
            window: int,
        ):
            start = max(
                0,
                index
                - window
                + 1,
            )

            recent = raw_labels[
                start:
                index
                + 1
            ]

            return (
                sum(
                    item == label
                    for item in recent
                )
                / len(
                    recent
                )
            )

        def switch_rate(
            window: int,
        ):
            start = max(
                0,
                index
                - window
                + 1,
            )

            recent = raw_labels[
                start:
                index
                + 1
            ]

            if len(
                recent
            ) <= 1:
                return 0.0

            switches = sum(
                recent[i]
                != recent[i - 1]
                for i in range(
                    1,
                    len(
                        recent
                    ),
                )
            )

            return switches / (
                len(
                    recent
                )
                - 1
            )

        def mean_recent(
            values,
            window: int,
        ):
            start = max(
                0,
                index
                - window
                + 1,
            )

            return float(
                np.mean(
                    values[
                        start:
                        index
                        + 1
                    ]
                )
            )

        def std_recent(
            values,
            window: int,
        ):
            start = max(
                0,
                index
                - window
                + 1,
            )

            return float(
                np.std(
                    values[
                        start:
                        index
                        + 1
                    ]
                )
            )

        rows.append(
            {
                "same_label_run":
                    float(
                        same_run
                    ),

                "same_label_run_capped10":
                    float(
                        min(
                            same_run,
                            10,
                        )
                        / 10.0
                    ),

                "persistence_3":
                    label_persistence(
                        3
                    ),

                "persistence_5":
                    label_persistence(
                        5
                    ),

                "persistence_7":
                    label_persistence(
                        7
                    ),

                "switch_rate_5":
                    switch_rate(
                        5
                    ),

                "switch_rate_7":
                    switch_rate(
                        7
                    ),

                "confidence_mean_3":
                    mean_recent(
                        confidence,
                        3,
                    ),

                "confidence_mean_5":
                    mean_recent(
                        confidence,
                        5,
                    ),

                "confidence_std_5":
                    std_recent(
                        confidence,
                        5,
                    ),

                "margin_mean_3":
                    mean_recent(
                        margin,
                        3,
                    ),

                "margin_mean_5":
                    mean_recent(
                        margin,
                        5,
                    ),

                "motion_mean_3":
                    mean_recent(
                        total_motion,
                        3,
                    ),

                "motion_mean_5":
                    mean_recent(
                        total_motion,
                        5,
                    ),

                "hand_coverage_mean_3":
                    mean_recent(
                        any_hand,
                        3,
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# =============================================================================
# Build leakage-safe CAL-DEV row dataset
# =============================================================================

def build_dataset():
    row_frames = []
    sample_records = []

    counts = defaultdict(
        int
    )

    for summary_path in sorted(
        CAL_DEV_ROOT.glob(
            "*/collection_summary.json"
        )
    ):
        session_dir = (
            summary_path.parent
        )

        summary = load_json(
            summary_path
        )

        if (
            summary.get(
                "protocol_id"
            )
            != PROTOCOL_ID
        ):
            continue

        if (
            summary.get(
                "subset"
            )
            != "cal_dev"
        ):
            continue

        scenario = summary.get(
            "scenario"
        )

        sign_label = summary.get(
            "sign_label"
        )

        completed = int(
            summary.get(
                "completed_samples",
                0,
            )
        )

        pred_path = (
            session_dir
            / "prediction_log.csv"
        )

        frame_path = (
            session_dir
            / "frame_log.csv"
        )

        if (
            not pred_path.exists()
            or not frame_path.exists()
        ):
            fail(
                f"Missing formal CAL-DEV log in {session_dir}"
            )

        predictions = pd.read_csv(
            pred_path
        )

        frames = pd.read_csv(
            frame_path
        )

        active_predictions = predictions[
            predictions[
                "phase"
            ].astype(str)
            == "ACTIVE"
        ].copy()

        active_frames = frames[
            frames[
                "phase"
            ].astype(str)
            == "ACTIVE"
        ].copy()

        for sample_number in range(
            1,
            completed
            + 1,
        ):
            sample_uid = (
                f"{session_dir.name}"
                f"::sample_{sample_number:03d}"
            )

            counts[
                scenario
            ] += 1

            sample_pred = active_predictions[
                pd.to_numeric(
                    active_predictions[
                        "sample_number"
                    ],
                    errors="coerce",
                )
                == sample_number
            ].copy()

            sample_pred = sample_pred.sort_values(
                "elapsed_seconds"
            ).reset_index(
                drop=True
            )

            sample_frames = active_frames[
                pd.to_numeric(
                    active_frames[
                        "sample_number"
                    ],
                    errors="coerce",
                )
                == sample_number
            ].copy()

            # no_person has zero prediction rows by design and is handled by the
            # pose-loss serving rule, not the binary classifier gate.
            if scenario == "no_person":
                sample_records.append(
                    {
                        "sample_uid":
                            sample_uid,

                        "session":
                            session_dir.name,

                        "scenario":
                            scenario,

                        "sign_label":
                            "",

                        "prediction_rows":
                            0,

                        "pose_positive_frames":
                            int(
                                pd.to_numeric(
                                    sample_frames[
                                        "pose_present"
                                    ],
                                    errors="coerce",
                                )
                                .fillna(0)
                                .sum()
                            ),
                    }
                )

                continue

            if len(
                sample_pred
            ) == 0:
                fail(
                    f"{sample_uid}: non-no_person sample has zero predictions"
                )

            temporal = causal_temporal_features(
                sample_pred
            )

            numeric = pd.DataFrame(
                {
                    "top1_probability":
                        pd.to_numeric(
                            sample_pred[
                                "top1_probability"
                            ],
                            errors="coerce",
                        ),

                    "top2_probability":
                        pd.to_numeric(
                            sample_pred[
                                "top2_probability"
                            ],
                            errors="coerce",
                        ),

                    "top3_probability":
                        pd.to_numeric(
                            sample_pred[
                                "top3_probability"
                            ],
                            errors="coerce",
                        ),

                    "decision_margin":
                        pd.to_numeric(
                            sample_pred[
                                "decision_margin"
                            ],
                            errors="coerce",
                        ),

                    "rolling_pose_motion":
                        pd.to_numeric(
                            sample_pred[
                                "rolling_pose_motion"
                            ],
                            errors="coerce",
                        ),

                    "rolling_hand_motion":
                        pd.to_numeric(
                            sample_pred[
                                "rolling_hand_motion"
                            ],
                            errors="coerce",
                        ),

                    "rolling_total_motion":
                        pd.to_numeric(
                            sample_pred[
                                "rolling_total_motion"
                            ],
                            errors="coerce",
                        ),

                    "rolling_any_hand_percent":
                        pd.to_numeric(
                            sample_pred[
                                "rolling_any_hand_percent"
                            ],
                            errors="coerce",
                        ),

                    "rolling_both_hands_percent":
                        pd.to_numeric(
                            sample_pred[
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
                entropy_four_bins(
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

            full = pd.concat(
                [
                    numeric,
                    temporal,
                ],
                axis=1,
            )

            full[
                "sample_uid"
            ] = sample_uid

            full[
                "session"
            ] = session_dir.name

            full[
                "scenario"
            ] = scenario

            full[
                "ground_truth_sign"
            ] = (
                sign_label
                if scenario
                == "sign"
                else ""
            )

            full[
                "raw_top1_label"
            ] = (
                sample_pred[
                    "top1_label"
                ]
                .astype(str)
                .values
            )

            full[
                "elapsed_seconds"
            ] = pd.to_numeric(
                sample_pred[
                    "elapsed_seconds"
                ],
                errors="coerce",
            ).values

            # Safe-to-expose target:
            # Positive only when the source scenario is a real known sign AND
            # the frozen Transformer's raw top-1 class is actually correct.
            full[
                "safe_accept_target"
            ] = (
                (
                    scenario
                    == "sign"
                )
                & (
                    full[
                        "raw_top1_label"
                    ]
                    == sign_label
                )
            ).astype(
                int
            )

            # Fixed one-hot raw predicted class for class-aware variants.
            for label in LABELS:
                full[
                    f"raw_class__{label}"
                ] = (
                    full[
                        "raw_top1_label"
                    ]
                    == label
                ).astype(
                    float
                )

            row_frames.append(
                full
            )

            sample_records.append(
                {
                    "sample_uid":
                        sample_uid,

                    "session":
                        session_dir.name,

                    "scenario":
                        scenario,

                    "sign_label":
                        sign_label
                        if scenario
                        == "sign"
                        else "",

                    "prediction_rows":
                        len(
                            full
                        ),

                    "safe_accept_rows":
                        int(
                            full[
                                "safe_accept_target"
                            ].sum()
                        ),

                    "reject_rows":
                        int(
                            (
                                1
                                - full[
                                    "safe_accept_target"
                                ]
                            ).sum()
                        ),
                }
            )

    expected_tuple = (
        counts[
            "sign"
        ],
        counts[
            "idle"
        ],
        counts[
            "unknown"
        ],
        counts[
            "no_person"
        ],
    )

    if expected_tuple != (
        100,
        20,
        25,
        12,
    ):
        fail(
            "CAL-DEV sample inventory mismatch: "
            f"{expected_tuple}"
        )

    data = pd.concat(
        row_frames,
        ignore_index=True,
    )

    if (
        data.isna().any().any()
    ):
        missing_cols = [
            column
            for column in data.columns
            if data[
                column
            ].isna().any()
        ]

        fail(
            "NaN detected in assembled gate data: "
            + ", ".join(
                missing_cols
            )
        )

    return (
        data,
        sample_records,
    )


# =============================================================================
# Models
# =============================================================================

BASE_FEATURES = [
    "top1_probability",
    "top2_probability",
    "top3_probability",
    "decision_margin",
    "top1_top3_gap",
    "top3_probability_sum",
    "top3_residual_probability",
    "probability_entropy_4bin",
    "rolling_pose_motion",
    "rolling_hand_motion",
    "rolling_total_motion",
    "rolling_any_hand_percent",
    "rolling_both_hands_percent",
    "same_label_run",
    "same_label_run_capped10",
    "persistence_3",
    "persistence_5",
    "persistence_7",
    "switch_rate_5",
    "switch_rate_7",
    "confidence_mean_3",
    "confidence_mean_5",
    "confidence_std_5",
    "margin_mean_3",
    "margin_mean_5",
    "motion_mean_3",
    "motion_mean_5",
    "hand_coverage_mean_3",
]

CLASS_FEATURES = [
    f"raw_class__{label}"
    for label in LABELS
]


def build_model_specs():
    return {
        "logistic_diag": {
            "features":
                BASE_FEATURES,

            "model":
                Pipeline(
                    [
                        (
                            "scale",
                            StandardScaler(),
                        ),
                        (
                            "classifier",
                            LogisticRegression(
                                max_iter=5000,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ]
                ),
        },

        "logistic_classaware": {
            "features":
                BASE_FEATURES
                + CLASS_FEATURES,

            "model":
                Pipeline(
                    [
                        (
                            "scale",
                            StandardScaler(),
                        ),
                        (
                            "classifier",
                            LogisticRegression(
                                max_iter=5000,
                                class_weight="balanced",
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ]
                ),
        },

        "tree_diag": {
            "features":
                BASE_FEATURES,

            "model":
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=25,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
        },

        "tree_classaware": {
            "features":
                BASE_FEATURES
                + CLASS_FEATURES,

            "model":
                DecisionTreeClassifier(
                    max_depth=4,
                    min_samples_leaf=25,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
        },

        "rf_diag": {
            "features":
                BASE_FEATURES,

            "model":
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=7,
                    min_samples_leaf=10,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
        },

        "rf_classaware": {
            "features":
                BASE_FEATURES
                + CLASS_FEATURES,

            "model":
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=7,
                    min_samples_leaf=10,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
        },
    }


# =============================================================================
# Grouped OOF comparison
# =============================================================================

def grouped_oof_predictions(
    data: pd.DataFrame,
    model_name: str,
    spec: dict,
    fold_assignments: dict,
):
    features = spec[
        "features"
    ]

    model_template = spec[
        "model"
    ]

    X = data[
        features
    ].to_numpy(
        dtype=float
    )

    y = data[
        "safe_accept_target"
    ].to_numpy(
        dtype=int
    )

    groups = data[
        "sample_uid"
    ].astype(str).to_numpy()

    oof_probability = np.full(
        len(
            data
        ),
        np.nan,
        dtype=float,
    )

    group_kfold = GroupKFold(
        n_splits=N_SPLITS
    )

    fold_rows = []

    for fold_number, (
        train_index,
        valid_index,
    ) in enumerate(
        group_kfold.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):
        train_groups = set(
            groups[
                train_index
            ]
        )

        valid_groups = set(
            groups[
                valid_index
            ]
        )

        if (
            train_groups
            & valid_groups
        ):
            fail(
                f"{model_name}: group leakage detected in fold {fold_number}"
            )

        for group in valid_groups:
            previous = fold_assignments.get(
                group
            )

            if (
                previous is not None
                and previous
                != fold_number
            ):
                fail(
                    f"Sample {group} assigned to multiple folds."
                )

            fold_assignments[
                group
            ] = fold_number

        model = clone(
            model_template
        )

        model.fit(
            X[
                train_index
            ],
            y[
                train_index
            ],
        )

        probability = model.predict_proba(
            X[
                valid_index
            ]
        )[
            :,
            1,
        ]

        oof_probability[
            valid_index
        ] = probability

        fold_rows.append(
            {
                "model":
                    model_name,

                "fold":
                    fold_number,

                "train_rows":
                    int(
                        len(
                            train_index
                        )
                    ),

                "valid_rows":
                    int(
                        len(
                            valid_index
                        )
                    ),

                "train_samples":
                    int(
                        len(
                            train_groups
                        )
                    ),

                "valid_samples":
                    int(
                        len(
                            valid_groups
                        )
                    ),

                "valid_positive_fraction":
                    float(
                        y[
                            valid_index
                        ].mean()
                    ),
            }
        )

    if np.isnan(
        oof_probability
    ).any():
        fail(
            f"{model_name}: missing OOF probabilities."
        )

    pred_05 = (
        oof_probability
        >= 0.50
    ).astype(
        int
    )

    metrics = {
        "model":
            model_name,

        "feature_mode":
            (
                "class_aware"
                if model_name.endswith(
                    "classaware"
                )
                else "diagnostic_only"
            ),

        "feature_count":
            len(
                features
            ),

        "rows":
            len(
                data
            ),

        "positive_fraction":
            float(
                y.mean()
            ),

        "roc_auc":
            float(
                roc_auc_score(
                    y,
                    oof_probability,
                )
            ),

        "pr_auc":
            float(
                average_precision_score(
                    y,
                    oof_probability,
                )
            ),

        "brier":
            float(
                brier_score_loss(
                    y,
                    oof_probability,
                )
            ),

        "balanced_accuracy_at_0_5":
            float(
                balanced_accuracy_score(
                    y,
                    pred_05,
                )
            ),

        "precision_at_0_5":
            float(
                precision_score(
                    y,
                    pred_05,
                    zero_division=0,
                )
            ),

        "recall_at_0_5":
            float(
                recall_score(
                    y,
                    pred_05,
                    zero_division=0,
                )
            ),

        "f1_at_0_5":
            float(
                f1_score(
                    y,
                    pred_05,
                    zero_division=0,
                )
            ),
    }

    return (
        oof_probability,
        metrics,
        fold_rows,
    )


# =============================================================================
# OOF serving simulation
# =============================================================================

def simulate_one_sample(
    sample_frame: pd.DataFrame,
    probability_column: str,
    threshold: float,
    stability_window: int,
    stability_ratio: float,
):
    history = deque(
        maxlen=stability_window
    )

    outputs = []

    for _, row in sample_frame.iterrows():
        probability = float(
            row[
                probability_column
            ]
        )

        raw_label = str(
            row[
                "raw_top1_label"
            ]
        )

        if probability < threshold:
            outputs.append(
                "REJECT"
            )

            history.clear()
            continue

        history.append(
            raw_label
        )

        if len(
            history
        ) < stability_window:
            outputs.append(
                "UNCERTAIN"
            )
            continue

        counts = Counter(
            history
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
            / stability_window
        )

        if (
            persistence
            >= stability_ratio
            and majority_label
            == raw_label
        ):
            outputs.append(
                raw_label
            )

        else:
            outputs.append(
                "UNCERTAIN"
            )

    return outputs


def evaluate_serving_policy(
    data: pd.DataFrame,
    probability_column: str,
    threshold: float,
    stability_window: int,
    stability_ratio: float,
):
    sign_samples = 0
    sign_success = 0
    sign_wrong = 0

    idle_samples = 0
    idle_false_accept = 0

    unknown_samples = 0
    unknown_false_accept = 0

    emitted_sign_rows = 0
    correct_emitted_rows = 0

    per_sign = defaultdict(
        lambda: {
            "samples": 0,
            "success": 0,
            "wrong": 0,
        }
    )

    grouped = data.groupby(
        "sample_uid",
        sort=False,
    )

    for sample_uid, sample_frame in grouped:
        sample_frame = sample_frame.sort_values(
            "elapsed_seconds"
        )

        scenario = str(
            sample_frame[
                "scenario"
            ].iloc[
                0
            ]
        )

        ground_truth = str(
            sample_frame[
                "ground_truth_sign"
            ].iloc[
                0
            ]
        )

        outputs = simulate_one_sample(
            sample_frame,
            probability_column,
            threshold,
            stability_window,
            stability_ratio,
        )

        sign_outputs = [
            item
            for item in outputs
            if item in LABELS
        ]

        if scenario == "sign":
            sign_samples += 1

            per_sign[
                ground_truth
            ][
                "samples"
            ] += 1

            correct_here = (
                ground_truth
                in sign_outputs
            )

            wrong_here = any(
                item
                != ground_truth
                for item in sign_outputs
            )

            if correct_here:
                sign_success += 1

                per_sign[
                    ground_truth
                ][
                    "success"
                ] += 1

            if wrong_here:
                sign_wrong += 1

                per_sign[
                    ground_truth
                ][
                    "wrong"
                ] += 1

            for item in sign_outputs:
                emitted_sign_rows += 1

                if (
                    item
                    == ground_truth
                ):
                    correct_emitted_rows += 1

        elif scenario == "idle":
            idle_samples += 1

            if sign_outputs:
                idle_false_accept += 1

        elif scenario == "unknown":
            unknown_samples += 1

            if sign_outputs:
                unknown_false_accept += 1

    sign_sample_success = (
        sign_success
        / sign_samples
        if sign_samples
        else 0.0
    )

    wrong_sign_sample_emission = (
        sign_wrong
        / sign_samples
        if sign_samples
        else 0.0
    )

    idle_rejection = (
        1.0
        - idle_false_accept
        / idle_samples
        if idle_samples
        else 0.0
    )

    unknown_rejection = (
        1.0
        - unknown_false_accept
        / unknown_samples
        if unknown_samples
        else 0.0
    )

    emitted_precision = (
        correct_emitted_rows
        / emitted_sign_rows
        if emitted_sign_rows
        else 0.0
    )

    per_sign_success = {
        label:
            (
                per_sign[
                    label
                ][
                    "success"
                ]
                / per_sign[
                    label
                ][
                    "samples"
                ]
                if per_sign[
                    label
                ][
                    "samples"
                ]
                else 0.0
            )
        for label in LABELS
    }

    macro_sign_success = float(
        np.mean(
            list(
                per_sign_success.values()
            )
        )
    )

    worst_sign_success = float(
        min(
            per_sign_success.values()
        )
    )

    # Conservative ranking score.
    score = (
        0.40
        * sign_sample_success
        + 0.22
        * idle_rejection
        + 0.22
        * unknown_rejection
        + 0.16
        * emitted_precision
        - 0.30
        * wrong_sign_sample_emission
    )

    meets_targets = (
        idle_rejection
        >= DIAGNOSTIC_TARGETS[
            "idle_rejection_min"
        ]
        and unknown_rejection
        >= DIAGNOSTIC_TARGETS[
            "unknown_rejection_min"
        ]
        and worst_sign_success
        >= DIAGNOSTIC_TARGETS[
            "worst_sign_sample_success_min"
        ]
        and wrong_sign_sample_emission
        <= DIAGNOSTIC_TARGETS[
            "wrong_sign_sample_emission_max"
        ]
    )

    return {
        "score":
            score,

        "sign_sample_success":
            sign_sample_success,

        "macro_sign_sample_success":
            macro_sign_success,

        "worst_sign_sample_success":
            worst_sign_success,

        "wrong_sign_sample_emission":
            wrong_sign_sample_emission,

        "idle_rejection":
            idle_rejection,

        "unknown_rejection":
            unknown_rejection,

        "emitted_sign_precision":
            emitted_precision,

        "meets_all_diagnostic_targets":
            bool(
                meets_targets
            ),

        "per_sign_success":
            per_sign_success,
    }


# =============================================================================
# Feature importance / coefficients
# =============================================================================

def fit_full_for_importance(
    data,
    model_name,
    spec,
):
    features = spec[
        "features"
    ]

    model = clone(
        spec[
            "model"
        ]
    )

    X = data[
        features
    ].to_numpy(
        dtype=float
    )

    y = data[
        "safe_accept_target"
    ].to_numpy(
        dtype=int
    )

    model.fit(
        X,
        y,
    )

    if isinstance(
        model,
        Pipeline,
    ):
        classifier = model[
            "classifier"
        ]

        values = np.abs(
            classifier.coef_[
                0
            ]
        )

        importance_type = (
            "absolute_standardized_logistic_coefficient"
        )

    else:
        values = model.feature_importances_

        importance_type = (
            "tree_feature_importance"
        )

    rows = [
        {
            "feature":
                feature,

            "importance":
                float(
                    value
                ),

            "importance_type":
                importance_type,
        }
        for feature, value in zip(
            features,
            values,
        )
    ]

    rows.sort(
        key=lambda row: row[
            "importance"
        ],
        reverse=True,
    )

    return rows


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 96)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5C.2 — SECOND-STAGE SERVING-GATE COMPARISON")
    print("=" * 96)
    print()

    audit_path, _ = (
        latest_pass_cal_dev_audit()
    )

    tradeoff_path, tradeoff = (
        latest_threshold_rejection_audit()
    )

    print(
        f"Verified CAL-DEV audit       : {audit_path}"
    )

    print(
        f"Threshold-only decision      : {tradeoff.get('decision')}"
    )

    print(
        "Dataset v1 TEST             : NOT READ"
    )

    print(
        "CAL-HOLDOUT                 : LOCKED / NOT READ"
    )

    print()

    data, sample_records = build_dataset()

    positive_rows = int(
        data[
            "safe_accept_target"
        ].sum()
    )

    negative_rows = int(
        len(
            data
        )
        - positive_rows
    )

    print(
        f"Gate prediction rows         : {len(data)}"
    )

    print(
        f"Safe-accept rows             : {positive_rows}"
    )

    print(
        f"Reject rows                  : {negative_rows}"
    )

    print(
        f"Grouped samples w/preds      : {data['sample_uid'].nunique()}"
    )

    print()

    output_dir = (
        OUTPUT_ROOT
        / f"gate_comparison_{datetime.now():%Y%m%d_%H%M%S}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    model_specs = (
        build_model_specs()
    )

    fold_assignments = {}

    model_metric_rows = []
    fold_rows_all = []

    oof_columns = []

    for model_name, spec in model_specs.items():
        print(
            f"Running grouped OOF: {model_name}"
        )

        (
            oof_probability,
            metrics,
            fold_rows,
        ) = grouped_oof_predictions(
            data,
            model_name,
            spec,
            fold_assignments,
        )

        probability_column = (
            f"oof_gate_probability__{model_name}"
        )

        data[
            probability_column
        ] = oof_probability

        oof_columns.append(
            probability_column
        )

        model_metric_rows.append(
            metrics
        )

        fold_rows_all.extend(
            fold_rows
        )

    # -------------------------------------------------------------------------
    # Save fold/sample assignment evidence
    # -------------------------------------------------------------------------
    sample_fold_rows = []

    for sample in sample_records:
        sample_uid = sample[
            "sample_uid"
        ]

        sample_fold_rows.append(
            {
                **sample,

                "cv_fold":
                    (
                        fold_assignments.get(
                            sample_uid,
                            ""
                        )
                        if sample[
                            "scenario"
                        ]
                        != "no_person"
                        else ""
                    ),
            }
        )

    write_csv(
        output_dir
        / "sample_group_fold_assignments.csv",
        sample_fold_rows,
    )

    write_csv(
        output_dir
        / "grouped_cv_model_metrics.csv",
        model_metric_rows,
    )

    write_csv(
        output_dir
        / "grouped_cv_fold_summary.csv",
        fold_rows_all,
    )

    # Compact OOF evidence table.
    oof_export_columns = [
        "sample_uid",
        "session",
        "scenario",
        "ground_truth_sign",
        "raw_top1_label",
        "elapsed_seconds",
        "safe_accept_target",
        *oof_columns,
    ]

    data[
        oof_export_columns
    ].to_csv(
        output_dir
        / "oof_gate_probabilities.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Search serving policies using OOF gate probabilities
    # -------------------------------------------------------------------------
    candidate_rows = []
    per_sign_by_candidate = {}

    candidate_id = 0

    for model_name in model_specs:
        probability_column = (
            f"oof_gate_probability__{model_name}"
        )

        for threshold in GATE_PROB_THRESHOLDS:
            for stability_window in STABILITY_WINDOWS:
                for stability_ratio in STABILITY_RATIOS:
                    candidate_id += 1

                    result = evaluate_serving_policy(
                        data,
                        probability_column,
                        threshold,
                        stability_window,
                        stability_ratio,
                    )

                    row = {
                        "candidate_id":
                            candidate_id,

                        "model":
                            model_name,

                        "gate_probability_threshold":
                            threshold,

                        "stability_window":
                            stability_window,

                        "stability_ratio":
                            stability_ratio,

                        **{
                            key:
                                value
                            for key, value in result.items()
                            if key
                            != "per_sign_success"
                        },
                    }

                    candidate_rows.append(
                        row
                    )

                    per_sign_by_candidate[
                        candidate_id
                    ] = result[
                        "per_sign_success"
                    ]

    ranked = sorted(
        candidate_rows,
        key=lambda row: (
            bool(
                row[
                    "meets_all_diagnostic_targets"
                ]
            ),
            row[
                "score"
            ],
            -row[
                "wrong_sign_sample_emission"
            ],
            row[
                "worst_sign_sample_success"
            ],
            row[
                "unknown_rejection"
            ],
            row[
                "idle_rejection"
            ],
        ),
        reverse=True,
    )

    for rank, row in enumerate(
        ranked,
        start=1,
    ):
        row[
            "rank"
        ] = rank

    feasible = [
        row
        for row in ranked
        if row[
            "meets_all_diagnostic_targets"
        ]
    ]

    if feasible:
        provisional = feasible[
            0
        ]

        provisional_status = (
            "PROVISIONAL_FEASIBLE_NOT_FROZEN"
        )

    else:
        provisional = ranked[
            0
        ]

        provisional_status = (
            "PROVISIONAL_BEST_AVAILABLE_NOT_FROZEN"
        )

    provisional_per_sign = (
        per_sign_by_candidate[
            provisional[
                "candidate_id"
            ]
        ]
    )

    write_csv(
        output_dir
        / "all_serving_gate_policy_candidates.csv",
        candidate_rows,
    )

    write_csv(
        output_dir
        / "top_50_serving_gate_candidates.csv",
        ranked[
            :50
        ],
    )

    if feasible:
        write_csv(
            output_dir
            / "feasible_serving_gate_candidates.csv",
            feasible,
        )

    per_sign_rows = [
        {
            "sign":
                label,

            "sample_success_fraction":
                float(
                    provisional_per_sign[
                        label
                    ]
                ),
        }
        for label in LABELS
    ]

    write_csv(
        output_dir
        / "provisional_gate_per_sign_success.csv",
        per_sign_rows,
    )

    # -------------------------------------------------------------------------
    # Interpret provisional selected gate model on all CAL-DEV
    # -------------------------------------------------------------------------
    selected_model_name = provisional[
        "model"
    ]

    importance_rows = (
        fit_full_for_importance(
            data,
            selected_model_name,
            model_specs[
                selected_model_name
            ],
        )
    )

    write_csv(
        output_dir
        / "provisional_gate_feature_importance.csv",
        importance_rows,
    )

    # -------------------------------------------------------------------------
    # Figures
    # -------------------------------------------------------------------------
    # 1. Grouped-CV ROC-AUC / PR-AUC.
    model_names = [
        row[
            "model"
        ]
        for row in model_metric_rows
    ]

    x = np.arange(
        len(
            model_names
        )
    )

    width = 0.36

    plt.figure(
        figsize=(
            12,
            6,
        )
    )

    plt.bar(
        x
        - width
        / 2,
        [
            row[
                "roc_auc"
            ]
            for row in model_metric_rows
        ],
        width=width,
        label="ROC-AUC",
    )

    plt.bar(
        x
        + width
        / 2,
        [
            row[
                "pr_auc"
            ]
            for row in model_metric_rows
        ],
        width=width,
        label="PR-AUC",
    )

    plt.ylim(
        0,
        1.0,
    )

    plt.xticks(
        x,
        model_names,
        rotation=35,
        ha="right",
    )

    plt.ylabel(
        "Grouped out-of-fold score"
    )

    plt.title(
        "Phase 5C.2 — Serving-Gate Model Comparison\n"
        "(Complete calibration samples kept within one fold)"
    )

    plt.legend()
    plt.tight_layout()

    model_metrics_png = (
        output_dir
        / "grouped_cv_gate_model_comparison.png"
    )

    plt.savefig(
        model_metrics_png,
        dpi=180,
    )

    plt.close()

    # 2. Policy tradeoff.
    plt.figure(
        figsize=(
            10,
            6,
        )
    )

    scatter = plt.scatter(
        [
            row[
                "sign_sample_success"
            ]
            for row in candidate_rows
        ],
        [
            row[
                "unknown_rejection"
            ]
            for row in candidate_rows
        ],
        c=[
            row[
                "wrong_sign_sample_emission"
            ]
            for row in candidate_rows
        ],
        s=24,
        alpha=0.6,
    )

    plt.colorbar(
        scatter,
        label="Wrong-sign sample emission",
    )

    plt.axhline(
        DIAGNOSTIC_TARGETS[
            "unknown_rejection_min"
        ],
        linestyle="--",
    )

    plt.xlabel(
        "Known-sign sample success"
    )

    plt.ylabel(
        "Unknown-gesture rejection"
    )

    plt.title(
        "Phase 5C.2 — OOF Serving-Gate Policy Trade-off"
    )

    plt.xlim(
        0,
        1.0,
    )

    plt.ylim(
        0,
        1.0,
    )

    plt.tight_layout()

    tradeoff_png = (
        output_dir
        / "serving_gate_policy_tradeoff.png"
    )

    plt.savefig(
        tradeoff_png,
        dpi=180,
    )

    plt.close()

    # 3. Provisional per-sign coverage.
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
                "sample_success_fraction"
            ]
            for row in per_sign_rows
        ],
    )

    plt.ylim(
        0,
        1.0,
    )

    plt.ylabel(
        "Fraction of 5 CAL-DEV samples with >=1 correct stable output"
    )

    plt.xlabel(
        "Sign"
    )

    plt.title(
        "Phase 5C.2 — Provisional Second-Stage Gate by Sign\n"
        "(OOF CAL-DEV only; not frozen; not holdout performance)"
    )

    plt.xticks(
        rotation=55,
        ha="right",
    )

    plt.tight_layout()

    per_sign_png = (
        output_dir
        / "provisional_gate_per_sign_success.png"
    )

    plt.savefig(
        per_sign_png,
        dpi=180,
    )

    plt.close()

    # 4. Feature importance.
    top_importance = importance_rows[
        :20
    ]

    plt.figure(
        figsize=(
            10,
            7,
        )
    )

    plt.barh(
        [
            row[
                "feature"
            ]
            for row in reversed(
                top_importance
            )
        ],
        [
            row[
                "importance"
            ]
            for row in reversed(
                top_importance
            )
        ],
    )

    plt.xlabel(
        "Importance"
    )

    plt.title(
        f"Phase 5C.2 — Provisional Gate Feature Importance\n"
        f"{selected_model_name}"
    )

    plt.tight_layout()

    importance_png = (
        output_dir
        / "provisional_gate_feature_importance.png"
    )

    plt.savefig(
        importance_png,
        dpi=180,
    )

    plt.close()

    # -------------------------------------------------------------------------
    # Summary JSON
    # -------------------------------------------------------------------------
    provisional_json = {
        "status":
            provisional_status,

        "selected_from":
            (
                "Grouped out-of-fold CAL-DEV predictions only"
            ),

        "candidate":
            provisional,

        "per_sign_sample_success":
            provisional_per_sign,

        "warning":
            (
                "NOT FROZEN. CAL-HOLDOUT remains locked. "
                "Phase 5C.3 must explicitly review and freeze a complete "
                "serving policy before holdout collection/access."
            ),
    }

    with (
        output_dir
        / "PROVISIONAL_SECOND_STAGE_GATE.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            provisional_json,
            file,
            indent=2,
            ensure_ascii=False,
        )

    summary = {
        "phase":
            "Phase 5C.2 Second-Stage Serving-Gate Comparison",

        "generated_utc":
            utc_now(),

        "verified_cal_dev_audit":
            str(
                audit_path
            ),

        "verified_threshold_only_rejection":
            str(
                tradeoff_path
            ),

        "leakage_control": {
            "split_unit":
                "complete_4_second_calibration_sample",

            "cv":
                f"GroupKFold({N_SPLITS})",

            "same_sample_across_train_and_validation":
                False,
        },

        "row_target": {
            "accept":
                (
                    "scenario=sign AND frozen Transformer raw top-1 "
                    "equals labelled sign"
                ),

            "reject":
                (
                    "wrong raw sign OR idle OR unknown gesture"
                ),
        },

        "rows": {
            "total":
                int(
                    len(
                        data
                    )
                ),

            "safe_accept":
                positive_rows,

            "reject":
                negative_rows,
        },

        "models_compared":
            list(
                model_specs.keys()
            ),

        "grouped_cv_metrics":
            {
                row[
                    "model"
                ]: row
                for row in model_metric_rows
            },

        "serving_policy_candidates":
            len(
                candidate_rows
            ),

        "candidates_meeting_all_diagnostic_targets":
            len(
                feasible
            ),

        "diagnostic_targets_not_frozen_requirements":
            DIAGNOSTIC_TARGETS,

        "provisional_gate":
            provisional_json,

        "dataset_v1_test_read":
            False,

        "cal_holdout_accessed":
            False,

        "model_v1_modified":
            False,

        "rules_frozen":
            False,

        "limitations": [
            (
                "The gate can reject unsafe raw Transformer outputs but cannot "
                "change an incorrect raw class into the correct vocabulary class."
            ),
            (
                "Performance reported here is grouped out-of-fold CAL-DEV "
                "development evidence, not CAL-HOLDOUT performance."
            ),
            (
                "No-person remains a separate pose-loss/reset rule because "
                "the collector intentionally generates no classifier rows while "
                "pose is absent."
            ),
        ],

        "next_stage":
            (
                "Phase 5C.3: review the OOF gate comparison and either freeze "
                "one complete serving policy or reject this gate family. "
                "CAL-HOLDOUT must remain locked until that explicit decision."
            ),

        "evidence_files": {
            "grouped_cv_model_metrics_csv":
                str(
                    output_dir
                    / "grouped_cv_model_metrics.csv"
                ),

            "sample_fold_assignments_csv":
                str(
                    output_dir
                    / "sample_group_fold_assignments.csv"
                ),

            "oof_probabilities_csv":
                str(
                    output_dir
                    / "oof_gate_probabilities.csv"
                ),

            "all_policy_candidates_csv":
                str(
                    output_dir
                    / "all_serving_gate_policy_candidates.csv"
                ),

            "top_50_candidates_csv":
                str(
                    output_dir
                    / "top_50_serving_gate_candidates.csv"
                ),

            "per_sign_success_csv":
                str(
                    output_dir
                    / "provisional_gate_per_sign_success.csv"
                ),

            "feature_importance_csv":
                str(
                    output_dir
                    / "provisional_gate_feature_importance.csv"
                ),

            "model_comparison_png":
                str(
                    model_metrics_png
                ),

            "policy_tradeoff_png":
                str(
                    tradeoff_png
                ),

            "per_sign_png":
                str(
                    per_sign_png
                ),

            "feature_importance_png":
                str(
                    importance_png
                ),
        },
    }

    with (
        output_dir
        / "PHASE_5C2_GATE_COMPARISON_SUMMARY.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 96)
    print("PHASE 5C.2 COMPARISON COMPLETE")
    print("=" * 96)

    for row in sorted(
        model_metric_rows,
        key=lambda item: item[
            "pr_auc"
        ],
        reverse=True,
    ):
        print(
            f"{row['model']:<24} "
            f"ROC-AUC={row['roc_auc']:.4f}  "
            f"PR-AUC={row['pr_auc']:.4f}  "
            f"F1@0.5={row['f1_at_0_5']:.4f}"
        )

    print()

    print(
        f"Serving policy candidates      : {len(candidate_rows)}"
    )

    print(
        f"Meeting all diagnostic targets : {len(feasible)}"
    )

    print(
        f"Provisional gate model         : {provisional['model']}"
    )

    print(
        f"Known-sign sample success      : "
        f"{provisional['sign_sample_success']:.2%}"
    )

    print(
        f"Worst-sign sample success      : "
        f"{provisional['worst_sign_sample_success']:.2%}"
    )

    print(
        f"Wrong-sign sample emission     : "
        f"{provisional['wrong_sign_sample_emission']:.2%}"
    )

    print(
        f"Idle rejection                 : "
        f"{provisional['idle_rejection']:.2%}"
    )

    print(
        f"Unknown rejection              : "
        f"{provisional['unknown_rejection']:.2%}"
    )

    print()

    print(
        f"GATE STATUS                    : {provisional_status}"
    )

    print(
        "Dataset v1 TEST               : NOT READ"
    )

    print(
        "CAL-HOLDOUT                   : NOT READ / LOCKED"
    )

    print(
        "Model v1 modified             : NO"
    )

    print(
        "Rules frozen                  : NO"
    )

    print()

    print(
        f"Evidence:\n{output_dir}"
    )

    print()

    print(
        "NEXT: review Phase 5C.2 evidence before any Phase 5C.3 freeze."
    )


if __name__ == "__main__":
    main()
