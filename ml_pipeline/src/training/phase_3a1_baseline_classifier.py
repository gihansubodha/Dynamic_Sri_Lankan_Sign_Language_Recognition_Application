from pathlib import Path
import argparse
import csv
import hashlib
import json
import pickle
import sys
from datetime import datetime, timezone

import numpy as np


# =============================================================================
# Sinhala Sign Language App
# PHASE 3A.1 - TEMPORAL-STATISTICS BASELINE CLASSIFIER
# =============================================================================
#
# Scientific purpose
# ------------------
# Establish a simple, reproducible baseline BEFORE recurrent/Transformer models.
#
# Input:
#   TRAIN      600 sequences, each [64, 258]
#   VALIDATION 200 sequences, each [64, 258]
#
# Baseline representation:
#   For each of the 258 features across 64 frames:
#       mean
#       standard deviation
#       first frame
#       last frame
#       mean absolute first difference
#
#   Total baseline vector = 258 * 5 = 1,290 features
#
# Why this is a useful baseline:
#   - It uses overall spatial/motion statistics.
#   - It does NOT explicitly model temporal order with a recurrent network.
#   - It gives LSTM/GRU/Transformer models a meaningful score to beat.
#
# Classifier:
#   StandardScaler + multinomial LogisticRegression
#
# Metrics:
#   Accuracy
#   Balanced accuracy
#   Macro precision / recall / F1
#   Weighted F1
#   Per-class metrics
#   Confusion matrix
#
# Safeguards:
#   - TRAIN and VALIDATION only.
#   - TEST is intentionally unavailable.
#   - No validation samples are used to fit the scaler or classifier.
#   - Label mapping is derived from TRAIN and checked against VALIDATION.
#   - Sequence files are read-only.
#
# Smoke-test mode:
#   --smoke-test
#   Uses up to 5 TRAIN and 2 VALIDATION sequences per class.
#   This checks the complete training/evaluation/save pipeline.
#   Smoke-test performance is NOT a project result.
# =============================================================================


SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]

DATASET_DIR = (
    CODES_DIR
    / "dataset_gathering"
    / "dataset"
)

TRAIN_ROOT = (
    DATASET_DIR
    / "04_sequences"
    / "train"
)

VALIDATION_ROOT = (
    DATASET_DIR
    / "04_sequences"
    / "validation"
)

MODEL_ROOT = (
    DATASET_DIR
    / "06_models"
    / "baseline"
)

EVAL_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "baseline"
)

METADATA_ROOT = (
    DATASET_DIR
    / "05_metadata"
)

EXPECTED_CLASSES = 20
EXPECTED_TRAIN_PER_CLASS = 30
EXPECTED_VALIDATION_PER_CLASS = 10
EXPECTED_TRAIN_TOTAL = 600
EXPECTED_VALIDATION_TOTAL = 200

TARGET_FRAMES = 64
FEATURE_WIDTH = 258
SUMMARY_BLOCKS = 5
BASELINE_FEATURE_WIDTH = (
    FEATURE_WIDTH
    * SUMMARY_BLOCKS
)

SMOKE_TRAIN_PER_CLASS = 5
SMOKE_VALIDATION_PER_CLASS = 2

RANDOM_STATE = 42


def utc_now_iso():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
    chunk_size=1024 * 1024,
):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(
                chunk_size
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def import_sklearn():
    try:
        import sklearn
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_recall_fscore_support,
        )
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return {
            "sklearn":
                sklearn,

            "LogisticRegression":
                LogisticRegression,

            "accuracy_score":
                accuracy_score,

            "balanced_accuracy_score":
                balanced_accuracy_score,

            "classification_report":
                classification_report,

            "confusion_matrix":
                confusion_matrix,

            "f1_score":
                f1_score,

            "precision_recall_fscore_support":
                precision_recall_fscore_support,

            "Pipeline":
                Pipeline,

            "StandardScaler":
                StandardScaler,
        }

    except ImportError as exc:
        raise SystemExit(
            "\nERROR: scikit-learn is not installed "
            "in the active environment.\n\n"
            "Activate .venv_ml and run:\n"
            "    python -m pip install scikit-learn\n\n"
            f"Original error: {exc}"
        )


def list_sequence_files(
    root: Path,
):
    items = []

    if not root.exists():
        raise SystemExit(
            "ERROR: sequence directory "
            "not found:\n"
            f"{root}"
        )

    for sign_dir in sorted(
        path
        for path in root.iterdir()
        if path.is_dir()
    ):
        files = sorted(
            sign_dir.glob("*.npz")
        )

        for path in files:
            items.append(
                (
                    sign_dir.name,
                    path,
                )
            )

    return items


def counts_by_class(items):
    counts = {}

    for sign, _ in items:
        counts[sign] = (
            counts.get(
                sign,
                0,
            )
            + 1
        )

    return counts


def select_per_class(
    items,
    limit,
):
    selected = []
    used = {}

    for sign, path in items:
        count = used.get(
            sign,
            0,
        )

        if count >= limit:
            continue

        selected.append(
            (
                sign,
                path,
            )
        )

        used[sign] = count + 1

    return selected


def validate_dataset_structure(
    train_items,
    validation_items,
):
    train_counts = counts_by_class(
        train_items
    )

    validation_counts = counts_by_class(
        validation_items
    )

    train_classes = set(
        train_counts
    )

    validation_classes = set(
        validation_counts
    )

    if (
        len(train_classes)
        != EXPECTED_CLASSES
    ):
        raise SystemExit(
            "ERROR: TRAIN class count "
            f"is {len(train_classes)}, "
            f"expected {EXPECTED_CLASSES}."
        )

    if (
        len(validation_classes)
        != EXPECTED_CLASSES
    ):
        raise SystemExit(
            "ERROR: VALIDATION class "
            f"count is "
            f"{len(validation_classes)}, "
            f"expected {EXPECTED_CLASSES}."
        )

    if (
        train_classes
        != validation_classes
    ):
        raise SystemExit(
            "ERROR: TRAIN and VALIDATION "
            "class sets differ."
        )

    bad_train = {
        sign: count
        for sign, count
        in train_counts.items()
        if count
        != EXPECTED_TRAIN_PER_CLASS
    }

    bad_validation = {
        sign: count
        for sign, count
        in validation_counts.items()
        if count
        != EXPECTED_VALIDATION_PER_CLASS
    }

    if bad_train:
        raise SystemExit(
            "ERROR: unexpected TRAIN "
            "sequence counts:\n"
            + json.dumps(
                bad_train,
                indent=2,
            )
        )

    if bad_validation:
        raise SystemExit(
            "ERROR: unexpected VALIDATION "
            "sequence counts:\n"
            + json.dumps(
                bad_validation,
                indent=2,
            )
        )

    if (
        len(train_items)
        != EXPECTED_TRAIN_TOTAL
    ):
        raise SystemExit(
            "ERROR: expected "
            f"{EXPECTED_TRAIN_TOTAL} "
            "TRAIN sequences, found "
            f"{len(train_items)}."
        )

    if (
        len(validation_items)
        != EXPECTED_VALIDATION_TOTAL
    ):
        raise SystemExit(
            "ERROR: expected "
            f"{EXPECTED_VALIDATION_TOTAL} "
            "VALIDATION sequences, found "
            f"{len(validation_items)}."
        )

    return (
        train_counts,
        validation_counts,
    )


def load_sequence(
    path: Path,
    expected_label: str,
):
    with np.load(
        path,
        allow_pickle=False,
    ) as data:

        required = {
            "features",
            "masks",
            "temporal_mask",
            "label",
            "target_frames",
            "feature_version",
        }

        missing = sorted(
            required
            - set(
                data.files
            )
        )

        if missing:
            raise RuntimeError(
                "Missing NPZ keys: "
                + ",".join(
                    missing
                )
            )

        features = (
            data[
                "features"
            ]
            .astype(
                np.float32,
                copy=True,
            )
        )

        masks = (
            data[
                "masks"
            ]
            .astype(
                np.uint8,
                copy=True,
            )
        )

        temporal_mask = (
            data[
                "temporal_mask"
            ]
            .astype(
                np.uint8,
                copy=True,
            )
        )

        label = str(
            data[
                "label"
            ]
        )

        target_frames = int(
            data[
                "target_frames"
            ]
        )

        feature_version = str(
            data[
                "feature_version"
            ]
        )

    if (
        features.shape
        != (
            TARGET_FRAMES,
            FEATURE_WIDTH,
        )
    ):
        raise RuntimeError(
            "Feature shape mismatch: "
            f"{features.shape}"
        )

    if (
        masks.shape
        != (
            TARGET_FRAMES,
            3,
        )
    ):
        raise RuntimeError(
            "Mask shape mismatch: "
            f"{masks.shape}"
        )

    if (
        temporal_mask.shape
        != (
            TARGET_FRAMES,
        )
    ):
        raise RuntimeError(
            "Temporal-mask shape mismatch"
        )

    if (
        target_frames
        != TARGET_FRAMES
    ):
        raise RuntimeError(
            "target_frames metadata "
            "mismatch"
        )

    if label != expected_label:
        raise RuntimeError(
            "Label mismatch: "
            f"{label} != "
            f"{expected_label}"
        )

    if (
        feature_version
        != "ssl_v1_body_centered_64x258"
    ):
        raise RuntimeError(
            "Unexpected feature version: "
            f"{feature_version}"
        )

    if not np.isfinite(
        features
    ).all():
        raise RuntimeError(
            "Features contain NaN/Inf"
        )

    if not np.all(
        temporal_mask == 1
    ):
        raise RuntimeError(
            "Unexpected temporal padding "
            "in current development data"
        )

    return features


def summarize_sequence(
    sequence: np.ndarray,
):
    """
    Convert [64,258] sequence to 1,290-dimensional
    non-recurrent summary representation.
    """

    mean = np.mean(
        sequence,
        axis=0,
    )

    std = np.std(
        sequence,
        axis=0,
    )

    first = sequence[
        0
    ]

    last = sequence[
        -1
    ]

    mean_abs_delta = np.mean(
        np.abs(
            np.diff(
                sequence,
                axis=0,
            )
        ),
        axis=0,
    )

    vector = np.concatenate(
        [
            mean,
            std,
            first,
            last,
            mean_abs_delta,
        ],
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    if (
        vector.shape
        != (
            BASELINE_FEATURE_WIDTH,
        )
    ):
        raise RuntimeError(
            "Baseline feature width "
            "mismatch: "
            f"{vector.shape}"
        )

    if not np.isfinite(
        vector
    ).all():
        raise RuntimeError(
            "Baseline vector contains "
            "NaN/Inf"
        )

    return vector


def build_matrix(
    items,
    label_to_index,
    split_name,
):
    x = []
    y = []
    metadata = []

    for number, (
        sign,
        path,
    ) in enumerate(
        items,
        start=1,
    ):

        try:
            sequence = load_sequence(
                path,
                sign,
            )

            vector = summarize_sequence(
                sequence
            )

            x.append(
                vector
            )

            y.append(
                label_to_index[
                    sign
                ]
            )

            metadata.append(
                {
                    "split":
                        split_name,
                    "sign":
                        sign,
                    "file":
                        path.name,
                    "relative_path":
                        path
                        .relative_to(
                            DATASET_DIR
                        )
                        .as_posix(),
                    "sha256":
                        sha256_file(
                            path
                        ),
                }
            )

        except Exception as exc:
            raise RuntimeError(
                f"{split_name} load failed "
                f"for {path}:\n"
                f"{type(exc).__name__}: "
                f"{exc}"
            ) from exc

        if (
            number % 50 == 0
            or number == len(items)
        ):
            print(
                f"{split_name} feature build: "
                f"{number}/{len(items)}"
            )

    return (
        np.stack(
            x,
            axis=0,
        ).astype(
            np.float32,
            copy=False,
        ),

        np.asarray(
            y,
            dtype=np.int64,
        ),

        metadata,
    )


def write_csv(
    path: Path,
    rows,
    fieldnames,
):
    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    field:
                        row.get(
                            field,
                            "",
                        )
                    for field
                    in fieldnames
                }
            )


def save_confusion_matrix_csv(
    path: Path,
    matrix,
    labels,
):
    fieldnames = [
        "actual\\predicted",
        *labels,
    ]

    rows = []

    for index, label in enumerate(
        labels
    ):
        row = {
            "actual\\predicted":
                label
        }

        for j, predicted_label in enumerate(
            labels
        ):
            row[
                predicted_label
            ] = int(
                matrix[
                    index,
                    j,
                ]
            )

        rows.append(
            row
        )

    write_csv(
        path,
        rows,
        fieldnames,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train/evaluate a simple "
            "temporal-statistics logistic "
            "regression baseline on audited "
            "TRAIN and VALIDATION sequences."
        )
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Run the complete pipeline on "
            "5 TRAIN + 2 VALIDATION sequences "
            "per class. Smoke performance is "
            "not a project result."
        ),
    )

    args = parser.parse_args()

    sk = import_sklearn()

    train_all = list_sequence_files(
        TRAIN_ROOT
    )

    validation_all = list_sequence_files(
        VALIDATION_ROOT
    )

    (
        train_counts,
        validation_counts,
    ) = validate_dataset_structure(
        train_all,
        validation_all,
    )

    labels = sorted(
        train_counts.keys()
    )

    label_to_index = {
        label: index
        for index, label
        in enumerate(
            labels
        )
    }

    index_to_label = {
        index: label
        for label, index
        in label_to_index.items()
    }

    if args.smoke_test:
        train_items = select_per_class(
            train_all,
            SMOKE_TRAIN_PER_CLASS,
        )

        validation_items = select_per_class(
            validation_all,
            SMOKE_VALIDATION_PER_CLASS,
        )

        run_mode = "smoke_test"

    else:
        train_items = train_all
        validation_items = validation_all
        run_mode = "full_baseline"

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_name = (
        "baseline_smoke"
        if args.smoke_test
        else "baseline_full"
    )

    model_dir = (
        MODEL_ROOT
        / run_name
        / stamp
    )

    eval_dir = (
        EVAL_ROOT
        / run_name
        / stamp
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    eval_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 84)
    print("SINHALA SIGN LANGUAGE APP")
    print(
        "PHASE 3A.1 - "
        "TEMPORAL-STATISTICS BASELINE"
    )
    print("=" * 84)
    print(
        f"Mode                    : "
        f"{run_mode}"
    )
    print(
        f"Classes                 : "
        f"{len(labels)}"
    )
    print(
        f"TRAIN selected          : "
        f"{len(train_items)}"
    )
    print(
        f"VALIDATION selected     : "
        f"{len(validation_items)}"
    )
    print(
        f"Input sequence shape    : "
        f"{TARGET_FRAMES}x{FEATURE_WIDTH}"
    )
    print(
        f"Baseline feature width  : "
        f"{BASELINE_FEATURE_WIDTH}"
    )
    print(
        "Classifier              : "
        "StandardScaler + "
        "LogisticRegression"
    )
    print(
        "TEST                    : "
        "LOCKED / NOT USED"
    )
    print()

    (
        x_train,
        y_train,
        train_metadata,
    ) = build_matrix(
        train_items,
        label_to_index,
        "TRAIN",
    )

    (
        x_validation,
        y_validation,
        validation_metadata,
    ) = build_matrix(
        validation_items,
        label_to_index,
        "VALIDATION",
    )

    print()
    print(
        f"X_train shape           : "
        f"{x_train.shape}"
    )
    print(
        f"X_validation shape      : "
        f"{x_validation.shape}"
    )

    pipeline = sk[
        "Pipeline"
    ](
        [
            (
                "scaler",
                sk[
                    "StandardScaler"
                ](),
            ),
            (
                "classifier",
                sk[
                    "LogisticRegression"
                ](
                    max_iter=5000,
                    solver="lbfgs",
                    C=1.0,
                    random_state=
                        RANDOM_STATE,
                ),
            ),
        ]
    )

    print()
    print("Training baseline...")

    pipeline.fit(
        x_train,
        y_train,
    )

    print("Training complete.")

    train_pred = pipeline.predict(
        x_train
    )

    validation_pred = pipeline.predict(
        x_validation
    )

    train_accuracy = sk[
        "accuracy_score"
    ](
        y_train,
        train_pred,
    )

    validation_accuracy = sk[
        "accuracy_score"
    ](
        y_validation,
        validation_pred,
    )

    validation_balanced_accuracy = sk[
        "balanced_accuracy_score"
    ](
        y_validation,
        validation_pred,
    )

    validation_macro_f1 = sk[
        "f1_score"
    ](
        y_validation,
        validation_pred,
        average="macro",
    )

    validation_weighted_f1 = sk[
        "f1_score"
    ](
        y_validation,
        validation_pred,
        average="weighted",
    )

    (
        macro_precision,
        macro_recall,
        _,
        _,
    ) = sk[
        "precision_recall_fscore_support"
    ](
        y_validation,
        validation_pred,
        average="macro",
        zero_division=0,
    )

    report_dict = sk[
        "classification_report"
    ](
        y_validation,
        validation_pred,
        labels=list(
            range(
                len(labels)
            )
        ),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    cm = sk[
        "confusion_matrix"
    ](
        y_validation,
        validation_pred,
        labels=list(
            range(
                len(labels)
            )
        ),
    )

    predictions_csv = (
        eval_dir
        / "validation_predictions.csv"
    )

    prediction_rows = []

    for meta, true_index, pred_index in zip(
        validation_metadata,
        y_validation,
        validation_pred,
    ):
        prediction_rows.append(
            {
                "file":
                    meta["file"],
                "actual":
                    index_to_label[
                        int(
                            true_index
                        )
                    ],
                "predicted":
                    index_to_label[
                        int(
                            pred_index
                        )
                    ],
                "correct":
                    bool(
                        true_index
                        == pred_index
                    ),
            }
        )

    write_csv(
        predictions_csv,
        prediction_rows,
        [
            "file",
            "actual",
            "predicted",
            "correct",
        ],
    )

    per_class_csv = (
        eval_dir
        / "per_class_metrics.csv"
    )

    per_class_rows = []

    for label in labels:
        metrics = report_dict[
            label
        ]

        per_class_rows.append(
            {
                "sign":
                    label,
                "precision":
                    round(
                        float(
                            metrics[
                                "precision"
                            ]
                        ),
                        6,
                    ),
                "recall":
                    round(
                        float(
                            metrics[
                                "recall"
                            ]
                        ),
                        6,
                    ),
                "f1":
                    round(
                        float(
                            metrics[
                                "f1-score"
                            ]
                        ),
                        6,
                    ),
                "support":
                    int(
                        metrics[
                            "support"
                        ]
                    ),
            }
        )

    write_csv(
        per_class_csv,
        per_class_rows,
        [
            "sign",
            "precision",
            "recall",
            "f1",
            "support",
        ],
    )

    cm_csv = (
        eval_dir
        / "confusion_matrix.csv"
    )

    save_confusion_matrix_csv(
        cm_csv,
        cm,
        labels,
    )

    label_map_json = (
        model_dir
        / "label_mapping.json"
    )

    with label_map_json.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "labels":
                    labels,
                "label_to_index":
                    label_to_index,
                "index_to_label":
                    {
                        str(key): value
                        for key, value
                        in index_to_label.items()
                    },
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    # Also create/update a stable dataset-level label-map artifact.
    stable_label_map = (
        METADATA_ROOT
        / "labels_v1.json"
    )

    with stable_label_map.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "dataset_version":
                    "Dataset v1",
                "class_count":
                    len(labels),
                "labels":
                    labels,
                "label_to_index":
                    label_to_index,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    model_path = (
        model_dir
        / "temporal_statistics_logreg.pkl"
    )

    with model_path.open(
        "wb"
    ) as file:
        pickle.dump(
            pipeline,
            file,
            protocol=
                pickle.HIGHEST_PROTOCOL,
        )

    model_hash = sha256_file(
        model_path
    )

    results_json = (
        eval_dir
        / "baseline_results.json"
    )

    results = {
        "phase":
            (
                "Phase 3A.1 "
                "Temporal-Statistics Baseline"
            ),

        "generated_utc":
            utc_now_iso(),

        "run_mode":
            run_mode,

        "smoke_test_result_is_not_final":
            bool(
                args.smoke_test
            ),

        "dataset": {
            "train_available":
                len(
                    train_all
                ),
            "validation_available":
                len(
                    validation_all
                ),
            "train_used":
                len(
                    train_items
                ),
            "validation_used":
                len(
                    validation_items
                ),
            "classes":
                len(
                    labels
                ),
            "labels":
                labels,
            "test_used":
                False,
        },

        "input_representation": {
            "sequence_shape":
                [
                    TARGET_FRAMES,
                    FEATURE_WIDTH,
                ],
            "feature_version":
                "ssl_v1_body_centered_64x258",
        },

        "baseline_feature_engineering": {
            "blocks":
                [
                    "temporal_mean",
                    "temporal_standard_deviation",
                    "first_frame",
                    "last_frame",
                    "mean_absolute_first_difference",
                ],
            "feature_width":
                BASELINE_FEATURE_WIDTH,
            "explicit_temporal_order_model":
                False,
        },

        "model": {
            "pipeline":
                (
                    "StandardScaler + "
                    "LogisticRegression"
                ),
            "solver":
                "lbfgs",
            "C":
                1.0,
            "max_iter":
                5000,
            "random_state":
                RANDOM_STATE,
            "sklearn_version":
                sk[
                    "sklearn"
                ].__version__,
            "model_file":
                str(
                    model_path
                ),
            "model_sha256":
                model_hash,
        },

        "metrics": {
            "train_accuracy":
                round(
                    float(
                        train_accuracy
                    ),
                    6,
                ),

            "validation_accuracy":
                round(
                    float(
                        validation_accuracy
                    ),
                    6,
                ),

            "validation_balanced_accuracy":
                round(
                    float(
                        validation_balanced_accuracy
                    ),
                    6,
                ),

            "validation_macro_precision":
                round(
                    float(
                        macro_precision
                    ),
                    6,
                ),

            "validation_macro_recall":
                round(
                    float(
                        macro_recall
                    ),
                    6,
                ),

            "validation_macro_f1":
                round(
                    float(
                        validation_macro_f1
                    ),
                    6,
                ),

            "validation_weighted_f1":
                round(
                    float(
                        validation_weighted_f1
                    ),
                    6,
                ),
        },

        "evidence_files": {
            "validation_predictions_csv":
                str(
                    predictions_csv
                ),
            "per_class_metrics_csv":
                str(
                    per_class_csv
                ),
            "confusion_matrix_csv":
                str(
                    cm_csv
                ),
            "label_mapping_json":
                str(
                    label_map_json
                ),
            "stable_labels_v1_json":
                str(
                    stable_label_map
                ),
        },

        "interpretation_rules": [
            (
                "Smoke-test metrics are only "
                "pipeline checks and must not "
                "be reported as model performance."
            ),
            (
                "Full baseline validation metrics "
                "are a reference for later "
                "temporal models."
            ),
            (
                "TEST remains untouched until "
                "final model selection is frozen."
            ),
        ],
    }

    with results_json.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 84)
    print("PHASE 3A.1 RESULTS")
    print("=" * 84)

    if args.smoke_test:
        print(
            "SMOKE TEST ONLY - "
            "DO NOT REPORT THESE METRICS "
            "AS MODEL PERFORMANCE"
        )
        print()

    print(
        f"TRAIN accuracy            : "
        f"{train_accuracy:.4f}"
    )
    print(
        f"VALIDATION accuracy       : "
        f"{validation_accuracy:.4f}"
    )
    print(
        f"VALIDATION balanced acc.  : "
        f"{validation_balanced_accuracy:.4f}"
    )
    print(
        f"VALIDATION macro F1       : "
        f"{validation_macro_f1:.4f}"
    )
    print(
        f"VALIDATION weighted F1    : "
        f"{validation_weighted_f1:.4f}"
    )
    print(
        f"VALIDATION macro precision: "
        f"{macro_precision:.4f}"
    )
    print(
        f"VALIDATION macro recall   : "
        f"{macro_recall:.4f}"
    )
    print()
    print(
        f"Model:\n"
        f"{model_path}"
    )
    print()
    print(
        f"Results JSON:\n"
        f"{results_json}"
    )
    print()
    print(
        f"Confusion matrix CSV:\n"
        f"{cm_csv}"
    )
    print()
    print(
        f"Per-class metrics CSV:\n"
        f"{per_class_csv}"
    )
    print()
    print(
        "TEST was not accessed."
    )


if __name__ == "__main__":
    main()
