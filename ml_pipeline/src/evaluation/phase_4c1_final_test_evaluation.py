from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 4C.1 — ONE FINAL Dataset v1 TEST Evaluation
# =============================================================================
#
# PURPOSE
# -------
# Perform the single formal hold-out evaluation after:
#   1. final Model v1 freeze,
#   2. frozen TEST landmark extraction,
#   3. independent TEST landmark audit,
#   4. frozen 64-frame TEST sequence preparation,
#   5. independent TEST sequence audit.
#
# This script evaluates TWO models in the SAME one-time TEST access:
#   A. FINAL selected Model v1: frozen Compact Transformer
#   B. Frozen full Logistic Regression baseline (pre-specified comparator)
#
# Why evaluate the baseline in the same run?
# ------------------------------------------
# The dissertation hypothesis compares the selected temporal model with the
# non-temporal statistical baseline. Running both now provides paired TEST
# predictions without reopening TEST later for another model-comparison pass.
#
# The script additionally performs:
#   - Accuracy / Balanced Accuracy
#   - Macro Precision / Recall / F1
#   - Weighted F1
#   - Per-class Precision / Recall / F1 / Support
#   - Confusion matrices
#   - Prediction confidence + margin
#   - Exact McNemar paired test: Transformer vs baseline
#   - Stratified paired bootstrap 95% CI for:
#       * Accuracy difference
#       * Macro-F1 difference
#
# POST-TEST RULE
# --------------
# TEST results are final evidence. Do NOT retrain, retune, change preprocessing,
# switch models, or alter Model v1 based on these results.
# =============================================================================

import csv
import hashlib
import json
import math
import pickle
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import matplotlib.pyplot as plt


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

SEQUENCE_TEST_DIR = (
    DATASET_DIR
    / "04_sequences"
    / "test"
)

SEQUENCE_PREPARATION_REPORT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "sequence_preparation"
    / "test"
)

SEQUENCE_AUDIT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "sequence_audit"
    / "test"
)

BASELINE_EVAL_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "baseline"
    / "baseline_full"
)

FINAL_EVAL_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "final_test"
    / "model_v1"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "7ee1e7cec70738aa20fc9af3b0b732f39875fe35cbc3679d7f85cc2e6b5f2f79"
)

EXPECTED_BASELINE_MODEL_SHA256 = (
    "213e24395df61816913e95762f62b2093d7020fe81dd7b09f502f5b61911225a"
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

LABEL_TO_INDEX = {
    label: index
    for index, label in enumerate(EXPECTED_LABELS)
}

EXPECTED_CLASSES = 20
EXPECTED_PER_CLASS = 10
EXPECTED_TOTAL = 200

TARGET_FRAMES = 64
FEATURE_WIDTH = 258
EXPECTED_FEATURE_VERSION = "ssl_v1_body_centered_64x258"

# Frozen selected Transformer configuration.
D_MODEL = 128
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 2
FFN_WIDTH = 256
INPUT_DROPOUT = 0.20
TRANSFORMER_DROPOUT = 0.20
CLASSIFIER_DROPOUT = 0.30

EXPECTED_PARAMETER_COUNT = 309_140
EXPECTED_SELECTED_EPOCH = 18

# Frozen validation evidence, used only for final reporting of the generalization
# gap. It is NOT used to change the model.
FROZEN_VALIDATION_METRICS = {
    "accuracy": 0.885,
    "macro_precision": 0.912697,
    "macro_recall": 0.885,
    "macro_f1": 0.876836,
}

# Baseline representation:
# [mean, std, first, last, mean absolute first-difference] over 64 frames.
BASELINE_FEATURE_WIDTH = FEATURE_WIDTH * 5

BATCH_SIZE = 32
RANDOM_SEED = 42
BOOTSTRAP_REPETITIONS = 5000


# =============================================================================
# Utilities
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
        "\nFINAL TEST EVALUATION ABORTED\n"
        "=============================\n"
        + message
        + "\n\n"
        "No TEST result should be interpreted unless this script reaches "
        "'FINAL TEST EVALUATION COMPLETE'."
    )


def latest_file(root: Path, filename: str):
    candidates = sorted(
        root.glob(f"*/{filename}"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not candidates:
        return None

    return candidates[0]


def read_csv(path: Path):
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows, fieldnames):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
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
                    for field in fieldnames
                }
            )


def metrics_from_predictions(y_true, y_pred):
    return {
        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "macro_precision":
            float(
                precision_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "macro_recall":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "weighted_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                )
            ),
    }


def summarize_sequence(sequence):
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

    if vector.shape != (
        BASELINE_FEATURE_WIDTH,
    ):
        fail(
            "Baseline summary width mismatch: "
            f"{vector.shape}"
        )

    return vector


def exact_mcnemar_pvalue(b, c):
    """
    Two-sided exact McNemar p-value using the conditional Binomial(n, 0.5)
    distribution, where:
      b = baseline wrong, Transformer right
      c = baseline right, Transformer wrong
    """
    discordant = int(
        b + c
    )

    if discordant == 0:
        return 1.0

    k = int(
        min(
            b,
            c,
        )
    )

    cumulative = sum(
        math.comb(
            discordant,
            i,
        )
        for i in range(
            0,
            k + 1,
        )
    ) / (
        2 ** discordant
    )

    return float(
        min(
            1.0,
            2.0 * cumulative,
        )
    )


def percentile_interval(values, alpha=0.05):
    lower = float(
        np.quantile(
            values,
            alpha / 2.0,
        )
    )

    upper = float(
        np.quantile(
            values,
            1.0 - alpha / 2.0,
        )
    )

    return [
        lower,
        upper,
    ]


def stratified_paired_bootstrap(
    y_true,
    baseline_pred,
    transformer_pred,
    repetitions=BOOTSTRAP_REPETITIONS,
    seed=RANDOM_SEED,
):
    """
    Paired bootstrap preserving the original 10/class TEST structure.
    Within each sign class, sample its TEST observations with replacement.
    """
    rng = np.random.default_rng(
        seed
    )

    class_indices = [
        np.flatnonzero(
            y_true == class_index
        )
        for class_index in range(
            EXPECTED_CLASSES
        )
    ]

    for class_index, indices in enumerate(
        class_indices
    ):
        if len(indices) != EXPECTED_PER_CLASS:
            fail(
                "Bootstrap requires 10 TEST observations per class. "
                f"Class {class_index} has {len(indices)}."
            )

    accuracy_differences = np.empty(
        repetitions,
        dtype=np.float64,
    )

    macro_f1_differences = np.empty(
        repetitions,
        dtype=np.float64,
    )

    for repetition in range(
        repetitions
    ):
        sampled = np.concatenate(
            [
                rng.choice(
                    indices,
                    size=len(indices),
                    replace=True,
                )
                for indices in class_indices
            ]
        )

        sampled_true = y_true[
            sampled
        ]

        sampled_baseline = baseline_pred[
            sampled
        ]

        sampled_transformer = transformer_pred[
            sampled
        ]

        baseline_accuracy = accuracy_score(
            sampled_true,
            sampled_baseline,
        )

        transformer_accuracy = accuracy_score(
            sampled_true,
            sampled_transformer,
        )

        baseline_f1 = f1_score(
            sampled_true,
            sampled_baseline,
            labels=list(
                range(
                    EXPECTED_CLASSES
                )
            ),
            average="macro",
            zero_division=0,
        )

        transformer_f1 = f1_score(
            sampled_true,
            sampled_transformer,
            labels=list(
                range(
                    EXPECTED_CLASSES
                )
            ),
            average="macro",
            zero_division=0,
        )

        accuracy_differences[
            repetition
        ] = (
            transformer_accuracy
            - baseline_accuracy
        )

        macro_f1_differences[
            repetition
        ] = (
            transformer_f1
            - baseline_f1
        )

    return {
        "repetitions":
            int(
                repetitions
            ),

        "seed":
            int(
                seed
            ),

        "method":
            (
                "paired stratified bootstrap; "
                "resampling with replacement within each of 20 sign classes"
            ),

        "accuracy_difference_transformer_minus_baseline": {
            "bootstrap_mean":
                float(
                    np.mean(
                        accuracy_differences
                    )
                ),

            "ci_95_percentile":
                percentile_interval(
                    accuracy_differences
                ),
        },

        "macro_f1_difference_transformer_minus_baseline": {
            "bootstrap_mean":
                float(
                    np.mean(
                        macro_f1_differences
                    )
                ),

            "ci_95_percentile":
                percentile_interval(
                    macro_f1_differences
                ),
        },
    }


# =============================================================================
# Data / model definitions
# =============================================================================

class TestSequenceDataset(
    Dataset
):
    def __init__(
        self,
        x,
        y,
    ):
        self.x = torch.from_numpy(
            x
        )

        self.y = torch.from_numpy(
            y
        )

    def __len__(
        self,
    ):
        return len(
            self.y
        )

    def __getitem__(
        self,
        index,
    ):
        return (
            self.x[
                index
            ],
            self.y[
                index
            ],
        )


class CompactTransformerClassifier(
    nn.Module
):
    """
    Exact architecture of the frozen Phase 3D.1 selected Transformer.
    """
    def __init__(
        self,
        input_width,
        num_classes,
    ):
        super().__init__()

        self.input_projection = nn.Sequential(
            nn.Linear(
                input_width,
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
                num_classes,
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
                :x.shape[1],
                :,
            ]
        )

        x = self.encoder(
            x
        )

        pooled = torch.mean(
            x,
            dim=1,
        )

        return self.classifier(
            pooled
        )


# =============================================================================
# Pre-evaluation gates
# =============================================================================

def verify_final_freeze():
    if not FINAL_FREEZE_MANIFEST.exists():
        fail(
            "Final Model v1 manifest is missing:\n"
            f"{FINAL_FREEZE_MANIFEST}"
        )

    if not FINAL_CHECKPOINT.exists():
        fail(
            "Final frozen Transformer checkpoint is missing:\n"
            f"{FINAL_CHECKPOINT}"
        )

    with FINAL_FREEZE_MANIFEST.open(
        "r",
        encoding="utf-8",
    ) as file:
        freeze = json.load(
            file
        )

    if freeze.get(
        "freeze_status"
    ) != "FROZEN":
        fail(
            "Final model manifest does not report FROZEN."
        )

    selected = freeze.get(
        "selected_model",
        {},
    )

    if selected.get(
        "labels"
    ) != EXPECTED_LABELS:
        fail(
            "Frozen label order mismatch."
        )

    if selected.get(
        "input_shape"
    ) != [
        TARGET_FRAMES,
        FEATURE_WIDTH,
    ]:
        fail(
            "Frozen input shape mismatch."
        )

    if selected.get(
        "feature_version"
    ) != EXPECTED_FEATURE_VERSION:
        fail(
            "Frozen feature version mismatch."
        )

    if int(
        selected.get(
            "selected_epoch",
            -1,
        )
    ) != EXPECTED_SELECTED_EPOCH:
        fail(
            "Frozen selected epoch mismatch."
        )

    actual_checkpoint_hash = sha256_file(
        FINAL_CHECKPOINT
    )

    if (
        actual_checkpoint_hash
        != EXPECTED_CHECKPOINT_SHA256
    ):
        fail(
            "Frozen Transformer checkpoint SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_CHECKPOINT_SHA256}\n"
            f"Actual:   {actual_checkpoint_hash}"
        )

    if (
        selected.get(
            "checkpoint_sha256"
        )
        != EXPECTED_CHECKPOINT_SHA256
    ):
        fail(
            "Freeze manifest checkpoint SHA-256 mismatch."
        )

    return freeze


def verify_sequence_audit():
    summaries = sorted(
        SEQUENCE_AUDIT_DIR.glob(
            "test_sequence_audit_summary_*.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not summaries:
        fail(
            "No independent TEST sequence-audit summary found."
        )

    summary_path = summaries[0]

    with summary_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        audit = json.load(
            file
        )

    if audit.get(
        "final_audit_status"
    ) != "PASS":
        fail(
            "Independent TEST sequence audit did not PASS."
        )

    if audit.get(
        "critical_failures"
    ):
        fail(
            "Independent TEST sequence audit contains critical failures."
        )

    observed = audit.get(
        "observed",
        {},
    )

    required_200 = [
        "manifest_rows",
        "independent_integrity_pass",
        "exact_frozen_source_indices_pass",
        "sampled_source_masks_match_pass",
        "sampled_source_timestamps_match_pass",
        "shoulder_scale_source_match_pass",
    ]

    bad = {
        key:
            observed.get(
                key
            )
        for key in required_200
        if int(
            observed.get(
                key,
                -1,
            )
        ) != EXPECTED_TOTAL
    }

    if bad:
        fail(
            "Independent TEST sequence audit gate mismatch:\n"
            + json.dumps(
                bad,
                indent=2,
            )
        )

    if int(
        observed.get(
            "independent_integrity_fail",
            -1,
        )
    ) != 0:
        fail(
            "Independent TEST sequence audit has failed rows."
        )

    if int(
        observed.get(
            "duplicate_output_hashes",
            -1,
        )
    ) != 0:
        fail(
            "Independent TEST sequence audit reports duplicate output hashes."
        )

    return summary_path, audit


def locate_sequence_manifest(
    audit,
):
    manifest_value = audit.get(
        "source_manifest"
    )

    if manifest_value:
        manifest_path = Path(
            manifest_value
        )

        if manifest_path.exists():
            return manifest_path

    candidates = sorted(
        SEQUENCE_PREPARATION_REPORT_DIR.glob(
            "test_sequence_manifest_*.csv"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not candidates:
        fail(
            "Could not locate TEST sequence manifest."
        )

    return candidates[0]


def load_test_sequences(
    manifest_path,
):
    rows = read_csv(
        manifest_path
    )

    if len(
        rows
    ) != EXPECTED_TOTAL:
        fail(
            f"Expected {EXPECTED_TOTAL} TEST manifest rows, "
            f"found {len(rows)}."
        )

    class_counts = Counter(
        row.get(
            "sign",
            "",
        )
        for row in rows
    )

    if (
        sorted(
            class_counts.keys()
        )
        != sorted(
            EXPECTED_LABELS
        )
    ):
        fail(
            "TEST manifest label set mismatch."
        )

    if any(
        count != EXPECTED_PER_CLASS
        for count in class_counts.values()
    ):
        fail(
            "TEST manifest is not balanced at 10 sequences/class."
        )

    x = []
    y = []
    metadata = []

    source_hashes = []
    output_hashes = []

    for index, row in enumerate(
        rows,
        start=1,
    ):
        if row.get(
            "status"
        ) != "PASS":
            fail(
                f"TEST manifest row {index} is not PASS."
            )

        sign = row.get(
            "sign",
            "",
        )

        relative_output = (
            row.get(
                "output_npz",
                "",
            )
            or ""
        ).replace(
            "\\",
            "/",
        )

        sequence_path = (
            DATASET_DIR
            / Path(
                relative_output
            )
        )

        if not sequence_path.exists():
            fail(
                "TEST sequence missing:\n"
                f"{sequence_path}"
            )

        actual_hash = sha256_file(
            sequence_path
        )

        expected_hash = row.get(
            "output_sha256",
            "",
        )

        if (
            actual_hash
            != expected_hash
        ):
            fail(
                "TEST sequence SHA-256 mismatch:\n"
                f"{sequence_path}\n"
                f"Expected: {expected_hash}\n"
                f"Actual:   {actual_hash}"
            )

        output_hashes.append(
            actual_hash
        )

        source_hash = row.get(
            "source_sha256",
            "",
        )

        source_hashes.append(
            source_hash
        )

        with np.load(
            sequence_path,
            allow_pickle=False,
        ) as data:

            features = (
                data[
                    "features"
                ]
                .astype(
                    np.float32,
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

            feature_version = str(
                data[
                    "feature_version"
                ]
            )

            target_frames = int(
                data[
                    "target_frames"
                ]
            )

        if features.shape != (
            TARGET_FRAMES,
            FEATURE_WIDTH,
        ):
            fail(
                f"{sequence_path.name}: feature shape mismatch "
                f"{features.shape}"
            )

        if temporal_mask.shape != (
            TARGET_FRAMES,
        ):
            fail(
                f"{sequence_path.name}: temporal mask shape mismatch"
            )

        if not np.all(
            temporal_mask == 1
        ):
            fail(
                f"{sequence_path.name}: unexpected temporal padding"
            )

        if not np.isfinite(
            features
        ).all():
            fail(
                f"{sequence_path.name}: NaN/Inf features"
            )

        if label != sign:
            fail(
                f"{sequence_path.name}: label metadata mismatch"
            )

        if (
            feature_version
            != EXPECTED_FEATURE_VERSION
        ):
            fail(
                f"{sequence_path.name}: feature-version mismatch"
            )

        if (
            target_frames
            != TARGET_FRAMES
        ):
            fail(
                f"{sequence_path.name}: target-frame mismatch"
            )

        x.append(
            features
        )

        y.append(
            LABEL_TO_INDEX[
                sign
            ]
        )

        metadata.append(
            {
                "row_number":
                    index,

                "sign":
                    sign,

                "label_index":
                    LABEL_TO_INDEX[
                        sign
                    ],

                "sequence_file":
                    sequence_path.name,

                "sequence_path":
                    str(
                        sequence_path
                    ),

                "sequence_sha256":
                    actual_hash,
            }
        )

    if (
        len(
            set(
                source_hashes
            )
        )
        != EXPECTED_TOTAL
    ):
        fail(
            "TEST source landmark hashes are not all unique."
        )

    if (
        len(
            set(
                output_hashes
            )
        )
        != EXPECTED_TOTAL
    ):
        fail(
            "TEST sequence hashes are not all unique."
        )

    return (
        np.stack(
            x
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


def load_frozen_transformer(
    device,
):
    checkpoint = torch.load(
        FINAL_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    required = {
        "phase",
        "feature_version",
        "target_frames",
        "feature_width",
        "labels",
        "label_to_index",
        "model_config",
        "state_dict",
        "best_epoch",
    }

    missing = sorted(
        required
        - set(
            checkpoint.keys()
        )
    )

    if missing:
        fail(
            "Frozen Transformer checkpoint missing keys:\n"
            + "\n".join(
                missing
            )
        )

    if (
        checkpoint[
            "feature_version"
        ]
        != EXPECTED_FEATURE_VERSION
    ):
        fail(
            "Checkpoint feature-version mismatch."
        )

    if int(
        checkpoint[
            "target_frames"
        ]
    ) != TARGET_FRAMES:
        fail(
            "Checkpoint target-frame mismatch."
        )

    if int(
        checkpoint[
            "feature_width"
        ]
    ) != FEATURE_WIDTH:
        fail(
            "Checkpoint feature-width mismatch."
        )

    if checkpoint[
        "labels"
    ] != EXPECTED_LABELS:
        fail(
            "Checkpoint label order mismatch."
        )

    if int(
        checkpoint[
            "best_epoch"
        ]
    ) != EXPECTED_SELECTED_EPOCH:
        fail(
            "Checkpoint selected-epoch mismatch."
        )

    config = checkpoint[
        "model_config"
    ]

    expected_config = {
        "d_model":
            D_MODEL,

        "num_heads":
            NUM_HEADS,

        "num_encoder_layers":
            NUM_ENCODER_LAYERS,

        "ffn_width":
            FFN_WIDTH,

        "input_dropout":
            INPUT_DROPOUT,

        "transformer_dropout":
            TRANSFORMER_DROPOUT,

        "classifier_dropout":
            CLASSIFIER_DROPOUT,

        "positional_encoding":
            "learned",

        "temporal_pooling":
            "mean",

        "norm_first":
            True,
    }

    for key, expected in expected_config.items():
        actual = config.get(
            key
        )

        if isinstance(
            expected,
            float,
        ):
            if (
                actual is None
                or abs(
                    float(
                        actual
                    )
                    - expected
                )
                > 1e-12
            ):
                fail(
                    f"Checkpoint model_config mismatch for {key}: "
                    f"expected {expected}, found {actual}"
                )
        else:
            if actual != expected:
                fail(
                    f"Checkpoint model_config mismatch for {key}: "
                    f"expected {expected!r}, found {actual!r}"
                )

    model = CompactTransformerClassifier(
        input_width=FEATURE_WIDTH,
        num_classes=EXPECTED_CLASSES,
    ).to(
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
            "Reconstructed frozen Transformer parameter count mismatch: "
            f"{parameter_count}"
        )

    model.load_state_dict(
        checkpoint[
            "state_dict"
        ],
        strict=True,
    )

    model.eval()

    return model, checkpoint


def locate_and_load_baseline():
    result_files = sorted(
        BASELINE_EVAL_ROOT.glob(
            "*/baseline_results.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    baseline_result = None
    baseline_result_path = None

    for path in result_files:
        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            candidate = json.load(
                file
            )

        if candidate.get(
            "run_mode"
        ) == "full_baseline":
            baseline_result = candidate
            baseline_result_path = path
            break

    if baseline_result is None:
        fail(
            "Could not locate frozen full-baseline result JSON under:\n"
            f"{BASELINE_EVAL_ROOT}"
        )

    if bool(
        baseline_result
        .get(
            "dataset",
            {},
        )
        .get(
            "test_used"
        )
    ):
        fail(
            "Baseline result unexpectedly reports TEST was used."
        )

    baseline_model_path = Path(
        baseline_result[
            "model"
        ][
            "model_file"
        ]
    )

    if not baseline_model_path.exists():
        # Recover by searching the frozen baseline model directory if the stored
        # absolute path is stale.
        candidates = sorted(
            (
                DATASET_DIR
                / "06_models"
                / "baseline"
                / "baseline_full"
            ).glob(
                "*/temporal_statistics_logreg.pkl"
            ),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )

        if not candidates:
            fail(
                "Frozen full-baseline model file could not be located."
            )

        baseline_model_path = candidates[0]

    baseline_hash = sha256_file(
        baseline_model_path
    )

    recorded_hash = baseline_result[
        "model"
    ][
        "model_sha256"
    ]

    if (
        baseline_hash
        != recorded_hash
    ):
        fail(
            "Full-baseline model SHA-256 does not match its result JSON.\n"
            f"Recorded: {recorded_hash}\n"
            f"Actual:   {baseline_hash}"
        )

    if (
        baseline_hash
        != EXPECTED_BASELINE_MODEL_SHA256
    ):
        fail(
            "Full-baseline model SHA-256 does not match the frozen "
            "pre-TEST baseline evidence.\n"
            f"Expected: {EXPECTED_BASELINE_MODEL_SHA256}\n"
            f"Actual:   {baseline_hash}"
        )

    with baseline_model_path.open(
        "rb"
    ) as file:
        model = pickle.load(
            file
        )

    return (
        model,
        baseline_result,
        baseline_result_path,
        baseline_model_path,
        baseline_hash,
    )


# =============================================================================
# Prediction / evidence
# =============================================================================

def transformer_predict(
    model,
    x_test,
    y_test,
    device,
):
    dataset = TestSequenceDataset(
        x_test,
        y_test,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type
            == "cuda"
        ),
    )

    true_values = []
    predicted_values = []
    probability_rows = []

    if (
        device.type
        == "cuda"
    ):
        torch.cuda.synchronize()

    started = time.perf_counter()

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(
                device,
                non_blocking=True,
            )

            logits = model(
                x_batch
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            predictions = torch.argmax(
                probabilities,
                dim=1,
            )

            true_values.extend(
                y_batch.numpy().tolist()
            )

            predicted_values.extend(
                predictions
                .cpu()
                .numpy()
                .tolist()
            )

            probability_rows.extend(
                probabilities
                .cpu()
                .numpy()
                .tolist()
            )

    if (
        device.type
        == "cuda"
    ):
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - started

    return (
        np.asarray(
            true_values,
            dtype=np.int64,
        ),

        np.asarray(
            predicted_values,
            dtype=np.int64,
        ),

        np.asarray(
            probability_rows,
            dtype=np.float64,
        ),

        float(
            elapsed
        ),
    )


def save_model_evidence(
    output_dir,
    prefix,
    y_true,
    y_pred,
    metadata,
    probabilities=None,
):
    metrics = metrics_from_predictions(
        y_true,
        y_pred,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(
            range(
                EXPECTED_CLASSES
            )
        ),
        target_names=EXPECTED_LABELS,
        output_dict=True,
        zero_division=0,
    )

    per_class_rows = []

    for label in EXPECTED_LABELS:
        values = report[
            label
        ]

        per_class_rows.append(
            {
                "label":
                    label,

                "precision":
                    float(
                        values[
                            "precision"
                        ]
                    ),

                "recall":
                    float(
                        values[
                            "recall"
                        ]
                    ),

                "f1_score":
                    float(
                        values[
                            "f1-score"
                        ]
                    ),

                "support":
                    int(
                        values[
                            "support"
                        ]
                    ),
            }
        )

    write_csv(
        output_dir
        / f"{prefix}_per_class_metrics.csv",

        per_class_rows,

        [
            "label",
            "precision",
            "recall",
            "f1_score",
            "support",
        ],
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(
            range(
                EXPECTED_CLASSES
            )
        ),
    )

    with (
        output_dir
        / f"{prefix}_confusion_matrix.csv"
    ).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow(
            [
                "actual\\predicted",
                *EXPECTED_LABELS,
            ]
        )

        for label, row in zip(
            EXPECTED_LABELS,
            cm,
        ):
            writer.writerow(
                [
                    label,
                    *row.tolist(),
                ]
            )

    prediction_rows = []

    for index, meta in enumerate(
        metadata
    ):
        actual_index = int(
            y_true[
                index
            ]
        )

        predicted_index = int(
            y_pred[
                index
            ]
        )

        row = {
            "row_number":
                int(
                    meta[
                        "row_number"
                    ]
                ),

            "sequence_file":
                meta[
                    "sequence_file"
                ],

            "actual_label":
                EXPECTED_LABELS[
                    actual_index
                ],

            "predicted_label":
                EXPECTED_LABELS[
                    predicted_index
                ],

            "correct":
                int(
                    actual_index
                    == predicted_index
                ),

            "sequence_sha256":
                meta[
                    "sequence_sha256"
                ],
        }

        if probabilities is not None:
            probability_vector = probabilities[
                index
            ]

            sorted_indices = np.argsort(
                probability_vector
            )[::-1]

            confidence = float(
                probability_vector[
                    sorted_indices[
                        0
                    ]
                ]
            )

            second_confidence = float(
                probability_vector[
                    sorted_indices[
                        1
                    ]
                ]
            )

            row.update(
                {
                    "confidence":
                        confidence,

                    "second_best_label":
                        EXPECTED_LABELS[
                            int(
                                sorted_indices[
                                    1
                                ]
                            )
                        ],

                    "second_best_probability":
                        second_confidence,

                    "decision_margin":
                        confidence
                        - second_confidence,
                }
            )

        prediction_rows.append(
            row
        )

    prediction_fields = [
        "row_number",
        "sequence_file",
        "actual_label",
        "predicted_label",
        "correct",
    ]

    if probabilities is not None:
        prediction_fields += [
            "confidence",
            "second_best_label",
            "second_best_probability",
            "decision_margin",
        ]

    prediction_fields += [
        "sequence_sha256",
    ]

    write_csv(
        output_dir
        / f"{prefix}_predictions.csv",

        prediction_rows,

        prediction_fields,
    )

    if probabilities is not None:
        probability_rows = []

        for index, meta in enumerate(
            metadata
        ):
            probability_row = {
                "row_number":
                    int(
                        meta[
                            "row_number"
                        ]
                    ),

                "sequence_file":
                    meta[
                        "sequence_file"
                    ],

                "actual_label":
                    EXPECTED_LABELS[
                        int(
                            y_true[
                                index
                            ]
                        )
                    ],
            }

            for class_index, label in enumerate(
                EXPECTED_LABELS
            ):
                probability_row[
                    f"prob_{label}"
                ] = float(
                    probabilities[
                        index,
                        class_index,
                    ]
                )

            probability_rows.append(
                probability_row
            )

        write_csv(
            output_dir
            / f"{prefix}_probabilities.csv",

            probability_rows,

            [
                "row_number",
                "sequence_file",
                "actual_label",
                *[
                    f"prob_{label}"
                    for label in EXPECTED_LABELS
                ],
            ],
        )

    return (
        metrics,
        per_class_rows,
        cm,
        prediction_rows,
    )


def save_plots(
    output_dir,
    transformer_metrics,
    baseline_metrics,
    transformer_cm,
    transformer_per_class,
):
    # Overall metrics comparison.
    metric_names = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
    ]

    baseline_values = [
        baseline_metrics[
            "accuracy"
        ],
        baseline_metrics[
            "macro_precision"
        ],
        baseline_metrics[
            "macro_recall"
        ],
        baseline_metrics[
            "macro_f1"
        ],
    ]

    transformer_values = [
        transformer_metrics[
            "accuracy"
        ],
        transformer_metrics[
            "macro_precision"
        ],
        transformer_metrics[
            "macro_recall"
        ],
        transformer_metrics[
            "macro_f1"
        ],
    ]

    x = np.arange(
        len(
            metric_names
        )
    )

    width = 0.36

    plt.figure(
        figsize=(
            10,
            5.5,
        )
    )

    plt.bar(
        x - width / 2,
        baseline_values,
        width,
        label="Logistic baseline",
    )

    plt.bar(
        x + width / 2,
        transformer_values,
        width,
        label="Frozen Transformer",
    )

    plt.xticks(
        x,
        metric_names,
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.ylabel(
        "Score"
    )

    plt.title(
        "Final TEST Performance — Baseline vs Frozen Transformer"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "final_test_model_comparison.png",
        dpi=180,
    )

    plt.close()

    # Transformer confusion matrix.
    plt.figure(
        figsize=(
            11,
            9,
        )
    )

    image = plt.imshow(
        transformer_cm,
        aspect="auto",
    )

    plt.colorbar(
        image
    )

    plt.xticks(
        np.arange(
            EXPECTED_CLASSES
        ),
        EXPECTED_LABELS,
        rotation=90,
    )

    plt.yticks(
        np.arange(
            EXPECTED_CLASSES
        ),
        EXPECTED_LABELS,
    )

    plt.xlabel(
        "Predicted sign"
    )

    plt.ylabel(
        "Actual sign"
    )

    plt.title(
        "Frozen Transformer — Final TEST Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "transformer_final_test_confusion_matrix.png",
        dpi=180,
    )

    plt.close()

    # Per-class Transformer F1.
    labels = [
        row[
            "label"
        ]
        for row in transformer_per_class
    ]

    values = [
        row[
            "f1_score"
        ]
        for row in transformer_per_class
    ]

    plt.figure(
        figsize=(
            12,
            5.8,
        )
    )

    plt.bar(
        labels,
        values,
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.ylabel(
        "F1 score"
    )

    plt.xlabel(
        "Sign class"
    )

    plt.title(
        "Frozen Transformer — Per-Class F1 on Final TEST"
    )

    plt.xticks(
        rotation=55,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        output_dir
        / "transformer_final_test_per_class_f1.png",
        dpi=180,
    )

    plt.close()


# =============================================================================
# Main final evaluation
# =============================================================================

def main():
    print("=" * 96)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 4C.1 — ONE FINAL DATASET v1 TEST EVALUATION")
    print("=" * 96)
    print()
    print("WARNING:")
    print(
        "This is the formal one-time hold-out evaluation. "
        "Results must NOT be used to retune or replace Model v1."
    )
    print()

    random.seed(
        RANDOM_SEED
    )

    np.random.seed(
        RANDOM_SEED
    )

    torch.manual_seed(
        RANDOM_SEED
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            RANDOM_SEED
        )

        device = torch.device(
            "cuda"
        )

        device_description = (
            "CUDA - "
            + torch.cuda.get_device_name(
                0
            )
        )

    else:
        device = torch.device(
            "cpu"
        )

        device_description = "CPU"

    freeze = verify_final_freeze()

    (
        sequence_audit_path,
        sequence_audit,
    ) = verify_sequence_audit()

    manifest_path = locate_sequence_manifest(
        sequence_audit
    )

    (
        x_test,
        y_test,
        metadata,
    ) = load_test_sequences(
        manifest_path
    )

    (
        transformer,
        transformer_checkpoint,
    ) = load_frozen_transformer(
        device
    )

    (
        baseline_model,
        baseline_result,
        baseline_result_path,
        baseline_model_path,
        baseline_model_hash,
    ) = locate_and_load_baseline()

    print(
        "Final freeze             : VERIFIED"
    )
    print(
        "TEST sequence audit      : PASS"
    )
    print(
        "TEST sequences           : "
        f"{len(y_test)}"
    )
    print(
        "Classes                  : "
        f"{EXPECTED_CLASSES}"
    )
    print(
        "Input                    : "
        f"{TARGET_FRAMES}x{FEATURE_WIDTH}"
    )
    print(
        "Frozen Transformer SHA   : "
        f"{EXPECTED_CHECKPOINT_SHA256}"
    )
    print(
        "Frozen baseline SHA      : "
        f"{baseline_model_hash}"
    )
    print(
        "Device                   : "
        f"{device_description}"
    )
    print()

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_dir = (
        FINAL_EVAL_ROOT
        / stamp
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # -------------------------------------------------------------------------
    # Frozen Transformer — first and only TEST inference
    # -------------------------------------------------------------------------
    print(
        "Running frozen Transformer on final TEST..."
    )

    (
        transformer_true,
        transformer_pred,
        transformer_probabilities,
        transformer_inference_seconds,
    ) = transformer_predict(
        transformer,
        x_test,
        y_test,
        device,
    )

    if not np.array_equal(
        transformer_true,
        y_test,
    ):
        fail(
            "Transformer TEST-label order changed during DataLoader inference."
        )

    (
        transformer_metrics,
        transformer_per_class,
        transformer_cm,
        transformer_prediction_rows,
    ) = save_model_evidence(
        output_dir=output_dir,
        prefix="transformer_final_test",
        y_true=y_test,
        y_pred=transformer_pred,
        metadata=metadata,
        probabilities=transformer_probabilities,
    )

    # -------------------------------------------------------------------------
    # Frozen statistical baseline — same TEST observations in same final run
    # -------------------------------------------------------------------------
    print(
        "Running frozen Logistic baseline on the same final TEST..."
    )

    x_baseline = np.stack(
        [
            summarize_sequence(
                sequence
            )
            for sequence in x_test
        ],
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    if x_baseline.shape != (
        EXPECTED_TOTAL,
        BASELINE_FEATURE_WIDTH,
    ):
        fail(
            "Final baseline feature matrix has unexpected shape: "
            f"{x_baseline.shape}"
        )

    baseline_started = time.perf_counter()

    baseline_pred = baseline_model.predict(
        x_baseline
    ).astype(
        np.int64
    )

    baseline_inference_seconds = (
        time.perf_counter()
        - baseline_started
    )

    baseline_probabilities = None

    if hasattr(
        baseline_model,
        "predict_proba",
    ):
        baseline_probabilities = baseline_model.predict_proba(
            x_baseline
        )

        # Verify probability columns use the expected numeric class order.
        if hasattr(
            baseline_model,
            "classes_",
        ):
            classes = np.asarray(
                baseline_model.classes_
            )

            expected_classes = np.arange(
                EXPECTED_CLASSES
            )

            if not np.array_equal(
                classes,
                expected_classes,
            ):
                fail(
                    "Frozen baseline class order does not match labels_v1."
                )

    (
        baseline_metrics,
        baseline_per_class,
        baseline_cm,
        baseline_prediction_rows,
    ) = save_model_evidence(
        output_dir=output_dir,
        prefix="baseline_final_test",
        y_true=y_test,
        y_pred=baseline_pred,
        metadata=metadata,
        probabilities=baseline_probabilities,
    )

    # -------------------------------------------------------------------------
    # Paired statistical comparison
    # -------------------------------------------------------------------------
    transformer_correct = (
        transformer_pred
        == y_test
    )

    baseline_correct = (
        baseline_pred
        == y_test
    )

    both_correct = int(
        np.sum(
            transformer_correct
            & baseline_correct
        )
    )

    both_wrong = int(
        np.sum(
            ~transformer_correct
            & ~baseline_correct
        )
    )

    baseline_wrong_transformer_right = int(
        np.sum(
            transformer_correct
            & ~baseline_correct
        )
    )

    baseline_right_transformer_wrong = int(
        np.sum(
            ~transformer_correct
            & baseline_correct
        )
    )

    mcnemar_p = exact_mcnemar_pvalue(
        baseline_wrong_transformer_right,
        baseline_right_transformer_wrong,
    )

    bootstrap = stratified_paired_bootstrap(
        y_true=y_test,
        baseline_pred=baseline_pred,
        transformer_pred=transformer_pred,
    )

    comparison = {
        "transformer_minus_baseline": {
            "accuracy":
                transformer_metrics[
                    "accuracy"
                ]
                - baseline_metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                transformer_metrics[
                    "balanced_accuracy"
                ]
                - baseline_metrics[
                    "balanced_accuracy"
                ],

            "macro_precision":
                transformer_metrics[
                    "macro_precision"
                ]
                - baseline_metrics[
                    "macro_precision"
                ],

            "macro_recall":
                transformer_metrics[
                    "macro_recall"
                ]
                - baseline_metrics[
                    "macro_recall"
                ],

            "macro_f1":
                transformer_metrics[
                    "macro_f1"
                ]
                - baseline_metrics[
                    "macro_f1"
                ],
        },

        "mcnemar_exact": {
            "both_correct":
                both_correct,

            "both_wrong":
                both_wrong,

            "baseline_wrong_transformer_right":
                baseline_wrong_transformer_right,

            "baseline_right_transformer_wrong":
                baseline_right_transformer_wrong,

            "discordant_pairs":
                (
                    baseline_wrong_transformer_right
                    + baseline_right_transformer_wrong
                ),

            "two_sided_exact_p_value":
                mcnemar_p,

            "null_hypothesis":
                (
                    "The two classifiers have equal marginal probability "
                    "of a correct TEST classification."
                ),
        },

        "paired_bootstrap":
            bootstrap,
    }

    # -------------------------------------------------------------------------
    # Selected-model validation-to-TEST reporting gap
    # -------------------------------------------------------------------------
    validation_to_test = {
        "validation_metrics":
            FROZEN_VALIDATION_METRICS,

        "test_metrics": {
            "accuracy":
                transformer_metrics[
                    "accuracy"
                ],

            "macro_precision":
                transformer_metrics[
                    "macro_precision"
                ],

            "macro_recall":
                transformer_metrics[
                    "macro_recall"
                ],

            "macro_f1":
                transformer_metrics[
                    "macro_f1"
                ],
        },

        "test_minus_validation": {
            "accuracy":
                transformer_metrics[
                    "accuracy"
                ]
                - FROZEN_VALIDATION_METRICS[
                    "accuracy"
                ],

            "macro_precision":
                transformer_metrics[
                    "macro_precision"
                ]
                - FROZEN_VALIDATION_METRICS[
                    "macro_precision"
                ],

            "macro_recall":
                transformer_metrics[
                    "macro_recall"
                ]
                - FROZEN_VALIDATION_METRICS[
                    "macro_recall"
                ],

            "macro_f1":
                transformer_metrics[
                    "macro_f1"
                ]
                - FROZEN_VALIDATION_METRICS[
                    "macro_f1"
                ],
        },
    }

    # -------------------------------------------------------------------------
    # Confusion-pair summary
    # -------------------------------------------------------------------------
    confusion_rows = []

    for actual_index in range(
        EXPECTED_CLASSES
    ):
        for predicted_index in range(
            EXPECTED_CLASSES
        ):
            if (
                actual_index
                == predicted_index
            ):
                continue

            count = int(
                transformer_cm[
                    actual_index,
                    predicted_index,
                ]
            )

            if count > 0:
                confusion_rows.append(
                    {
                        "actual_label":
                            EXPECTED_LABELS[
                                actual_index
                            ],

                        "predicted_label":
                            EXPECTED_LABELS[
                                predicted_index
                            ],

                        "count":
                            count,
                    }
                )

    confusion_rows.sort(
        key=lambda row: (
            -row[
                "count"
            ],
            row[
                "actual_label"
            ],
            row[
                "predicted_label"
            ],
        )
    )

    write_csv(
        output_dir
        / "transformer_final_test_error_pairs.csv",

        confusion_rows,

        [
            "actual_label",
            "predicted_label",
            "count",
        ],
    )

    # -------------------------------------------------------------------------
    # Compact all-model metric table
    # -------------------------------------------------------------------------
    metric_table_rows = [
        {
            "model":
                "Frozen Logistic baseline",

            "accuracy":
                baseline_metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                baseline_metrics[
                    "balanced_accuracy"
                ],

            "macro_precision":
                baseline_metrics[
                    "macro_precision"
                ],

            "macro_recall":
                baseline_metrics[
                    "macro_recall"
                ],

            "macro_f1":
                baseline_metrics[
                    "macro_f1"
                ],

            "weighted_f1":
                baseline_metrics[
                    "weighted_f1"
                ],
        },

        {
            "model":
                "Frozen Compact Transformer Model v1",

            "accuracy":
                transformer_metrics[
                    "accuracy"
                ],

            "balanced_accuracy":
                transformer_metrics[
                    "balanced_accuracy"
                ],

            "macro_precision":
                transformer_metrics[
                    "macro_precision"
                ],

            "macro_recall":
                transformer_metrics[
                    "macro_recall"
                ],

            "macro_f1":
                transformer_metrics[
                    "macro_f1"
                ],

            "weighted_f1":
                transformer_metrics[
                    "weighted_f1"
                ],
        },
    ]

    write_csv(
        output_dir
        / "final_test_model_metrics.csv",

        metric_table_rows,

        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
        ],
    )

    # -------------------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------------------
    save_plots(
        output_dir=output_dir,
        transformer_metrics=transformer_metrics,
        baseline_metrics=baseline_metrics,
        transformer_cm=transformer_cm,
        transformer_per_class=transformer_per_class,
    )

    # -------------------------------------------------------------------------
    # Formal immutable-style result record
    # -------------------------------------------------------------------------
    results = {
        "phase":
            "Phase 4C.1 ONE FINAL Dataset v1 TEST Evaluation",

        "generated_utc":
            utc_now(),

        "evaluation_status":
            "COMPLETE_FINAL_HOLDOUT",

        "post_test_model_changes_allowed":
            False,

        "dataset": {
            "dataset_version":
                "Dataset v1",

            "split":
                "test",

            "test_sequences":
                EXPECTED_TOTAL,

            "classes":
                EXPECTED_CLASSES,

            "per_class":
                EXPECTED_PER_CLASS,

            "input_shape":
                [
                    TARGET_FRAMES,
                    FEATURE_WIDTH,
                ],

            "feature_version":
                EXPECTED_FEATURE_VERSION,
        },

        "pre_evaluation_gates": {
            "final_model_freeze_verified":
                True,

            "final_model_freeze_manifest":
                str(
                    FINAL_FREEZE_MANIFEST
                ),

            "independent_test_sequence_audit_pass":
                True,

            "independent_test_sequence_audit_summary":
                str(
                    sequence_audit_path
                ),

            "test_sequence_manifest":
                str(
                    manifest_path
                ),

            "test_sequences_hash_verified_before_inference":
                True,
        },

        "device": {
            "type":
                device.type,

            "description":
                device_description,

            "torch_version":
                torch.__version__,

            "torch_cuda_version":
                torch.version.cuda,
        },

        "selected_model": {
            "name":
                "Frozen Compact Transformer Model v1",

            "checkpoint":
                str(
                    FINAL_CHECKPOINT
                ),

            "checkpoint_sha256":
                EXPECTED_CHECKPOINT_SHA256,

            "selected_epoch":
                EXPECTED_SELECTED_EPOCH,

            "parameter_count":
                EXPECTED_PARAMETER_COUNT,

            "architecture": {
                "d_model":
                    D_MODEL,

                "num_heads":
                    NUM_HEADS,

                "num_encoder_layers":
                    NUM_ENCODER_LAYERS,

                "ffn_width":
                    FFN_WIDTH,

                "input_dropout":
                    INPUT_DROPOUT,

                "transformer_dropout":
                    TRANSFORMER_DROPOUT,

                "classifier_dropout":
                    CLASSIFIER_DROPOUT,

                "positional_encoding":
                    "learned",

                "temporal_pooling":
                    "mean",
            },

            "test_metrics":
                transformer_metrics,

            "offline_batched_inference_seconds":
                transformer_inference_seconds,

            "note":
                (
                    "Offline batched TEST inference time is not a real-time "
                    "deployment latency benchmark."
                ),
        },

        "baseline_comparator": {
            "name":
                "Frozen StandardScaler + LogisticRegression baseline",

            "result_json":
                str(
                    baseline_result_path
                ),

            "model_file":
                str(
                    baseline_model_path
                ),

            "model_sha256":
                baseline_model_hash,

            "feature_representation":
                (
                    "1290-dimensional temporal statistics: mean, std, first, "
                    "last, mean absolute first difference over 64x258 sequence"
                ),

            "test_metrics":
                baseline_metrics,

            "offline_inference_seconds":
                float(
                    baseline_inference_seconds
                ),
        },

        "paired_statistical_comparison":
            comparison,

        "selected_model_validation_to_test":
            validation_to_test,

        "hypothesis_evidence": {
            "primary_research_comparison":
                (
                    "Frozen Compact Transformer Model v1 versus frozen "
                    "non-temporal Logistic Regression baseline on the same "
                    "200 previously untouched TEST recordings."
                ),

            "h0":
                (
                    "Explicit temporal Transformer modelling does not improve "
                    "isolated Sinhala Sign Language classification performance "
                    "relative to the non-temporal statistical baseline."
                ),

            "h1":
                (
                    "Explicit temporal Transformer modelling improves isolated "
                    "Sinhala Sign Language classification performance relative "
                    "to the non-temporal statistical baseline."
                ),

            "decision_rule":
                (
                    "Interpret effect size using Accuracy/Macro-F1 differences "
                    "and paired uncertainty evidence. McNemar assesses paired "
                    "correct/incorrect outcome differences; the stratified paired "
                    "bootstrap supplies a 95% CI for Accuracy and Macro-F1 differences."
                ),
        },

        "limitations": [
            (
                "Dataset v1 contains one signer (S01); final TEST performance "
                "therefore estimates held-out recording performance for this "
                "single-signer dataset and is not evidence of unseen-signer "
                "generalization."
            ),
            (
                "The model is a closed-set 20-class classifier trained only on "
                "sign clips. NO-SIGN / idle / uncertain behaviour must be "
                "implemented and evaluated separately for live deployment."
            ),
            (
                "Missing-hand zeros can still indirectly encode tracking "
                "availability patterns even though presence masks are not "
                "concatenated into model features."
            ),
        ],

        "post_test_rule": (
            "Do not use these TEST results to retrain, retune, change "
            "preprocessing, switch architectures, or replace Model v1. "
            "Any future improvement must be versioned as a new experiment and "
            "evaluated on a new untouched hold-out set / Dataset v2."
        ),

        "evidence_files": {
            "final_test_model_metrics_csv":
                str(
                    output_dir
                    / "final_test_model_metrics.csv"
                ),

            "transformer_predictions_csv":
                str(
                    output_dir
                    / "transformer_final_test_predictions.csv"
                ),

            "transformer_probabilities_csv":
                str(
                    output_dir
                    / "transformer_final_test_probabilities.csv"
                ),

            "transformer_per_class_metrics_csv":
                str(
                    output_dir
                    / "transformer_final_test_per_class_metrics.csv"
                ),

            "transformer_confusion_matrix_csv":
                str(
                    output_dir
                    / "transformer_final_test_confusion_matrix.csv"
                ),

            "transformer_error_pairs_csv":
                str(
                    output_dir
                    / "transformer_final_test_error_pairs.csv"
                ),

            "baseline_predictions_csv":
                str(
                    output_dir
                    / "baseline_final_test_predictions.csv"
                ),

            "baseline_per_class_metrics_csv":
                str(
                    output_dir
                    / "baseline_final_test_per_class_metrics.csv"
                ),

            "baseline_confusion_matrix_csv":
                str(
                    output_dir
                    / "baseline_final_test_confusion_matrix.csv"
                ),

            "model_comparison_png":
                str(
                    output_dir
                    / "final_test_model_comparison.png"
                ),

            "transformer_confusion_matrix_png":
                str(
                    output_dir
                    / "transformer_final_test_confusion_matrix.png"
                ),

            "transformer_per_class_f1_png":
                str(
                    output_dir
                    / "transformer_final_test_per_class_f1.png"
                ),
        },
    }

    result_path = (
        output_dir
        / "FINAL_TEST_RESULTS.json"
    )

    with result_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    declaration = f"""SINHALA SIGN LANGUAGE APP
FINAL DATASET v1 HOLD-OUT TEST RESULT
============================================================

STATUS: COMPLETE — FINAL HOLD-OUT

Selected Model v1:
  Frozen Compact Transformer
  Epoch: {EXPECTED_SELECTED_EPOCH}
  Checkpoint SHA-256:
  {EXPECTED_CHECKPOINT_SHA256}

TEST:
  Sequences: {EXPECTED_TOTAL}
  Classes: {EXPECTED_CLASSES}
  Samples/class: {EXPECTED_PER_CLASS}

TRANSFORMER TEST PERFORMANCE
----------------------------
Accuracy:        {transformer_metrics['accuracy']:.6f}
Balanced Acc.:   {transformer_metrics['balanced_accuracy']:.6f}
Macro Precision: {transformer_metrics['macro_precision']:.6f}
Macro Recall:    {transformer_metrics['macro_recall']:.6f}
Macro F1:        {transformer_metrics['macro_f1']:.6f}
Weighted F1:     {transformer_metrics['weighted_f1']:.6f}

BASELINE TEST PERFORMANCE
-------------------------
Accuracy:        {baseline_metrics['accuracy']:.6f}
Balanced Acc.:   {baseline_metrics['balanced_accuracy']:.6f}
Macro Precision: {baseline_metrics['macro_precision']:.6f}
Macro Recall:    {baseline_metrics['macro_recall']:.6f}
Macro F1:        {baseline_metrics['macro_f1']:.6f}
Weighted F1:     {baseline_metrics['weighted_f1']:.6f}

TRANSFORMER - BASELINE
----------------------
Accuracy delta:  {comparison['transformer_minus_baseline']['accuracy']:.6f}
Macro F1 delta:  {comparison['transformer_minus_baseline']['macro_f1']:.6f}

McNemar exact two-sided p:
  {comparison['mcnemar_exact']['two_sided_exact_p_value']:.12g}

95% stratified paired bootstrap CI:
  Accuracy delta:
    {bootstrap['accuracy_difference_transformer_minus_baseline']['ci_95_percentile']}

  Macro F1 delta:
    {bootstrap['macro_f1_difference_transformer_minus_baseline']['ci_95_percentile']}

POST-TEST RULE
--------------
Do NOT retrain, retune, alter preprocessing, change architecture, or replace
Model v1 based on Dataset v1 TEST. Any future improvement requires a new,
separately versioned experiment and a new untouched hold-out evaluation.
"""

    (
        output_dir
        / "FINAL_TEST_RESULT_DECLARATION.txt"
    ).write_text(
        declaration,
        encoding="utf-8",
    )

    # Hash all final evidence files except the hash file itself.
    evidence_files = sorted(
        [
            path
            for path in output_dir.iterdir()
            if path.is_file()
            and path.name
            != "FINAL_TEST_EVIDENCE_SHA256.csv"
        ],
        key=lambda path: path.name.lower(),
    )

    hash_rows = [
        {
            "filename":
                path.name,

            "size_bytes":
                path.stat().st_size,

            "sha256":
                sha256_file(
                    path
                ),
        }
        for path in evidence_files
    ]

    write_csv(
        output_dir
        / "FINAL_TEST_EVIDENCE_SHA256.csv",

        hash_rows,

        [
            "filename",
            "size_bytes",
            "sha256",
        ],
    )

    # -------------------------------------------------------------------------
    # Final terminal output
    # -------------------------------------------------------------------------
    print()
    print("=" * 96)
    print("FINAL TEST EVALUATION COMPLETE")
    print("=" * 96)
    print()
    print("Frozen Transformer Model v1")
    print(
        f"  Accuracy        : "
        f"{transformer_metrics['accuracy']:.4%}"
    )
    print(
        f"  Macro Precision : "
        f"{transformer_metrics['macro_precision']:.4%}"
    )
    print(
        f"  Macro Recall    : "
        f"{transformer_metrics['macro_recall']:.4%}"
    )
    print(
        f"  Macro F1        : "
        f"{transformer_metrics['macro_f1']:.4%}"
    )
    print()
    print("Frozen Logistic baseline")
    print(
        f"  Accuracy        : "
        f"{baseline_metrics['accuracy']:.4%}"
    )
    print(
        f"  Macro Precision : "
        f"{baseline_metrics['macro_precision']:.4%}"
    )
    print(
        f"  Macro Recall    : "
        f"{baseline_metrics['macro_recall']:.4%}"
    )
    print(
        f"  Macro F1        : "
        f"{baseline_metrics['macro_f1']:.4%}"
    )
    print()
    print("Paired final comparison")
    print(
        "  Accuracy delta  : "
        f"{comparison['transformer_minus_baseline']['accuracy']:+.4%}"
    )
    print(
        "  Macro F1 delta  : "
        f"{comparison['transformer_minus_baseline']['macro_f1']:+.4%}"
    )
    print(
        "  McNemar p       : "
        f"{mcnemar_p:.12g}"
    )
    print()
    print(
        "TEST is now CONSUMED as the formal Dataset v1 hold-out."
    )
    print(
        "Do NOT use this result to tune or replace Model v1."
    )
    print()
    print(
        f"Final evidence directory:\n{output_dir}"
    )
    print()
    print(
        f"Primary result:\n{result_path}"
    )


if __name__ == "__main__":
    main()
