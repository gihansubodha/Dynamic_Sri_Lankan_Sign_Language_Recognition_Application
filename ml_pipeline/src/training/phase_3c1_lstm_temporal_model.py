from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np


# =============================================================================
# Sinhala Sign Language App
# PHASE 3C.1 - LSTM TEMPORAL MODEL
# =============================================================================
#
# Purpose
# -------
# Train the first true temporal neural-network model on the audited
# 64 x 258 TRAIN sequences and evaluate only on VALIDATION.
#
# Model
# -----
# 258 features/frame
#      ↓
# Linear projection 258 -> 128
# ReLU + Dropout
#      ↓
# 2-layer unidirectional LSTM
# hidden size = 128
#      ↓
# Mean temporal pooling over 64 LSTM outputs
#      ↓
# LayerNorm + Dropout
#      ↓
# 20-class classifier
#
# Why LSTM comparison?
# --------------------------
# - It explicitly models temporal order using separate input/forget/output gates.
# - It is evaluated under the same data split, feature representation, seed,
#   optimizer family, hidden width, layer count, pooling and stopping protocol
#   as the GRU for a controlled architecture comparison.
# - The goal is not to assume LSTM is better, but to test whether its extra
#   recurrent gating improves VALIDATION macro F1 enough to justify added cost.
#
# Important safeguards
# --------------------
# - TRAIN and VALIDATION only.
# - TEST is not referenced anywhere in this script.
# - Best checkpoint is selected by VALIDATION macro F1.
# - Early stopping limits overfitting.
# - GPU is used automatically when CUDA is available.
# - CPU fallback is supported.
# - Masks are NOT concatenated to the 258 input features.
# - Raw videos and prepared sequence NPZ files remain read-only.
#
# Smoke test
# ----------
# --smoke-test
#   Uses 5 TRAIN + 2 VALIDATION samples per class and a small epoch cap.
#   Smoke-test metrics are NOT project performance results.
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
    / "temporal"
    / "lstm"
)

EVAL_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "temporal"
    / "lstm"
)

BASELINE_EVAL_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "baseline"
    / "baseline_full"
)

GRU_EVAL_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "temporal"
    / "gru"
    / "gru_full"
)

TARGET_FRAMES = 64
FEATURE_WIDTH = 258
EXPECTED_CLASSES = 20

EXPECTED_TRAIN_TOTAL = 600
EXPECTED_VALIDATION_TOTAL = 200

EXPECTED_TRAIN_PER_CLASS = 30
EXPECTED_VALIDATION_PER_CLASS = 10

SMOKE_TRAIN_PER_CLASS = 5
SMOKE_VALIDATION_PER_CLASS = 2

RANDOM_SEED = 42

INPUT_PROJECTION = 128
HIDDEN_SIZE = 128
NUM_LSTM_LAYERS = 2

INPUT_DROPOUT = 0.20
LSTM_DROPOUT = 0.30
CLASSIFIER_DROPOUT = 0.40

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05

DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_EPOCHS = 80
DEFAULT_EARLY_STOPPING_PATIENCE = 12

SMOKE_MAX_EPOCHS = 6
SMOKE_EARLY_STOPPING_PATIENCE = 4

EXPECTED_FEATURE_VERSION = (
    "ssl_v1_body_centered_64x258"
)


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


def import_dependencies():
    try:
        import torch
        import torch.nn as nn

        from torch.utils.data import (
            DataLoader,
            Dataset,
        )

    except ImportError as exc:
        raise SystemExit(
            "\nERROR: PyTorch is not installed "
            "in the active .venv_ml environment.\n\n"
            "First check whether an NVIDIA GPU is available:\n"
            "    nvidia-smi\n\n"
            "Then install PyTorch using the official "
            "PyTorch installation command appropriate "
            "for your Windows/CUDA setup.\n\n"
            "After installation verify with:\n"
            "    python -c \"import torch; "
            "print(torch.__version__); "
            "print('CUDA:', torch.cuda.is_available()); "
            "print(torch.cuda.get_device_name(0) "
            "if torch.cuda.is_available() else 'CPU')\"\n\n"
            f"Original error: {exc}"
        )

    try:
        import sklearn

        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_recall_fscore_support,
        )

    except ImportError as exc:
        raise SystemExit(
            "\nERROR: scikit-learn is required.\n"
            "Install it with:\n"
            "    python -m pip install scikit-learn\n\n"
            f"Original error: {exc}"
        )

    return {
        "torch":
            torch,

        "nn":
            nn,

        "Dataset":
            Dataset,

        "DataLoader":
            DataLoader,

        "sklearn":
            sklearn,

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
    }


def seed_everything(
    torch,
    seed=RANDOM_SEED,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )

    # Reproducible CUDA behaviour.
    if hasattr(
        torch.backends,
        "cudnn",
    ):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def list_sequence_files(
    root: Path,
):
    if not root.exists():
        raise SystemExit(
            "ERROR: sequence directory "
            "not found:\n"
            f"{root}"
        )

    items = []

    for sign_dir in sorted(
        path
        for path in root.iterdir()
        if path.is_dir()
    ):
        for path in sorted(
            sign_dir.glob("*.npz")
        ):
            items.append(
                (
                    sign_dir.name,
                    path,
                )
            )

    return items


def class_counts(
    items,
):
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


def validate_split_structure(
    train_items,
    validation_items,
):
    train_counts = class_counts(
        train_items
    )

    validation_counts = class_counts(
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
            "ERROR: expected "
            f"{EXPECTED_CLASSES} TRAIN classes, "
            f"found {len(train_classes)}."
        )

    if (
        len(validation_classes)
        != EXPECTED_CLASSES
    ):
        raise SystemExit(
            "ERROR: expected "
            f"{EXPECTED_CLASSES} VALIDATION classes, "
            f"found {len(validation_classes)}."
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
            "ERROR: unexpected TRAIN class counts:\n"
            + json.dumps(
                bad_train,
                indent=2,
            )
        )

    if bad_validation:
        raise SystemExit(
            "ERROR: unexpected VALIDATION class counts:\n"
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
            f"{EXPECTED_TRAIN_TOTAL} TRAIN sequences, "
            f"found {len(train_items)}."
        )

    if (
        len(validation_items)
        != EXPECTED_VALIDATION_TOTAL
    ):
        raise SystemExit(
            "ERROR: expected "
            f"{EXPECTED_VALIDATION_TOTAL} "
            "VALIDATION sequences, "
            f"found {len(validation_items)}."
        )

    return (
        train_counts,
        validation_counts,
    )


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
            "Sequence feature shape mismatch: "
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
            "Sequence mask shape mismatch: "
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
            "target_frames metadata mismatch"
        )

    if (
        feature_version
        != EXPECTED_FEATURE_VERSION
    ):
        raise RuntimeError(
            "Unexpected feature version: "
            f"{feature_version}"
        )

    if label != expected_label:
        raise RuntimeError(
            "Label mismatch: "
            f"{label} != "
            f"{expected_label}"
        )

    if not np.isfinite(
        features
    ).all():
        raise RuntimeError(
            "Sequence contains NaN/Inf"
        )

    if not np.all(
        temporal_mask == 1
    ):
        raise RuntimeError(
            "Unexpected temporal padding "
            "in current TRAIN/VALIDATION data"
        )

    return features


def preload_items(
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
        sequence = load_sequence(
            path,
            sign,
        )

        x.append(
            sequence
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

        if (
            number % 50 == 0
            or number == len(items)
        ):
            print(
                f"{split_name} preload: "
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

    for i, actual_label in enumerate(
        labels
    ):
        row = {
            "actual\\predicted":
                actual_label
        }

        for j, predicted_label in enumerate(
            labels
        ):
            row[
                predicted_label
            ] = int(
                matrix[
                    i,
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


def latest_baseline_results():
    if not BASELINE_EVAL_ROOT.exists():
        return None

    files = sorted(
        BASELINE_EVAL_ROOT.glob(
            "*/baseline_results.json"
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not files:
        return None

    try:
        with files[0].open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(
                file
            )

        return {
            "path":
                str(
                    files[0]
                ),
            "metrics":
                data.get(
                    "metrics",
                    {},
                ),
        }

    except Exception:
        return None



def latest_gru_results():
    if not GRU_EVAL_ROOT.exists():
        return None

    files = sorted(
        GRU_EVAL_ROOT.glob(
            "*/gru_results.json"
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not files:
        return None

    try:
        with files[0].open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(
                file
            )

        return {
            "path":
                str(
                    files[0]
                ),
            "metrics":
                data.get(
                    "metrics",
                    {},
                ),
        }

    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train the first LSTM temporal "
            "classifier using audited "
            "TRAIN/VALIDATION sequences only."
        )
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Use 5 TRAIN + 2 VALIDATION "
            "samples per class and a short "
            "epoch cap. Performance is not "
            "a final project result."
        ),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=(
            "Override maximum epochs."
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "Mini-batch size. "
            f"Default={DEFAULT_BATCH_SIZE}."
        ),
    )

    args = parser.parse_args()

    dep = import_dependencies()

    torch = dep[
        "torch"
    ]

    nn = dep[
        "nn"
    ]

    Dataset = dep[
        "Dataset"
    ]

    DataLoader = dep[
        "DataLoader"
    ]

    seed_everything(
        torch,
        RANDOM_SEED,
    )

    if torch.cuda.is_available():
        device = torch.device(
            "cuda"
        )

        gpu_name = torch.cuda.get_device_name(
            0
        )

        device_description = (
            f"CUDA - {gpu_name}"
        )

        pin_memory = True

    else:
        device = torch.device(
            "cpu"
        )

        gpu_name = None
        device_description = "CPU"
        pin_memory = False

    train_all = list_sequence_files(
        TRAIN_ROOT
    )

    validation_all = list_sequence_files(
        VALIDATION_ROOT
    )

    (
        train_counts,
        validation_counts,
    ) = validate_split_structure(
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

        max_epochs = (
            args.epochs
            if args.epochs is not None
            else SMOKE_MAX_EPOCHS
        )

        patience = (
            SMOKE_EARLY_STOPPING_PATIENCE
        )

        run_mode = "smoke_test"

    else:
        train_items = train_all
        validation_items = validation_all

        max_epochs = (
            args.epochs
            if args.epochs is not None
            else DEFAULT_MAX_EPOCHS
        )

        patience = (
            DEFAULT_EARLY_STOPPING_PATIENCE
        )

        run_mode = "full"

    print("=" * 86)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 3C.1 - LSTM TEMPORAL MODEL")
    print("=" * 86)
    print(
        f"Mode                    : "
        f"{run_mode}"
    )
    print(
        f"Device                  : "
        f"{device_description}"
    )
    print(
        f"PyTorch                 : "
        f"{torch.__version__}"
    )
    print(
        f"CUDA available          : "
        f"{torch.cuda.is_available()}"
    )

    if torch.cuda.is_available():
        print(
            f"CUDA runtime            : "
            f"{torch.version.cuda}"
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
        f"Classes                 : "
        f"{len(labels)}"
    )
    print(
        f"Input shape             : "
        f"{TARGET_FRAMES}x{FEATURE_WIDTH}"
    )
    print(
        f"Max epochs              : "
        f"{max_epochs}"
    )
    print(
        f"Early-stop patience     : "
        f"{patience}"
    )
    print(
        f"Batch size              : "
        f"{args.batch_size}"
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
    ) = preload_items(
        train_items,
        label_to_index,
        "TRAIN",
    )

    (
        x_validation,
        y_validation,
        validation_metadata,
    ) = preload_items(
        validation_items,
        label_to_index,
        "VALIDATION",
    )

    class SequenceDataset(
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

    train_dataset = SequenceDataset(
        x_train,
        y_train,
    )

    validation_dataset = SequenceDataset(
        x_validation,
        y_validation,
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(
        RANDOM_SEED
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        generator=train_generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    class LSTMClassifier(
        nn.Module
    ):
        def __init__(
            self,
            input_width,
            projection_width,
            hidden_size,
            num_layers,
            num_classes,
        ):
            super().__init__()

            self.input_projection = nn.Sequential(
                nn.Linear(
                    input_width,
                    projection_width,
                ),
                nn.ReLU(),
                nn.Dropout(
                    INPUT_DROPOUT
                ),
            )

            self.lstm = nn.LSTM(
                input_size=
                    projection_width,
                hidden_size=
                    hidden_size,
                num_layers=
                    num_layers,
                batch_first=True,
                dropout=(
                    LSTM_DROPOUT
                    if num_layers > 1
                    else 0.0
                ),
                bidirectional=False,
            )

            self.classifier = nn.Sequential(
                nn.LayerNorm(
                    hidden_size
                ),
                nn.Dropout(
                    CLASSIFIER_DROPOUT
                ),
                nn.Linear(
                    hidden_size,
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

            outputs, _ = self.lstm(
                x
            )

            pooled = torch.mean(
                outputs,
                dim=1,
            )

            logits = self.classifier(
                pooled
            )

            return logits

    model = LSTMClassifier(
        input_width=
            FEATURE_WIDTH,
        projection_width=
            INPUT_PROJECTION,
        hidden_size=
            HIDDEN_SIZE,
        num_layers=
            NUM_LSTM_LAYERS,
        num_classes=
            len(
                labels
            ),
    ).to(
        device
    )

    parameter_count = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"Model parameters        : "
        f"{parameter_count:,}"
    )
    print()

    loss_function = nn.CrossEntropyLoss(
        label_smoothing=
            LABEL_SMOOTHING
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=
            WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_name = (
        "lstm_smoke"
        if args.smoke_test
        else "lstm_full"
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

    best_checkpoint_path = (
        model_dir
        / "best_lstm_checkpoint.pt"
    )

    history_csv = (
        eval_dir
        / "training_history.csv"
    )

    history_json = (
        eval_dir
        / "training_history.json"
    )

    def predict_loader(
        loader,
    ):
        model.eval()

        true_values = []
        predicted_values = []

        total_loss = 0.0
        sample_count = 0

        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(
                    device,
                    non_blocking=True,
                )

                y_batch = y_batch.to(
                    device,
                    non_blocking=True,
                )

                logits = model(
                    x_batch
                )

                loss = loss_function(
                    logits,
                    y_batch,
                )

                batch_size = int(
                    y_batch.shape[0]
                )

                total_loss += (
                    float(
                        loss.item()
                    )
                    * batch_size
                )

                sample_count += batch_size

                predictions = torch.argmax(
                    logits,
                    dim=1,
                )

                true_values.extend(
                    y_batch
                    .detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )

                predicted_values.extend(
                    predictions
                    .detach()
                    .cpu()
                    .numpy()
                    .tolist()
                )

        average_loss = (
            total_loss
            / sample_count
            if sample_count
            else 0.0
        )

        return (
            np.asarray(
                true_values,
                dtype=np.int64,
            ),
            np.asarray(
                predicted_values,
                dtype=np.int64,
            ),
            average_loss,
        )

    history = []

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    training_start = time.time()

    for epoch in range(
        1,
        max_epochs + 1,
    ):
        epoch_start = time.time()

        model.train()

        train_loss_total = 0.0
        train_sample_count = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(
                device,
                non_blocking=True,
            )

            y_batch = y_batch.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                x_batch
            )

            loss = loss_function(
                logits,
                y_batch,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            batch_size = int(
                y_batch.shape[0]
            )

            train_loss_total += (
                float(
                    loss.item()
                )
                * batch_size
            )

            train_sample_count += (
                batch_size
            )

        (
            train_true,
            train_pred,
            train_eval_loss,
        ) = predict_loader(
            train_loader
        )

        (
            val_true,
            val_pred,
            val_loss,
        ) = predict_loader(
            validation_loader
        )

        train_accuracy = dep[
            "accuracy_score"
        ](
            train_true,
            train_pred,
        )

        train_macro_f1 = dep[
            "f1_score"
        ](
            train_true,
            train_pred,
            average="macro",
            zero_division=0,
        )

        val_accuracy = dep[
            "accuracy_score"
        ](
            val_true,
            val_pred,
        )

        val_balanced_accuracy = dep[
            "balanced_accuracy_score"
        ](
            val_true,
            val_pred,
        )

        val_macro_f1 = dep[
            "f1_score"
        ](
            val_true,
            val_pred,
            average="macro",
            zero_division=0,
        )

        scheduler.step(
            val_macro_f1
        )

        current_lr = float(
            optimizer.param_groups[
                0
            ][
                "lr"
            ]
        )

        epoch_seconds = (
            time.time()
            - epoch_start
        )

        history_row = {
            "epoch":
                epoch,

            "train_loss":
                round(
                    float(
                        train_eval_loss
                    ),
                    6,
                ),

            "train_accuracy":
                round(
                    float(
                        train_accuracy
                    ),
                    6,
                ),

            "train_macro_f1":
                round(
                    float(
                        train_macro_f1
                    ),
                    6,
                ),

            "validation_loss":
                round(
                    float(
                        val_loss
                    ),
                    6,
                ),

            "validation_accuracy":
                round(
                    float(
                        val_accuracy
                    ),
                    6,
                ),

            "validation_balanced_accuracy":
                round(
                    float(
                        val_balanced_accuracy
                    ),
                    6,
                ),

            "validation_macro_f1":
                round(
                    float(
                        val_macro_f1
                    ),
                    6,
                ),

            "learning_rate":
                current_lr,

            "epoch_seconds":
                round(
                    epoch_seconds,
                    3,
                ),
        }

        history.append(
            history_row
        )

        print(
            f"Epoch {epoch:03d}/"
            f"{max_epochs:03d} | "
            f"train loss="
            f"{train_eval_loss:.4f} | "
            f"train F1="
            f"{train_macro_f1:.4f} | "
            f"val loss="
            f"{val_loss:.4f} | "
            f"val acc="
            f"{val_accuracy:.4f} | "
            f"val F1="
            f"{val_macro_f1:.4f} | "
            f"lr="
            f"{current_lr:.2e}"
        )

        improved = (
            val_macro_f1
            > best_macro_f1
            + 1e-8
        )

        if improved:
            best_macro_f1 = float(
                val_macro_f1
            )

            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "phase":
                    (
                        "Phase 3C.1 "
                        "LSTM Temporal Model"
                    ),

                "feature_version":
                    EXPECTED_FEATURE_VERSION,

                "target_frames":
                    TARGET_FRAMES,

                "feature_width":
                    FEATURE_WIDTH,

                "labels":
                    labels,

                "label_to_index":
                    label_to_index,

                "model_config": {
                    "input_projection":
                        INPUT_PROJECTION,
                    "hidden_size":
                        HIDDEN_SIZE,
                    "num_lstm_layers":
                        NUM_LSTM_LAYERS,
                    "input_dropout":
                        INPUT_DROPOUT,
                    "lstm_dropout":
                        LSTM_DROPOUT,
                    "classifier_dropout":
                        CLASSIFIER_DROPOUT,
                    "bidirectional":
                        False,
                    "temporal_pooling":
                        "mean",
                },

                "state_dict":
                    model.state_dict(),

                "best_epoch":
                    best_epoch,

                "best_validation_macro_f1":
                    best_macro_f1,

                "random_seed":
                    RANDOM_SEED,
            }

            torch.save(
                checkpoint,
                best_checkpoint_path,
            )

        else:
            epochs_without_improvement += (
                1
            )

        if (
            epochs_without_improvement
            >= patience
        ):
            print(
                "Early stopping triggered "
                f"after {epoch} epochs."
            )
            break

    total_training_seconds = (
        time.time()
        - training_start
    )

    # -------------------------------------------------------------------------
    # Restore best checkpoint before final TRAIN/VALIDATION evaluation.
    # -------------------------------------------------------------------------
    checkpoint = torch.load(
        best_checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint[
            "state_dict"
        ]
    )

    (
        final_train_true,
        final_train_pred,
        final_train_loss,
    ) = predict_loader(
        train_loader
    )

    (
        final_val_true,
        final_val_pred,
        final_val_loss,
    ) = predict_loader(
        validation_loader
    )

    train_accuracy = dep[
        "accuracy_score"
    ](
        final_train_true,
        final_train_pred,
    )

    train_macro_f1 = dep[
        "f1_score"
    ](
        final_train_true,
        final_train_pred,
        average="macro",
        zero_division=0,
    )

    val_accuracy = dep[
        "accuracy_score"
    ](
        final_val_true,
        final_val_pred,
    )

    val_balanced_accuracy = dep[
        "balanced_accuracy_score"
    ](
        final_val_true,
        final_val_pred,
    )

    val_macro_f1 = dep[
        "f1_score"
    ](
        final_val_true,
        final_val_pred,
        average="macro",
        zero_division=0,
    )

    val_weighted_f1 = dep[
        "f1_score"
    ](
        final_val_true,
        final_val_pred,
        average="weighted",
        zero_division=0,
    )

    (
        val_macro_precision,
        val_macro_recall,
        _,
        _,
    ) = dep[
        "precision_recall_fscore_support"
    ](
        final_val_true,
        final_val_pred,
        average="macro",
        zero_division=0,
    )

    report = dep[
        "classification_report"
    ](
        final_val_true,
        final_val_pred,
        labels=list(
            range(
                len(labels)
            )
        ),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )

    confusion = dep[
        "confusion_matrix"
    ](
        final_val_true,
        final_val_pred,
        labels=list(
            range(
                len(labels)
            )
        ),
    )

    # -------------------------------------------------------------------------
    # Evidence files
    # -------------------------------------------------------------------------
    write_csv(
        history_csv,
        history,
        [
            "epoch",
            "train_loss",
            "train_accuracy",
            "train_macro_f1",
            "validation_loss",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_macro_f1",
            "learning_rate",
            "epoch_seconds",
        ],
    )

    with history_json.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            history,
            file,
            indent=2,
            ensure_ascii=False,
        )

    predictions_csv = (
        eval_dir
        / "validation_predictions.csv"
    )

    prediction_rows = []

    for meta, true_index, pred_index in zip(
        validation_metadata,
        final_val_true,
        final_val_pred,
    ):
        prediction_rows.append(
            {
                "file":
                    meta[
                        "file"
                    ],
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
        metrics = report[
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

    confusion_csv = (
        eval_dir
        / "confusion_matrix.csv"
    )

    save_confusion_matrix_csv(
        confusion_csv,
        confusion,
        labels,
    )

    checkpoint_hash = sha256_file(
        best_checkpoint_path
    )

    baseline_reference = (
        latest_baseline_results()
    )

    baseline_metrics = (
        baseline_reference[
            "metrics"
        ]
        if baseline_reference
        else {}
    )

    baseline_val_accuracy = (
        baseline_metrics.get(
            "validation_accuracy"
        )
    )

    baseline_macro_f1 = (
        baseline_metrics.get(
            "validation_macro_f1"
        )
    )

    if (
        baseline_val_accuracy
        is not None
    ):
        accuracy_gain = (
            float(
                val_accuracy
            )
            - float(
                baseline_val_accuracy
            )
        )
    else:
        accuracy_gain = None

    if (
        baseline_macro_f1
        is not None
    ):
        macro_f1_gain = (
            float(
                val_macro_f1
            )
            - float(
                baseline_macro_f1
            )
        )
    else:
        macro_f1_gain = None

    gru_reference = (
        latest_gru_results()
    )

    gru_metrics = (
        gru_reference[
            "metrics"
        ]
        if gru_reference
        else {}
    )

    gru_val_accuracy = (
        gru_metrics.get(
            "validation_accuracy"
        )
    )

    gru_macro_f1 = (
        gru_metrics.get(
            "validation_macro_f1"
        )
    )

    if (
        gru_val_accuracy
        is not None
    ):
        accuracy_vs_gru = (
            float(
                val_accuracy
            )
            - float(
                gru_val_accuracy
            )
        )
    else:
        accuracy_vs_gru = None

    if (
        gru_macro_f1
        is not None
    ):
        macro_f1_vs_gru = (
            float(
                val_macro_f1
            )
            - float(
                gru_macro_f1
            )
        )
    else:
        macro_f1_vs_gru = None

    # Do not compare a smoke-test subset against full-model results.
    # These differences are meaningful only for the full 600/200 run.
    comparison_valid = not args.smoke_test

    if not comparison_valid:
        accuracy_gain = None
        macro_f1_gain = None
        accuracy_vs_gru = None
        macro_f1_vs_gru = None

    results_path = (
        eval_dir
        / "lstm_results.json"
    )

    results = {
        "phase":
            (
                "Phase 3C.1 "
                "LSTM Temporal Model"
            ),

        "generated_utc":
            utc_now_iso(),

        "run_mode":
            run_mode,

        "smoke_test_result_is_not_final":
            bool(
                args.smoke_test
            ),

        "device": {
            "type":
                device.type,
            "description":
                device_description,
            "cuda_available":
                bool(
                    torch.cuda.is_available()
                ),
            "gpu_name":
                gpu_name,
            "torch_version":
                torch.__version__,
            "torch_cuda_version":
                torch.version.cuda,
        },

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
                len(labels),
            "labels":
                labels,
            "test_used":
                False,
        },

        "input": {
            "sequence_shape":
                [
                    TARGET_FRAMES,
                    FEATURE_WIDTH,
                ],
            "feature_version":
                EXPECTED_FEATURE_VERSION,
            "presence_masks_concatenated":
                False,
        },

        "model": {
            "architecture":
                (
                    "Linear projection + "
                    "2-layer unidirectional LSTM + "
                    "mean temporal pooling + "
                    "LayerNorm classifier"
                ),

            "input_projection":
                INPUT_PROJECTION,

            "hidden_size":
                HIDDEN_SIZE,

            "num_lstm_layers":
                NUM_LSTM_LAYERS,

            "bidirectional":
                False,

            "temporal_pooling":
                "mean",

            "parameter_count":
                parameter_count,

            "trainable_parameter_count":
                trainable_parameter_count,

            "input_dropout":
                INPUT_DROPOUT,

            "lstm_dropout":
                LSTM_DROPOUT,

            "classifier_dropout":
                CLASSIFIER_DROPOUT,

            "checkpoint_file":
                str(
                    best_checkpoint_path
                ),

            "checkpoint_sha256":
                checkpoint_hash,
        },

        "training": {
            "optimizer":
                "AdamW",

            "learning_rate":
                LEARNING_RATE,

            "weight_decay":
                WEIGHT_DECAY,

            "label_smoothing":
                LABEL_SMOOTHING,

            "batch_size":
                args.batch_size,

            "maximum_epochs":
                max_epochs,

            "epochs_completed":
                len(
                    history
                ),

            "best_epoch":
                best_epoch,

            "early_stopping_patience":
                patience,

            "random_seed":
                RANDOM_SEED,

            "training_seconds":
                round(
                    total_training_seconds,
                    3,
                ),
        },

        "metrics": {
            "train_loss":
                round(
                    float(
                        final_train_loss
                    ),
                    6,
                ),

            "train_accuracy":
                round(
                    float(
                        train_accuracy
                    ),
                    6,
                ),

            "train_macro_f1":
                round(
                    float(
                        train_macro_f1
                    ),
                    6,
                ),

            "validation_loss":
                round(
                    float(
                        final_val_loss
                    ),
                    6,
                ),

            "validation_accuracy":
                round(
                    float(
                        val_accuracy
                    ),
                    6,
                ),

            "validation_balanced_accuracy":
                round(
                    float(
                        val_balanced_accuracy
                    ),
                    6,
                ),

            "validation_macro_precision":
                round(
                    float(
                        val_macro_precision
                    ),
                    6,
                ),

            "validation_macro_recall":
                round(
                    float(
                        val_macro_recall
                    ),
                    6,
                ),

            "validation_macro_f1":
                round(
                    float(
                        val_macro_f1
                    ),
                    6,
                ),

            "validation_weighted_f1":
                round(
                    float(
                        val_weighted_f1
                    ),
                    6,
                ),
        },

        "baseline_comparison": {
            "comparison_valid":
                comparison_valid,

            "baseline_results_file":
                (
                    baseline_reference[
                        "path"
                    ]
                    if baseline_reference
                    else None
                ),

            "baseline_validation_accuracy":
                baseline_val_accuracy,

            "baseline_validation_macro_f1":
                baseline_macro_f1,

            "validation_accuracy_gain":
                (
                    round(
                        accuracy_gain,
                        6,
                    )
                    if accuracy_gain
                    is not None
                    else None
                ),

            "validation_macro_f1_gain":
                (
                    round(
                        macro_f1_gain,
                        6,
                    )
                    if macro_f1_gain
                    is not None
                    else None
                ),
        },

        "gru_comparison": {
            "comparison_valid":
                comparison_valid,

            "gru_results_file":
                (
                    gru_reference[
                        "path"
                    ]
                    if gru_reference
                    else None
                ),

            "gru_validation_accuracy":
                gru_val_accuracy,

            "gru_validation_macro_f1":
                gru_macro_f1,

            "validation_accuracy_difference":
                (
                    round(
                        accuracy_vs_gru,
                        6,
                    )
                    if accuracy_vs_gru
                    is not None
                    else None
                ),

            "validation_macro_f1_difference":
                (
                    round(
                        macro_f1_vs_gru,
                        6,
                    )
                    if macro_f1_vs_gru
                    is not None
                    else None
                ),
        },

        "evidence_files": {
            "training_history_csv":
                str(
                    history_csv
                ),

            "training_history_json":
                str(
                    history_json
                ),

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
                    confusion_csv
                ),
        },

        "interpretation_rules": [
            (
                "Smoke-test performance is "
                "not a final model result."
            ),
            (
                "The best checkpoint is selected "
                "using VALIDATION macro F1."
            ),
            (
                "TRAIN/VALIDATION only are used "
                "during model development."
            ),
            (
                "TEST remains untouched until "
                "the final architecture and "
                "hyperparameters are frozen."
            ),
        ],
    }

    with results_path.open(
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
    print("=" * 86)
    print("PHASE 3C.1 FINAL RESULTS")
    print("=" * 86)

    if args.smoke_test:
        print(
            "SMOKE TEST ONLY - "
            "DO NOT REPORT THESE METRICS "
            "AS FINAL PERFORMANCE"
        )
        print()

    print(
        f"Best epoch               : "
        f"{best_epoch}"
    )
    print(
        f"TRAIN accuracy           : "
        f"{train_accuracy:.4f}"
    )
    print(
        f"TRAIN macro F1           : "
        f"{train_macro_f1:.4f}"
    )
    print(
        f"VALIDATION accuracy      : "
        f"{val_accuracy:.4f}"
    )
    print(
        f"VALIDATION balanced acc. : "
        f"{val_balanced_accuracy:.4f}"
    )
    print(
        f"VALIDATION macro F1      : "
        f"{val_macro_f1:.4f}"
    )
    print(
        f"VALIDATION weighted F1   : "
        f"{val_weighted_f1:.4f}"
    )

    if (
        accuracy_gain
        is not None
    ):
        print(
            f"Accuracy vs baseline     : "
            f"{accuracy_gain:+.4f}"
        )

    if (
        macro_f1_gain
        is not None
    ):
        print(
            f"Macro F1 vs baseline     : "
            f"{macro_f1_gain:+.4f}"
        )

    if (
        accuracy_vs_gru
        is not None
    ):
        print(
            f"Accuracy vs GRU          : "
            f"{accuracy_vs_gru:+.4f}"
        )

    if (
        macro_f1_vs_gru
        is not None
    ):
        print(
            f"Macro F1 vs GRU          : "
            f"{macro_f1_vs_gru:+.4f}"
        )

    print()
    print(
        f"Best checkpoint:\n"
        f"{best_checkpoint_path}"
    )
    print()
    print(
        f"Results JSON:\n"
        f"{results_path}"
    )
    print()
    print(
        f"Training history CSV:\n"
        f"{history_csv}"
    )
    print()
    print(
        "TEST was not accessed."
    )


if __name__ == "__main__":
    main()
