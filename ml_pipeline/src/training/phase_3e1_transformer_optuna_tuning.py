from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 3E.1 — TRAIN-ONLY Transformer Hyperparameter Optimization
# =============================================================================
#
# PURPOSE
# -------
# Tune the already-selected Compact Transformer model family WITHOUT using the
# official VALIDATION split and WITHOUT touching TEST.
#
# Search method:
#   Optuna TPE sampler (deterministic sampler seed)
#
# Objective:
#   Mean Macro F1 across stratified cross-validation folds on the 600 TRAIN
#   sequences only.
#
# Full protocol:
#   600 TRAIN sequences
#   -> 5-fold Stratified CV
#   -> 20 Optuna trials by default
#   -> select best hyperparameters by mean CV Macro F1
#
# IMPORTANT:
#   - This script defines NO TEST path.
#   - This script defines NO official VALIDATION path.
#   - The existing official VALIDATION set is therefore not used during tuning.
#   - After this script is reviewed, Phase 3E.2 should train the selected
#     configuration on all 600 TRAIN sequences and perform ONE confirmation
#     evaluation on the official 200 VALIDATION sequences.
#   - Only after that confirmation should the final model be frozen and TEST
#     be processed/evaluated once.
# =============================================================================

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit("Missing dependency: numpy") from exc

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset, Subset
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: torch. Activate .venv_ml before running."
    ) from exc

try:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )
    from sklearn.model_selection import StratifiedKFold
except ImportError as exc:
    raise SystemExit("Missing dependency: scikit-learn") from exc

try:
    import optuna
except ImportError as exc:
    raise SystemExit(
        "Optuna is not installed.\n\n"
        "Install it inside .venv_ml with:\n"
        "    pip install optuna\n\n"
        "Then rerun this script."
    ) from exc

try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("Missing dependency: matplotlib") from exc


# =============================================================================
# Project paths
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]

DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

# TRAIN ONLY. Intentionally no official validation path and no test path.
TRAIN_ROOT = DATASET_DIR / "04_sequences" / "train"

TUNING_EVAL_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "temporal"
    / "transformer"
    / "hyperparameter_tuning"
)

TARGET_FRAMES = 64
FEATURE_WIDTH = 258
EXPECTED_FEATURE_VERSION = "ssl_v1_body_centered_64x258"

EXPECTED_CLASSES = 20
EXPECTED_TRAIN_TOTAL = 600
EXPECTED_TRAIN_PER_CLASS = 30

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

RANDOM_SEED = 42

# Fixed training choices. We are tuning the requested Transformer
# hyperparameters, not opening every possible dimension.
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 3
MIN_LEARNING_RATE = 1e-6
GRAD_CLIP_NORM = 5.0

FULL_DEFAULT_TRIALS = 20
FULL_DEFAULT_FOLDS = 5
FULL_DEFAULT_MAX_EPOCHS = 50
FULL_DEFAULT_EARLY_STOPPING = 8

SMOKE_TRIALS = 2
SMOKE_FOLDS = 2
SMOKE_MAX_EPOCHS = 6
SMOKE_EARLY_STOPPING = 3
SMOKE_PER_CLASS = 10

# Current selected Transformer configuration is deliberately enqueued first.
# This gives the TRAIN-only CV tuning study a direct reference point.
CURRENT_CONFIG = {
    "learning_rate": 5e-4,
    "d_model": 128,
    "num_heads": 4,
    "num_encoder_layers": 2,
    "dropout": 0.20,              # input + transformer dropout
    "classifier_dropout": 0.30,
    "batch_size": 32,
}

SEARCH_SPACE = {
    "learning_rate": [1e-4, 2.5e-4, 5e-4, 1e-3],
    "d_model": [64, 128, 256],
    "num_heads": [2, 4, 8],
    "num_encoder_layers": [1, 2, 3],
    "dropout": [0.10, 0.20, 0.30],
    "classifier_dropout": [0.20, 0.30, 0.40],
    "batch_size": [16, 32, 64],
}


# =============================================================================
# General utilities
# =============================================================================

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


# =============================================================================
# Dataset loading and integrity checks
# =============================================================================

def list_sequence_files(root: Path) -> list[tuple[str, Path]]:
    if not root.exists():
        raise RuntimeError(f"TRAIN sequence directory does not exist:\n{root}")

    items: list[tuple[str, Path]] = []
    for label in LABELS:
        class_dir = root / label
        if not class_dir.exists():
            raise RuntimeError(f"Missing TRAIN class directory: {class_dir}")

        files = sorted(class_dir.glob("*.npz"))
        for path in files:
            items.append((label, path))

    return items


def select_smoke_items(
    items: list[tuple[str, Path]],
    per_class: int,
) -> list[tuple[str, Path]]:
    counts: Counter[str] = Counter()
    selected: list[tuple[str, Path]] = []

    for label, path in items:
        if counts[label] >= per_class:
            continue
        selected.append((label, path))
        counts[label] += 1

    return selected


def load_sequence(path: Path, expected_label: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        required = {
            "features",
            "masks",
            "temporal_mask",
            "label",
            "target_frames",
            "feature_version",
        }

        missing = sorted(required - set(data.files))
        if missing:
            raise RuntimeError(
                f"{path.name}: missing NPZ keys: {', '.join(missing)}"
            )

        features = data["features"].astype(np.float32, copy=True)
        masks = data["masks"]
        temporal_mask = data["temporal_mask"]
        label = str(data["label"])
        target_frames = int(data["target_frames"])
        feature_version = str(data["feature_version"])

    if features.shape != (TARGET_FRAMES, FEATURE_WIDTH):
        raise RuntimeError(
            f"{path.name}: expected features {(TARGET_FRAMES, FEATURE_WIDTH)}, "
            f"found {features.shape}"
        )

    if masks.shape != (TARGET_FRAMES, 3):
        raise RuntimeError(
            f"{path.name}: expected masks {(TARGET_FRAMES, 3)}, found {masks.shape}"
        )

    if temporal_mask.shape != (TARGET_FRAMES,):
        raise RuntimeError(
            f"{path.name}: expected temporal_mask {(TARGET_FRAMES,)}, "
            f"found {temporal_mask.shape}"
        )

    if target_frames != TARGET_FRAMES:
        raise RuntimeError(
            f"{path.name}: target_frames={target_frames}, expected {TARGET_FRAMES}"
        )

    if feature_version != EXPECTED_FEATURE_VERSION:
        raise RuntimeError(
            f"{path.name}: feature_version={feature_version!r}, "
            f"expected {EXPECTED_FEATURE_VERSION!r}"
        )

    if label != expected_label:
        raise RuntimeError(
            f"{path.name}: stored label={label!r}, expected {expected_label!r}"
        )

    if not np.isfinite(features).all():
        raise RuntimeError(f"{path.name}: features contain NaN/Inf")

    # Dataset v1 TRAIN sequences currently all have 64 valid temporal frames.
    if int(np.asarray(temporal_mask).sum()) != TARGET_FRAMES:
        raise RuntimeError(
            f"{path.name}: temporal_mask is not fully valid across all 64 frames"
        )

    return features


def preload_train(
    items: list[tuple[str, Path]],
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    label_to_index = {label: i for i, label in enumerate(LABELS)}

    x: list[np.ndarray] = []
    y: list[int] = []
    metadata: list[dict] = []

    total = len(items)
    print(f"Preloading TRAIN sequences: {total}")

    for index, (label, path) in enumerate(items, start=1):
        features = load_sequence(path, label)
        x.append(features)
        y.append(label_to_index[label])
        metadata.append(
            {
                "label": label,
                "label_index": label_to_index[label],
                "file": str(path),
                "filename": path.name,
                "sha256": sha256_file(path),
            }
        )

        if index == 1 or index % 100 == 0 or index == total:
            print(f"  loaded {index}/{total}")

    return (
        np.stack(x, axis=0).astype(np.float32, copy=False),
        np.asarray(y, dtype=np.int64),
        metadata,
    )


def validate_train_inventory(
    items: list[tuple[str, Path]],
    smoke_test: bool,
) -> None:
    counts = Counter(label for label, _ in items)

    if smoke_test:
        expected_per_class = SMOKE_PER_CLASS
        expected_total = EXPECTED_CLASSES * SMOKE_PER_CLASS
    else:
        expected_per_class = EXPECTED_TRAIN_PER_CLASS
        expected_total = EXPECTED_TRAIN_TOTAL

    if sorted(counts.keys()) != LABELS:
        raise RuntimeError(
            "TRAIN labels do not match the frozen 20-class order.\n"
            f"Found: {sorted(counts.keys())}"
        )

    bad_counts = {
        label: count
        for label, count in counts.items()
        if count != expected_per_class
    }

    if bad_counts:
        raise RuntimeError(
            f"Unexpected TRAIN per-class counts: {bad_counts}; "
            f"expected {expected_per_class} each"
        )

    if len(items) != expected_total:
        raise RuntimeError(
            f"Expected {expected_total} TRAIN sequences, found {len(items)}"
        )


# =============================================================================
# PyTorch model
# =============================================================================

class ArraySequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


class TunableCompactTransformer(nn.Module):
    def __init__(
        self,
        input_width: int,
        num_classes: int,
        d_model: int,
        num_heads: int,
        num_encoder_layers: int,
        dropout: float,
        classifier_dropout: float,
    ):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by num_heads={num_heads}"
            )

        # Keep the FFN proportional to d_model. Current 128 -> 256 is preserved.
        ffn_width = int(d_model * 2)

        self.input_projection = nn.Sequential(
            nn.Linear(input_width, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, TARGET_FRAMES, d_model)
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(d_model, num_classes),
        )

        self.ffn_width = ffn_width

    def forward(self, x):
        x = self.input_projection(x)
        x = x + self.position_embedding[:, : x.shape[1], :]
        x = self.encoder(x)
        pooled = torch.mean(x, dim=1)
        return self.classifier(pooled)


# =============================================================================
# Training / evaluation for one internal CV fold
# =============================================================================

def evaluate_loader(
    model,
    loader,
    device,
    loss_function,
) -> dict:
    model.eval()

    true_values: list[int] = []
    predicted_values: list[int] = []

    total_loss = 0.0
    sample_count = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            logits = model(x_batch)
            loss = loss_function(logits, y_batch)

            batch_size = int(y_batch.shape[0])
            total_loss += float(loss.item()) * batch_size
            sample_count += batch_size

            predictions = torch.argmax(logits, dim=1)

            true_values.extend(y_batch.detach().cpu().numpy().tolist())
            predicted_values.extend(
                predictions.detach().cpu().numpy().tolist()
            )

    y_true = np.asarray(true_values, dtype=np.int64)
    y_pred = np.asarray(predicted_values, dtype=np.int64)

    return {
        "loss": total_loss / max(sample_count, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "macro_recall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
    }


def train_one_fold(
    x: np.ndarray,
    y: np.ndarray,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    params: dict,
    device,
    pin_memory: bool,
    max_epochs: int,
    patience: int,
    seed: int,
) -> dict:
    set_seed(seed)

    full_dataset = ArraySequenceDataset(x, y)

    train_subset = Subset(full_dataset, train_indices.tolist())
    val_subset = Subset(full_dataset, val_indices.tolist())

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=int(params["batch_size"]),
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=int(params["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    model = TunableCompactTransformer(
        input_width=FEATURE_WIDTH,
        num_classes=EXPECTED_CLASSES,
        d_model=int(params["d_model"]),
        num_heads=int(params["num_heads"]),
        num_encoder_layers=int(params["num_encoder_layers"]),
        dropout=float(params["dropout"]),
        classifier_dropout=float(params["classifier_dropout"]),
    ).to(device)

    parameter_count = sum(p.numel() for p in model.parameters())

    loss_function = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["learning_rate"]),
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LEARNING_RATE,
    )

    best_metrics = None
    best_epoch = 0
    best_macro_f1 = -math.inf
    stale_epochs = 0

    started = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x_batch)
            loss = loss_function(logits, y_batch)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP_NORM,
            )

            optimizer.step()

        fold_metrics = evaluate_loader(
            model,
            val_loader,
            device,
            loss_function,
        )

        scheduler.step(fold_metrics["macro_f1"])

        current_f1 = float(fold_metrics["macro_f1"])

        if current_f1 > best_macro_f1 + 1e-12:
            best_macro_f1 = current_f1
            best_epoch = epoch
            best_metrics = dict(fold_metrics)
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            break

    elapsed = time.perf_counter() - started

    if best_metrics is None:
        raise RuntimeError("No valid fold checkpoint/metric was produced.")

    result = dict(best_metrics)
    result.update(
        {
            "best_epoch": int(best_epoch),
            "epochs_completed": int(epoch),
            "seconds": float(elapsed),
            "parameter_count": int(parameter_count),
            "ffn_width": int(model.ffn_width),
            "train_size": int(len(train_indices)),
            "internal_validation_size": int(len(val_indices)),
        }
    )

    del model
    del optimizer
    del scheduler
    del train_loader
    del val_loader
    del full_dataset
    safe_clear_cuda()

    return result


# =============================================================================
# Optuna study
# =============================================================================

def suggest_params(trial: optuna.Trial) -> dict:
    params = {
        "learning_rate": trial.suggest_categorical(
            "learning_rate",
            SEARCH_SPACE["learning_rate"],
        ),
        "d_model": trial.suggest_categorical(
            "d_model",
            SEARCH_SPACE["d_model"],
        ),
        "num_heads": trial.suggest_categorical(
            "num_heads",
            SEARCH_SPACE["num_heads"],
        ),
        "num_encoder_layers": trial.suggest_categorical(
            "num_encoder_layers",
            SEARCH_SPACE["num_encoder_layers"],
        ),
        "dropout": trial.suggest_categorical(
            "dropout",
            SEARCH_SPACE["dropout"],
        ),
        "classifier_dropout": trial.suggest_categorical(
            "classifier_dropout",
            SEARCH_SPACE["classifier_dropout"],
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size",
            SEARCH_SPACE["batch_size"],
        ),
    }

    if int(params["d_model"]) % int(params["num_heads"]) != 0:
        raise optuna.TrialPruned(
            "Invalid attention geometry: d_model not divisible by num_heads."
        )

    return params


def main():
    parser = argparse.ArgumentParser(
        description=(
            "TRAIN-only Optuna hyperparameter optimization for the selected "
            "Compact Transformer model family."
        )
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short technical smoke test. Results are not final tuning evidence.",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help=f"Optuna trial count. Full default={FULL_DEFAULT_TRIALS}.",
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=None,
        help=f"Stratified CV folds. Full default={FULL_DEFAULT_FOLDS}.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Maximum epochs per fold. Full default={FULL_DEFAULT_MAX_EPOCHS}.",
    )

    args = parser.parse_args()

    set_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        device_description = f"CUDA - {gpu_name}"
        pin_memory = True
    else:
        device = torch.device("cpu")
        gpu_name = None
        device_description = "CPU"
        pin_memory = False

    all_items = list_sequence_files(TRAIN_ROOT)

    if args.smoke_test:
        items = select_smoke_items(all_items, SMOKE_PER_CLASS)
        trials = args.trials if args.trials is not None else SMOKE_TRIALS
        folds = args.folds if args.folds is not None else SMOKE_FOLDS
        max_epochs = (
            args.epochs if args.epochs is not None else SMOKE_MAX_EPOCHS
        )
        early_stopping = SMOKE_EARLY_STOPPING
        run_mode = "smoke_test"
        run_folder = "transformer_tuning_smoke"
    else:
        items = all_items
        trials = (
            args.trials if args.trials is not None else FULL_DEFAULT_TRIALS
        )
        folds = (
            args.folds if args.folds is not None else FULL_DEFAULT_FOLDS
        )
        max_epochs = (
            args.epochs
            if args.epochs is not None
            else FULL_DEFAULT_MAX_EPOCHS
        )
        early_stopping = FULL_DEFAULT_EARLY_STOPPING
        run_mode = "full"
        run_folder = "transformer_tuning_full"

    if trials < 1:
        raise SystemExit("--trials must be >= 1")

    if folds < 2:
        raise SystemExit("--folds must be >= 2")

    validate_train_inventory(items, args.smoke_test)

    print("=" * 92)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 3E.1 — TRAIN-ONLY TRANSFORMER HYPERPARAMETER OPTIMIZATION")
    print("=" * 92)
    print(f"Mode                    : {run_mode}")
    print(f"Device                  : {device_description}")
    print(f"PyTorch                 : {torch.__version__}")
    print(f"Optuna                  : {optuna.__version__}")
    print(f"TRAIN sequences         : {len(items)}")
    print(f"Classes                 : {EXPECTED_CLASSES}")
    print(f"Input shape             : {TARGET_FRAMES}x{FEATURE_WIDTH}")
    print(f"Optuna trials           : {trials}")
    print(f"Stratified CV folds     : {folds}")
    print(f"Max epochs / fold       : {max_epochs}")
    print(f"Early-stop patience     : {early_stopping}")
    print("Official VALIDATION     : LOCKED / NOT USED BY THIS SCRIPT")
    print("TEST                    : LOCKED / NOT USED BY THIS SCRIPT")
    print()
    print("Primary objective       : mean TRAIN-CV Macro F1")
    print("Current Transformer     : enqueued as Trial 0 reference")
    print()

    x, y, metadata = preload_train(items)

    class_counts = Counter(y.tolist())
    if min(class_counts.values()) < folds:
        raise RuntimeError(
            "Not enough samples per class for requested StratifiedKFold."
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_dir = TUNING_EVAL_ROOT / run_folder / stamp
    eval_dir.mkdir(parents=True, exist_ok=False)

    metadata_path = eval_dir / "train_input_manifest.csv"
    write_csv(
        metadata_path,
        metadata,
        ["label", "label_index", "filename", "file", "sha256"],
    )

    splitter = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    fold_splits = list(splitter.split(x, y))
    fold_rows: list[dict] = []

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        study_name=f"ssl_transformer_train_cv_{stamp}",
    )

    # Guarantee that the current selected Transformer configuration is
    # evaluated under the same TRAIN-only CV protocol as the tuned trials.
    study.enqueue_trial(CURRENT_CONFIG)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)

        fold_metrics: list[dict] = []

        print()
        print("-" * 92)
        print(f"TRIAL {trial.number + 1}/{trials}")
        print(json.dumps(params, indent=2))
        print("-" * 92)

        for fold_number, (train_idx, val_idx) in enumerate(
            fold_splits,
            start=1,
        ):
            fold_seed = (
                RANDOM_SEED
                + trial.number * 1000
                + fold_number
            )

            print(
                f"  Fold {fold_number}/{folds} "
                f"(train={len(train_idx)}, internal-val={len(val_idx)})..."
            )

            try:
                metrics = train_one_fold(
                    x=x,
                    y=y,
                    train_indices=train_idx,
                    val_indices=val_idx,
                    params=params,
                    device=device,
                    pin_memory=pin_memory,
                    max_epochs=max_epochs,
                    patience=early_stopping,
                    seed=fold_seed,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    safe_clear_cuda()
                    raise optuna.TrialPruned(
                        f"CUDA out of memory in trial {trial.number}, "
                        f"fold {fold_number}"
                    ) from exc
                raise

            metrics["trial_number"] = trial.number
            metrics["fold"] = fold_number
            metrics.update(params)
            fold_metrics.append(metrics)
            fold_rows.append(dict(metrics))

            print(
                "    best_epoch="
                f"{metrics['best_epoch']:02d} | "
                f"accuracy={metrics['accuracy']:.4f} | "
                f"macro_precision={metrics['macro_precision']:.4f} | "
                f"macro_recall={metrics['macro_recall']:.4f} | "
                f"macro_f1={metrics['macro_f1']:.4f}"
            )

        mean_f1 = float(np.mean([m["macro_f1"] for m in fold_metrics]))
        std_f1 = float(np.std([m["macro_f1"] for m in fold_metrics], ddof=0))

        mean_accuracy = float(
            np.mean([m["accuracy"] for m in fold_metrics])
        )
        mean_precision = float(
            np.mean([m["macro_precision"] for m in fold_metrics])
        )
        mean_recall = float(
            np.mean([m["macro_recall"] for m in fold_metrics])
        )
        mean_seconds = float(
            np.mean([m["seconds"] for m in fold_metrics])
        )
        parameter_count = int(fold_metrics[0]["parameter_count"])
        ffn_width = int(fold_metrics[0]["ffn_width"])

        trial.set_user_attr("mean_accuracy", mean_accuracy)
        trial.set_user_attr("mean_macro_precision", mean_precision)
        trial.set_user_attr("mean_macro_recall", mean_recall)
        trial.set_user_attr("std_macro_f1", std_f1)
        trial.set_user_attr("mean_fold_seconds", mean_seconds)
        trial.set_user_attr("parameter_count", parameter_count)
        trial.set_user_attr("ffn_width", ffn_width)

        print(
            f"\n  Trial mean CV Macro F1 : {mean_f1:.6f} "
            f"(std={std_f1:.6f})"
        )
        print(f"  Trial mean CV accuracy : {mean_accuracy:.6f}")

        return mean_f1

    study_started = time.perf_counter()

    study.optimize(
        objective,
        n_trials=trials,
        gc_after_trial=True,
        show_progress_bar=False,
    )

    total_seconds = time.perf_counter() - study_started

    completed_trials = [
        t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]

    if not completed_trials:
        raise RuntimeError("No Optuna trial completed successfully.")

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    best_params["ffn_width"] = int(
        best_trial.user_attrs.get(
            "ffn_width",
            int(best_params["d_model"]) * 2,
        )
    )

    # -------------------------------------------------------------------------
    # Save fold-level evidence
    # -------------------------------------------------------------------------
    fold_fieldnames = [
        "trial_number",
        "fold",
        "learning_rate",
        "d_model",
        "num_heads",
        "num_encoder_layers",
        "dropout",
        "classifier_dropout",
        "batch_size",
        "ffn_width",
        "parameter_count",
        "train_size",
        "internal_validation_size",
        "best_epoch",
        "epochs_completed",
        "loss",
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "seconds",
    ]

    write_csv(
        eval_dir / "cv_fold_results.csv",
        fold_rows,
        fold_fieldnames,
    )

    # -------------------------------------------------------------------------
    # Save trial-level evidence
    # -------------------------------------------------------------------------
    trial_rows: list[dict] = []

    for trial in study.trials:
        row = {
            "trial_number": trial.number,
            "state": trial.state.name,
            "mean_cv_macro_f1": (
                float(trial.value)
                if trial.value is not None
                else ""
            ),
            "mean_cv_accuracy": trial.user_attrs.get("mean_accuracy", ""),
            "mean_cv_macro_precision": trial.user_attrs.get(
                "mean_macro_precision",
                "",
            ),
            "mean_cv_macro_recall": trial.user_attrs.get(
                "mean_macro_recall",
                "",
            ),
            "std_cv_macro_f1": trial.user_attrs.get("std_macro_f1", ""),
            "mean_fold_seconds": trial.user_attrs.get(
                "mean_fold_seconds",
                "",
            ),
            "parameter_count": trial.user_attrs.get("parameter_count", ""),
            "ffn_width": trial.user_attrs.get("ffn_width", ""),
            "learning_rate": trial.params.get("learning_rate", ""),
            "d_model": trial.params.get("d_model", ""),
            "num_heads": trial.params.get("num_heads", ""),
            "num_encoder_layers": trial.params.get(
                "num_encoder_layers",
                "",
            ),
            "dropout": trial.params.get("dropout", ""),
            "classifier_dropout": trial.params.get(
                "classifier_dropout",
                "",
            ),
            "batch_size": trial.params.get("batch_size", ""),
        }
        trial_rows.append(row)

    write_csv(
        eval_dir / "optuna_trials.csv",
        trial_rows,
        [
            "trial_number",
            "state",
            "mean_cv_macro_f1",
            "std_cv_macro_f1",
            "mean_cv_accuracy",
            "mean_cv_macro_precision",
            "mean_cv_macro_recall",
            "parameter_count",
            "ffn_width",
            "mean_fold_seconds",
            "learning_rate",
            "d_model",
            "num_heads",
            "num_encoder_layers",
            "dropout",
            "classifier_dropout",
            "batch_size",
        ],
    )

    # -------------------------------------------------------------------------
    # Hyperparameter importance
    # -------------------------------------------------------------------------
    importance = {}

    if len(completed_trials) >= 2:
        try:
            importance = optuna.importance.get_param_importances(study)
        except Exception as exc:
            importance = {"importance_generation_error": str(exc)}

    if importance and "importance_generation_error" not in importance:
        importance_rows = [
            {
                "hyperparameter": name,
                "importance": float(value),
            }
            for name, value in importance.items()
        ]

        write_csv(
            eval_dir / "hyperparameter_importance.csv",
            importance_rows,
            ["hyperparameter", "importance"],
        )

        plt.figure(figsize=(10, 5.5))
        names = [row["hyperparameter"] for row in importance_rows]
        values = [row["importance"] for row in importance_rows]
        plt.bar(names, values)
        plt.ylabel("Optuna parameter importance")
        plt.xlabel("Hyperparameter")
        plt.title("Transformer Hyperparameter Importance — TRAIN-only CV")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(
            eval_dir / "hyperparameter_importance.png",
            dpi=180,
        )
        plt.close()

    # -------------------------------------------------------------------------
    # Optimization history plot
    # -------------------------------------------------------------------------
    complete_numbers = [
        t.number
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    complete_values = [
        float(t.value)
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]

    best_so_far: list[float] = []
    running_best = -math.inf

    for value in complete_values:
        running_best = max(running_best, value)
        best_so_far.append(running_best)

    plt.figure(figsize=(9, 5.5))
    plt.plot(
        complete_numbers,
        complete_values,
        marker="o",
        label="Trial mean CV Macro F1",
    )
    plt.plot(
        complete_numbers,
        best_so_far,
        marker=".",
        label="Best so far",
    )
    plt.xlabel("Optuna trial number")
    plt.ylabel("Mean 5-fold CV Macro F1" if folds == 5 else "Mean CV Macro F1")
    plt.title("Transformer Hyperparameter Optimization History")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        eval_dir / "optimization_history.png",
        dpi=180,
    )
    plt.close()

    # -------------------------------------------------------------------------
    # Best configuration evidence
    # -------------------------------------------------------------------------
    best_payload = {
        "phase": "Phase 3E.1 Transformer Hyperparameter Optimization",
        "generated_utc": utc_now_iso(),
        "run_mode": run_mode,
        "smoke_test_result_is_not_final": bool(args.smoke_test),
        "selection_scope": "TRAIN-only stratified cross-validation",
        "official_validation_used": False,
        "test_used": False,
        "objective": "maximize mean cross-validation macro F1",
        "trial_number": int(best_trial.number),
        "mean_cv_macro_f1": float(best_trial.value),
        "std_cv_macro_f1": float(
            best_trial.user_attrs.get("std_macro_f1", 0.0)
        ),
        "mean_cv_accuracy": float(
            best_trial.user_attrs.get("mean_accuracy", 0.0)
        ),
        "mean_cv_macro_precision": float(
            best_trial.user_attrs.get("mean_macro_precision", 0.0)
        ),
        "mean_cv_macro_recall": float(
            best_trial.user_attrs.get("mean_macro_recall", 0.0)
        ),
        "parameter_count": int(
            best_trial.user_attrs.get("parameter_count", 0)
        ),
        "hyperparameters": {
            **best_params,
            "weight_decay": WEIGHT_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "scheduler": {
                "type": "ReduceLROnPlateau",
                "mode": "max",
                "factor": SCHEDULER_FACTOR,
                "patience": SCHEDULER_PATIENCE,
                "min_lr": MIN_LEARNING_RATE,
            },
            "gradient_clip_norm": GRAD_CLIP_NORM,
        },
        "next_rule": (
            "Do not touch TEST. Review this TRAIN-only tuning result first. "
            "Then use the selected hyperparameters in Phase 3E.2 for one "
            "official VALIDATION confirmation."
        ),
    }

    with (eval_dir / "best_hyperparameters.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(best_payload, file, indent=2, ensure_ascii=False)

    # -------------------------------------------------------------------------
    # Full study summary
    # -------------------------------------------------------------------------
    summary = {
        "phase": "Phase 3E.1 Transformer Hyperparameter Optimization",
        "generated_utc": utc_now_iso(),
        "run_mode": run_mode,
        "smoke_test_result_is_not_final": bool(args.smoke_test),
        "device": {
            "type": device.type,
            "description": device_description,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "optuna_version": optuna.__version__,
        },
        "data_boundary": {
            "dataset_version": "Dataset v1",
            "train_sequences_used": int(len(items)),
            "classes": EXPECTED_CLASSES,
            "class_order": LABELS,
            "feature_version": EXPECTED_FEATURE_VERSION,
            "sequence_shape": [TARGET_FRAMES, FEATURE_WIDTH],
            "official_validation_used": False,
            "test_used": False,
        },
        "protocol": {
            "search_method": "Optuna TPESampler",
            "sampler_seed": RANDOM_SEED,
            "requested_trials": int(trials),
            "completed_trials": int(len(completed_trials)),
            "stratified_cv_folds": int(folds),
            "maximum_epochs_per_fold": int(max_epochs),
            "early_stopping_patience": int(early_stopping),
            "primary_metric": "macro_f1",
            "objective": "maximize mean CV macro F1",
            "current_configuration_enqueued_as_trial_0": True,
            "search_space": SEARCH_SPACE,
            "fixed_weight_decay": WEIGHT_DECAY,
            "fixed_label_smoothing": LABEL_SMOOTHING,
            "ffn_rule": "ffn_width = 2 * d_model",
        },
        "best_trial": best_payload,
        "total_tuning_seconds": float(total_seconds),
        "evidence_files": {
            "train_input_manifest_csv": str(
                eval_dir / "train_input_manifest.csv"
            ),
            "cv_fold_results_csv": str(
                eval_dir / "cv_fold_results.csv"
            ),
            "optuna_trials_csv": str(
                eval_dir / "optuna_trials.csv"
            ),
            "best_hyperparameters_json": str(
                eval_dir / "best_hyperparameters.json"
            ),
            "optimization_history_png": str(
                eval_dir / "optimization_history.png"
            ),
            "hyperparameter_importance_csv": (
                str(eval_dir / "hyperparameter_importance.csv")
                if (eval_dir / "hyperparameter_importance.csv").exists()
                else None
            ),
            "hyperparameter_importance_png": (
                str(eval_dir / "hyperparameter_importance.png")
                if (eval_dir / "hyperparameter_importance.png").exists()
                else None
            ),
        },
        "interpretation_rules": [
            "Smoke-test tuning scores are not model-selection evidence.",
            "Full tuning uses TRAIN sequences only.",
            "The official VALIDATION split is not read by this script.",
            "TEST is not read, preprocessed or evaluated by this script.",
            "The best hyperparameters are selected by mean stratified-CV Macro F1.",
            "The selected configuration must receive one official VALIDATION confirmation before final freeze.",
            "TEST remains untouched until the final model is frozen.",
        ],
    }

    with (eval_dir / "tuning_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    protocol_text = f"""SINHALA SIGN LANGUAGE APP
PHASE 3E.1 — TRAIN-ONLY TRANSFORMER HYPERPARAMETER OPTIMIZATION

Run mode: {run_mode}
Generated UTC: {summary['generated_utc']}

DATA BOUNDARY
-------------
TRAIN used: {len(items)} sequences
Official VALIDATION used: NO
TEST used: NO

SEARCH
------
Method: Optuna TPESampler
Trials: {trials}
Stratified CV folds: {folds}
Primary objective: mean CV Macro F1
Maximum epochs/fold: {max_epochs}
Early-stop patience: {early_stopping}

BEST TRIAL
----------
Trial: {best_trial.number}
Mean CV Accuracy: {best_payload['mean_cv_accuracy']:.6f}
Mean CV Macro Precision: {best_payload['mean_cv_macro_precision']:.6f}
Mean CV Macro Recall: {best_payload['mean_cv_macro_recall']:.6f}
Mean CV Macro F1: {best_payload['mean_cv_macro_f1']:.6f}
Std CV Macro F1: {best_payload['std_cv_macro_f1']:.6f}

Best hyperparameters:
{json.dumps(best_payload['hyperparameters'], indent=2)}

NEXT
----
Review the full tuning evidence.
Then run ONE official VALIDATION confirmation of the selected configuration.
Do not touch TEST before final freeze.
"""

    (eval_dir / "TUNING_PROTOCOL_AND_RESULT.txt").write_text(
        protocol_text,
        encoding="utf-8",
    )

    print()
    print("=" * 92)
    print("PHASE 3E.1 COMPLETE")
    print("=" * 92)
    print(f"Completed trials          : {len(completed_trials)}/{trials}")
    print(f"Best trial               : {best_trial.number}")
    print(f"Best mean CV accuracy    : {best_payload['mean_cv_accuracy']:.6f}")
    print(
        "Best mean macro precision: "
        f"{best_payload['mean_cv_macro_precision']:.6f}"
    )
    print(
        "Best mean macro recall   : "
        f"{best_payload['mean_cv_macro_recall']:.6f}"
    )
    print(
        "Best mean CV Macro F1    : "
        f"{best_payload['mean_cv_macro_f1']:.6f}"
    )
    print(
        "CV Macro F1 std          : "
        f"{best_payload['std_cv_macro_f1']:.6f}"
    )
    print()
    print("Best hyperparameters:")
    print(json.dumps(best_payload["hyperparameters"], indent=2))
    print()
    print(f"Evidence directory:\n{eval_dir}")
    print()
    print("Official VALIDATION used : NO")
    print("TEST used                : NO")
    print()
    print("STOP HERE FOR REVIEW.")
    print(
        "Next: Phase 3E.2 one-shot official VALIDATION confirmation, "
        "then final freeze, then TEST once."
    )


if __name__ == "__main__":
    main()
