from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 3E.2 — One Official VALIDATION Confirmation of Tuned Transformer
# =============================================================================
#
# Candidate selection was made BEFORE official validation:
#   - Primary criterion: perfect mean 5-fold TRAIN-CV Macro F1.
#   - Tie handling: reject the 1.14M-parameter Trial 5 as unnecessarily large.
#   - Prefer the 309,140-parameter configuration that repeated as Trials
#     11, 23 and 24 and achieved 1.0000 mean CV Macro F1 with 0.0000 std
#     in each repeated run.
#
# Frozen candidate hyperparameters:
#   learning_rate       = 0.0001
#   d_model             = 128
#   num_heads           = 4
#   encoder_layers      = 2
#   FFN                 = 256
#   transformer dropout = 0.10
#   classifier dropout  = 0.30
#   batch_size          = 16
#   weight_decay        = 0.0001
#   label_smoothing     = 0.05
#
# This script performs ONE full TRAIN->VALIDATION confirmation run.
# TEST is not defined, read, preprocessed or evaluated.
# =============================================================================

import csv
import gc
import hashlib
import json
import math
import random
import time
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

SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

TRAIN_ROOT = DATASET_DIR / "04_sequences" / "train"
VALIDATION_ROOT = DATASET_DIR / "04_sequences" / "validation"

MODEL_ROOT = (
    DATASET_DIR
    / "06_models"
    / "temporal"
    / "transformer"
    / "transformer_tuned_validation_confirmation"
)

EVAL_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "temporal"
    / "transformer"
    / "transformer_tuned_validation_confirmation"
)

CURRENT_TRANSFORMER_RESULTS_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "temporal"
    / "transformer"
    / "transformer_full"
)

TARGET_FRAMES = 64
FEATURE_WIDTH = 258
FEATURE_VERSION = "ssl_v1_body_centered_64x258"

LABELS = [
    "Again","Ayubowan","Baby","Dont_Know","Food","Help","How_are_you","How_many",
    "How_much","I","One","Police","Problem","Road","Small","Thank_you","Time",
    "Where","Wrong","You",
]
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}

EXPECTED_TRAIN = 600
EXPECTED_VALIDATION = 200
EXPECTED_TRAIN_PER_CLASS = 30
EXPECTED_VALIDATION_PER_CLASS = 10

RANDOM_SEED = 42

# Tuned candidate selected from repeated perfect TRAIN-only CV trials 11/23/24.
LEARNING_RATE = 1e-4
D_MODEL = 128
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 2
FFN_WIDTH = 256
DROPOUT = 0.10
CLASSIFIER_DROPOUT = 0.30
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05

MAX_EPOCHS = 80
EARLY_STOPPING_PATIENCE = 12
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 4
MIN_LR = 1e-6
GRAD_CLIP = 5.0


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def latest_file(root: Path, filename: str):
    candidates = sorted(
        root.glob(f"*/{filename}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_npz_sequence(path: Path, expected_label: str):
    with np.load(path, allow_pickle=False) as data:
        features = data["features"].astype(np.float32, copy=True)
        label = str(data["label"])
        feature_version = str(data["feature_version"])
        target_frames = int(data["target_frames"])

    if features.shape != (TARGET_FRAMES, FEATURE_WIDTH):
        raise RuntimeError(
            f"{path.name}: unexpected shape {features.shape}; "
            f"expected {(TARGET_FRAMES, FEATURE_WIDTH)}"
        )
    if not np.isfinite(features).all():
        raise RuntimeError(f"{path.name}: NaN/Inf detected")
    if label != expected_label:
        raise RuntimeError(
            f"{path.name}: stored label={label!r}, expected={expected_label!r}"
        )
    if feature_version != FEATURE_VERSION:
        raise RuntimeError(
            f"{path.name}: feature version mismatch: {feature_version!r}"
        )
    if target_frames != TARGET_FRAMES:
        raise RuntimeError(
            f"{path.name}: target_frames={target_frames}, expected={TARGET_FRAMES}"
        )

    return features


def load_split(root: Path, expected_total: int, expected_per_class: int):
    x = []
    y = []
    manifest = []

    for label in LABELS:
        class_dir = root / label
        if not class_dir.exists():
            raise RuntimeError(f"Missing class directory: {class_dir}")

        files = sorted(class_dir.glob("*.npz"))
        if len(files) != expected_per_class:
            raise RuntimeError(
                f"{label}: expected {expected_per_class} files, found {len(files)}"
            )

        for path in files:
            x.append(load_npz_sequence(path, label))
            y.append(LABEL_TO_INDEX[label])
            manifest.append(
                {
                    "label": label,
                    "label_index": LABEL_TO_INDEX[label],
                    "filename": path.name,
                    "path": str(path),
                    "sha256": sha256_file(path),
                }
            )

    if len(x) != expected_total:
        raise RuntimeError(
            f"Expected {expected_total} sequences in {root}, found {len(x)}"
        )

    return (
        np.stack(x).astype(np.float32, copy=False),
        np.asarray(y, dtype=np.int64),
        manifest,
    )


class SequenceDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


class CompactTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.input_projection = nn.Sequential(
            nn.Linear(FEATURE_WIDTH, D_MODEL),
            nn.GELU(),
            nn.Dropout(DROPOUT),
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, TARGET_FRAMES, D_MODEL)
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NUM_HEADS,
            dim_feedforward=FFN_WIDTH,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_ENCODER_LAYERS,
            norm=nn.LayerNorm(D_MODEL),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(CLASSIFIER_DROPOUT),
            nn.Linear(D_MODEL, len(LABELS)),
        )

    def forward(self, x):
        x = self.input_projection(x)
        x = x + self.position_embedding[:, : x.shape[1], :]
        x = self.encoder(x)
        x = torch.mean(x, dim=1)
        return self.classifier(x)


def metrics_from_predictions(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_loss = 0.0
    total = 0
    ys = []
    preds = []
    probs = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            logits = model(xb)
            loss = loss_fn(logits, yb)
            probability = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1)

            n = int(yb.shape[0])
            total_loss += float(loss.item()) * n
            total += n

            ys.extend(yb.cpu().numpy().tolist())
            preds.extend(prediction.cpu().numpy().tolist())
            probs.extend(probability.cpu().numpy().tolist())

    y_true = np.asarray(ys, dtype=np.int64)
    y_pred = np.asarray(preds, dtype=np.int64)

    return {
        "loss": total_loss / total,
        **metrics_from_predictions(y_true, y_pred),
        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": np.asarray(probs, dtype=np.float32),
    }


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    set_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_description = (
        f"CUDA - {torch.cuda.get_device_name(0)}"
        if device.type == "cuda"
        else "CPU"
    )

    print("=" * 92)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 3E.2 — TUNED TRANSFORMER OFFICIAL VALIDATION CONFIRMATION")
    print("=" * 92)
    print(f"Device                  : {device_description}")
    print("TRAIN                   : 600")
    print("Official VALIDATION     : 200")
    print("TEST                    : LOCKED / NOT USED")
    print()
    print("Pre-validation candidate was selected from TRAIN-only CV.")
    print("Candidate config:")
    print(f"  learning_rate         : {LEARNING_RATE}")
    print(f"  d_model               : {D_MODEL}")
    print(f"  heads                 : {NUM_HEADS}")
    print(f"  encoder layers        : {NUM_ENCODER_LAYERS}")
    print(f"  FFN                   : {FFN_WIDTH}")
    print(f"  dropout               : {DROPOUT}")
    print(f"  classifier dropout    : {CLASSIFIER_DROPOUT}")
    print(f"  batch size            : {BATCH_SIZE}")
    print()

    x_train, y_train, train_manifest = load_split(
        TRAIN_ROOT,
        EXPECTED_TRAIN,
        EXPECTED_TRAIN_PER_CLASS,
    )
    x_val, y_val, val_manifest = load_split(
        VALIDATION_ROOT,
        EXPECTED_VALIDATION,
        EXPECTED_VALIDATION_PER_CLASS,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = MODEL_ROOT / timestamp
    eval_dir = EVAL_ROOT / timestamp
    model_dir.mkdir(parents=True, exist_ok=False)
    eval_dir.mkdir(parents=True, exist_ok=False)

    train_dataset = SequenceDataset(x_train, y_train)
    val_dataset = SequenceDataset(x_val, y_val)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = CompactTransformer().to(device)
    parameter_count = sum(p.numel() for p in model.parameters())

    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LR,
    )

    checkpoint_path = model_dir / "best_tuned_transformer_checkpoint.pt"

    history = []
    best_epoch = 0
    best_macro_f1 = -math.inf
    stale = 0
    started = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        total_loss = 0.0
        total = 0
        train_true = []
        train_pred = []

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            pred = torch.argmax(logits, dim=1)
            n = int(yb.shape[0])

            total_loss += float(loss.item()) * n
            total += n
            train_true.extend(yb.cpu().numpy().tolist())
            train_pred.extend(pred.detach().cpu().numpy().tolist())

        train_metrics = metrics_from_predictions(
            np.asarray(train_true),
            np.asarray(train_pred),
        )

        val_result = evaluate(model, val_loader, device, loss_fn)
        val_f1 = float(val_result["macro_f1"])

        scheduler.step(val_f1)

        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total,
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "validation_loss": val_result["loss"],
                "validation_accuracy": val_result["accuracy"],
                "validation_balanced_accuracy": val_result["balanced_accuracy"],
                "validation_macro_precision": val_result["macro_precision"],
                "validation_macro_recall": val_result["macro_recall"],
                "validation_macro_f1": val_result["macro_f1"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )

        improved = val_f1 > best_macro_f1 + 1e-12

        if improved:
            best_macro_f1 = val_f1
            best_epoch = epoch
            stale = 0

            torch.save(
                {
                    "phase": "Phase 3E.2",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "labels": LABELS,
                    "input_shape": [TARGET_FRAMES, FEATURE_WIDTH],
                    "feature_version": FEATURE_VERSION,
                    "hyperparameters": {
                        "learning_rate": LEARNING_RATE,
                        "d_model": D_MODEL,
                        "num_heads": NUM_HEADS,
                        "num_encoder_layers": NUM_ENCODER_LAYERS,
                        "ffn_width": FFN_WIDTH,
                        "dropout": DROPOUT,
                        "classifier_dropout": CLASSIFIER_DROPOUT,
                        "batch_size": BATCH_SIZE,
                        "weight_decay": WEIGHT_DECAY,
                        "label_smoothing": LABEL_SMOOTHING,
                        "random_seed": RANDOM_SEED,
                    },
                },
                checkpoint_path,
            )
        else:
            stale += 1

        print(
            f"Epoch {epoch:02d} | "
            f"train F1={train_metrics['macro_f1']:.4f} | "
            f"val acc={val_result['accuracy']:.4f} | "
            f"val P={val_result['macro_precision']:.4f} | "
            f"val R={val_result['macro_recall']:.4f} | "
            f"val F1={val_result['macro_f1']:.4f}"
            + ("  <-- best" if improved else "")
        )

        if stale >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping after epoch {epoch}.")
            break

    training_seconds = time.perf_counter() - started

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    final_train = evaluate(model, train_loader, device, loss_fn)
    final_val = evaluate(model, val_loader, device, loss_fn)

    checkpoint_sha = sha256_file(checkpoint_path)

    # Validation predictions.
    prediction_rows = []
    for i, meta in enumerate(val_manifest):
        actual_index = int(final_val["y_true"][i])
        predicted_index = int(final_val["y_pred"][i])
        confidence = float(np.max(final_val["probabilities"][i]))

        prediction_rows.append(
            {
                "filename": meta["filename"],
                "actual_label": LABELS[actual_index],
                "predicted_label": LABELS[predicted_index],
                "correct": int(actual_index == predicted_index),
                "confidence": confidence,
            }
        )

    write_csv(
        eval_dir / "validation_predictions.csv",
        prediction_rows,
        ["filename","actual_label","predicted_label","correct","confidence"],
    )

    # Per-class metrics.
    report = classification_report(
        final_val["y_true"],
        final_val["y_pred"],
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )

    class_rows = []
    for label in LABELS:
        values = report[label]
        class_rows.append(
            {
                "label": label,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1_score": values["f1-score"],
                "support": int(values["support"]),
            }
        )

    write_csv(
        eval_dir / "per_class_metrics.csv",
        class_rows,
        ["label","precision","recall","f1_score","support"],
    )

    # Confusion matrix.
    cm = confusion_matrix(
        final_val["y_true"],
        final_val["y_pred"],
        labels=list(range(len(LABELS))),
    )

    cm_path = eval_dir / "confusion_matrix.csv"
    with cm_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["actual\\predicted", *LABELS])
        for label, row in zip(LABELS, cm):
            writer.writerow([label, *row.tolist()])

    # History.
    history_fields = list(history[0].keys())
    write_csv(
        eval_dir / "training_history.csv",
        history,
        history_fields,
    )
    with (eval_dir / "training_history.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(history, file, indent=2)

    # Current model comparison.
    current_results_path = latest_file(
        CURRENT_TRANSFORMER_RESULTS_ROOT,
        "transformer_results.json",
    )
    current_metrics = None

    if current_results_path is not None:
        with current_results_path.open("r", encoding="utf-8") as file:
            current_data = json.load(file)

        current_metrics = {
            "reference_file": str(current_results_path),
            "accuracy": current_data["metrics"]["validation_accuracy"],
            "macro_precision": current_data["metrics"]["validation_macro_precision"],
            "macro_recall": current_data["metrics"]["validation_macro_recall"],
            "macro_f1": current_data["metrics"]["validation_macro_f1"],
        }

    tuned_metrics = {
        "validation_loss": float(final_val["loss"]),
        "validation_accuracy": float(final_val["accuracy"]),
        "validation_balanced_accuracy": float(final_val["balanced_accuracy"]),
        "validation_macro_precision": float(final_val["macro_precision"]),
        "validation_macro_recall": float(final_val["macro_recall"]),
        "validation_macro_f1": float(final_val["macro_f1"]),
        "validation_weighted_f1": float(final_val["weighted_f1"]),
    }

    comparison = None
    if current_metrics is not None:
        comparison = {
            "current_transformer": current_metrics,
            "tuned_candidate": {
                "accuracy": tuned_metrics["validation_accuracy"],
                "macro_precision": tuned_metrics["validation_macro_precision"],
                "macro_recall": tuned_metrics["validation_macro_recall"],
                "macro_f1": tuned_metrics["validation_macro_f1"],
            },
            "differences_tuned_minus_current": {
                "accuracy": tuned_metrics["validation_accuracy"] - current_metrics["accuracy"],
                "macro_precision": tuned_metrics["validation_macro_precision"] - current_metrics["macro_precision"],
                "macro_recall": tuned_metrics["validation_macro_recall"] - current_metrics["macro_recall"],
                "macro_f1": tuned_metrics["validation_macro_f1"] - current_metrics["macro_f1"],
            },
        }

    result = {
        "phase": "Phase 3E.2 Tuned Transformer Official VALIDATION Confirmation",
        "generated_utc": utc_now(),
        "run_mode": "full_validation_confirmation",
        "data_boundary": {
            "train_used": EXPECTED_TRAIN,
            "official_validation_used": EXPECTED_VALIDATION,
            "test_used": False,
            "classes": len(LABELS),
            "feature_version": FEATURE_VERSION,
            "sequence_shape": [TARGET_FRAMES, FEATURE_WIDTH],
        },
        "candidate_selection_before_validation": {
            "source": "Phase 3E.1 TRAIN-only Optuna 5-fold CV",
            "perfect_cv_trials": [5, 6, 11, 15, 17, 23, 24],
            "chosen_equivalent_configuration_trials": [11, 23, 24],
            "selection_reason": (
                "Trials 11/23/24 independently repeated the same 309,140-parameter "
                "configuration and each achieved mean CV Macro F1=1.0000, std=0.0000. "
                "The 1,142,548-parameter Trial 5 was not preferred because it offered "
                "no primary-metric advantage."
            ),
        },
        "device": {
            "type": device.type,
            "description": device_description,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
        },
        "model": {
            "architecture": "Compact Transformer",
            "parameter_count": int(parameter_count),
            "hyperparameters": {
                "learning_rate": LEARNING_RATE,
                "d_model": D_MODEL,
                "num_heads": NUM_HEADS,
                "num_encoder_layers": NUM_ENCODER_LAYERS,
                "ffn_width": FFN_WIDTH,
                "dropout": DROPOUT,
                "classifier_dropout": CLASSIFIER_DROPOUT,
                "batch_size": BATCH_SIZE,
                "weight_decay": WEIGHT_DECAY,
                "label_smoothing": LABEL_SMOOTHING,
                "random_seed": RANDOM_SEED,
            },
            "best_epoch": int(best_epoch),
            "checkpoint_file": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha,
        },
        "training": {
            "epochs_completed": int(epoch),
            "maximum_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "training_seconds": float(training_seconds),
        },
        "train_metrics_at_selected_checkpoint": {
            "accuracy": float(final_train["accuracy"]),
            "macro_precision": float(final_train["macro_precision"]),
            "macro_recall": float(final_train["macro_recall"]),
            "macro_f1": float(final_train["macro_f1"]),
        },
        "metrics": tuned_metrics,
        "comparison_with_pre_tuning_transformer": comparison,
        "evidence_files": {
            "training_history_csv": str(eval_dir / "training_history.csv"),
            "training_history_json": str(eval_dir / "training_history.json"),
            "validation_predictions_csv": str(eval_dir / "validation_predictions.csv"),
            "per_class_metrics_csv": str(eval_dir / "per_class_metrics.csv"),
            "confusion_matrix_csv": str(eval_dir / "confusion_matrix.csv"),
        },
        "interpretation_rules": [
            "This is the single official VALIDATION confirmation run of the preselected tuned candidate.",
            "TEST is not read or evaluated by this script.",
            "After reviewing this result, select the final Dataset v1 model and freeze it before TEST.",
            "Do not launch another tuning search based on this validation result.",
        ],
    }

    result_path = eval_dir / "tuned_transformer_validation_results.json"
    with result_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print()
    print("=" * 92)
    print("PHASE 3E.2 COMPLETE")
    print("=" * 92)
    print(f"Best epoch               : {best_epoch}")
    print(f"Validation Accuracy      : {final_val['accuracy']:.4f}")
    print(f"Macro Precision          : {final_val['macro_precision']:.4f}")
    print(f"Macro Recall             : {final_val['macro_recall']:.4f}")
    print(f"Macro F1                 : {final_val['macro_f1']:.4f}")
    print()
    print(f"Checkpoint SHA-256:\n{checkpoint_sha}")
    print()
    print(f"Results:\n{result_path}")
    print()
    print("TEST used                : NO")
    print()
    print("STOP HERE. Review this confirmation result before final model freeze.")


if __name__ == "__main__":
    main()
