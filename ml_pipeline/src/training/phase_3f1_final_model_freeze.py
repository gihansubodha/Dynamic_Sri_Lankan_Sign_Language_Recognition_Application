from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 3F.1 — FINAL Model v1 Freeze After Hyperparameter Optimization
# =============================================================================
#
# Decision already established BEFORE TEST:
#   - Model family: Compact Transformer
#   - Hyperparameter tuning was performed using TRAIN-only 5-fold CV.
#   - One tuned candidate was then confirmed on the official VALIDATION split.
#   - The tuned candidate underperformed the original Transformer.
#   - Therefore the ORIGINAL pre-tuning Transformer is retained as final Model v1.
#
# This script verifies and freezes that decision WITHOUT reading TEST.
# =============================================================================

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

ORIGINAL_RESULTS_ROOT = (
    DATASET_DIR / "07_evaluation" / "temporal" / "transformer" / "transformer_full"
)
TUNED_RESULTS_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "temporal"
    / "transformer"
    / "transformer_tuned_validation_confirmation"
)
TUNING_ROOT = (
    DATASET_DIR
    / "07_evaluation"
    / "temporal"
    / "transformer"
    / "hyperparameter_tuning"
    / "transformer_tuning_full"
)

LABELS_PATH = DATASET_DIR / "05_metadata" / "labels_v1.json"

FREEZE_ROOT = DATASET_DIR / "06_models" / "frozen" / "model_v1_final"

EXPECTED_LABELS = [
    "Again","Ayubowan","Baby","Dont_Know","Food","Help","How_are_you","How_many",
    "How_much","I","One","Police","Problem","Road","Small","Thank_you","Time",
    "Where","Wrong","You",
]

ORIGINAL_EXPECTED = {
    "checkpoint_sha256":
        "7ee1e7cec70738aa20fc9af3b0b732f39875fe35cbc3679d7f85cc2e6b5f2f79",
    "best_epoch": 18,
    "parameter_count": 309140,
    "validation_accuracy": 0.885,
    "validation_macro_precision": 0.912697,
    "validation_macro_recall": 0.885,
    "validation_macro_f1": 0.876836,
}

TUNED_EXPECTED = {
    "validation_accuracy": 0.855,
    "validation_macro_precision": 0.9047093837535014,
    "validation_macro_recall": 0.855,
    "validation_macro_f1": 0.8355348404032614,
}

FEATURE_VERSION = "ssl_v1_body_centered_64x258"
INPUT_SHAPE = [64, 258]


def fail(message: str):
    raise SystemExit(
        "\nFINAL FREEZE ABORTED\n"
        "====================\n"
        f"{message}\n\n"
        "No final frozen model was created/modified."
    )


def sha256_file(path: Path, chunk_size=1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def latest_file(root: Path, filename: str) -> Path:
    candidates = sorted(
        root.glob(f"*/{filename}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        fail(f"Could not find {filename} under:\n{root}")
    return candidates[0]


def close(actual, expected, field, tol=1e-6):
    if actual is None or abs(float(actual) - float(expected)) > tol:
        fail(
            f"Mismatch for {field}\n"
            f"Expected: {expected}\n"
            f"Actual:   {actual}"
        )


def copy_file(source: Path, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {
        "filename": destination.name,
        "source_path": str(source),
        "frozen_path": str(destination),
        "size_bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
    }


def parse_labels(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return [str(x) for x in data]

    if isinstance(data, dict):
        if isinstance(data.get("labels"), list):
            return [str(x) for x in data["labels"]]
        if isinstance(data.get("classes"), list):
            return [str(x) for x in data["classes"]]
        if isinstance(data.get("label_to_index"), dict):
            pairs = sorted(
                (int(index), label)
                for label, index in data["label_to_index"].items()
            )
            return [str(label) for _, label in pairs]

    fail("Could not interpret labels_v1.json structure.")


def main():
    print("=" * 94)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 3F.1 — FINAL MODEL v1 FREEZE")
    print("=" * 94)
    print("TEST access: NONE")
    print()

    if FREEZE_ROOT.exists():
        manifest = FREEZE_ROOT / "FINAL_MODEL_V1_MANIFEST.json"
        if manifest.exists():
            print("FINAL MODEL v1 IS ALREADY FROZEN.")
            print(f"\n{FREEZE_ROOT}")
            print("\nNo files were overwritten.")
            return
        fail(f"Freeze directory exists without final manifest:\n{FREEZE_ROOT}")

    # -------------------------------------------------------------------------
    # Original Transformer evidence
    # -------------------------------------------------------------------------
    original_results_path = latest_file(
        ORIGINAL_RESULTS_ROOT,
        "transformer_results.json",
    )
    with original_results_path.open("r", encoding="utf-8") as file:
        original = json.load(file)

    if original.get("run_mode") != "full":
        fail("Original Transformer result is not a full run.")

    if bool(original.get("dataset", {}).get("test_used")):
        fail("Original Transformer result reports TEST was used.")

    if original.get("input", {}).get("feature_version") != FEATURE_VERSION:
        fail("Original Transformer feature version mismatch.")

    if original.get("input", {}).get("sequence_shape") != INPUT_SHAPE:
        fail("Original Transformer input-shape mismatch.")

    if original.get("dataset", {}).get("labels") != EXPECTED_LABELS:
        fail("Original Transformer class order mismatch.")

    original_metrics = original.get("metrics", {})
    for key in (
        "validation_accuracy",
        "validation_macro_precision",
        "validation_macro_recall",
        "validation_macro_f1",
    ):
        close(
            original_metrics.get(key),
            ORIGINAL_EXPECTED[key],
            f"original.{key}",
        )

    original_model = original.get("model", {})
    original_training = original.get("training", {})

    if int(original_model.get("parameter_count", -1)) != ORIGINAL_EXPECTED["parameter_count"]:
        fail("Original Transformer parameter count mismatch.")

    if int(original_training.get("best_epoch", -1)) != ORIGINAL_EXPECTED["best_epoch"]:
        fail("Original Transformer selected epoch mismatch.")

    original_checkpoint = Path(original_model.get("checkpoint_file", ""))
    if not original_checkpoint.exists():
        fail(f"Original selected checkpoint is missing:\n{original_checkpoint}")

    original_checkpoint_sha = sha256_file(original_checkpoint)
    if original_checkpoint_sha != ORIGINAL_EXPECTED["checkpoint_sha256"]:
        fail(
            "Original checkpoint SHA-256 mismatch.\n"
            f"Expected: {ORIGINAL_EXPECTED['checkpoint_sha256']}\n"
            f"Actual:   {original_checkpoint_sha}"
        )

    # -------------------------------------------------------------------------
    # Tuned confirmation evidence
    # -------------------------------------------------------------------------
    tuned_results_path = latest_file(
        TUNED_RESULTS_ROOT,
        "tuned_transformer_validation_results.json",
    )
    with tuned_results_path.open("r", encoding="utf-8") as file:
        tuned = json.load(file)

    if bool(tuned.get("data_boundary", {}).get("test_used")):
        fail("Tuned validation-confirmation result reports TEST was used.")

    tuned_metrics = tuned.get("metrics", {})
    for key in (
        "validation_accuracy",
        "validation_macro_precision",
        "validation_macro_recall",
        "validation_macro_f1",
    ):
        close(
            tuned_metrics.get(key),
            TUNED_EXPECTED[key],
            f"tuned.{key}",
        )

    # Enforce the predeclared decision rule:
    # retain original when tuned confirmation does not improve Macro F1.
    if float(tuned_metrics["validation_macro_f1"]) > float(
        original_metrics["validation_macro_f1"]
    ):
        fail(
            "Tuned candidate actually exceeds original Macro F1. "
            "This freeze script is intentionally designed for the observed "
            "decision and must not silently freeze the wrong model."
        )

    # -------------------------------------------------------------------------
    # Optional tuning evidence
    # -------------------------------------------------------------------------
    tuning_summary_path = None
    best_hparams_path = None

    try:
        tuning_summary_path = latest_file(TUNING_ROOT, "tuning_summary.json")
        best_hparams_path = latest_file(TUNING_ROOT, "best_hyperparameters.json")
    except SystemExit:
        tuning_summary_path = None
        best_hparams_path = None

    # -------------------------------------------------------------------------
    # Required labels
    # -------------------------------------------------------------------------
    if not LABELS_PATH.exists():
        fail(f"Missing labels file:\n{LABELS_PATH}")

    labels = parse_labels(LABELS_PATH)
    if labels != EXPECTED_LABELS:
        fail("labels_v1.json does not match the frozen 20-class order.")

    # -------------------------------------------------------------------------
    # Freeze
    # -------------------------------------------------------------------------
    FREEZE_ROOT.mkdir(parents=True, exist_ok=False)

    copied = []

    try:
        copied.append(
            copy_file(
                original_checkpoint,
                FREEZE_ROOT / "best_transformer_model_v1.pt",
            )
        )
        copied.append(
            copy_file(
                LABELS_PATH,
                FREEZE_ROOT / "labels_v1.json",
            )
        )
        copied.append(
            copy_file(
                original_results_path,
                FREEZE_ROOT / "selected_original_transformer_results.json",
            )
        )
        copied.append(
            copy_file(
                tuned_results_path,
                FREEZE_ROOT / "rejected_tuned_candidate_results.json",
            )
        )

        if tuning_summary_path is not None:
            copied.append(
                copy_file(
                    tuning_summary_path,
                    FREEZE_ROOT / "hyperparameter_tuning_summary.json",
                )
            )

        if best_hparams_path is not None:
            copied.append(
                copy_file(
                    best_hparams_path,
                    FREEZE_ROOT / "optuna_reported_best_hyperparameters.json",
                )
            )

        # Copy key source scripts if present.
        source_candidates = [
            ML_PIPELINE_DIR / "src" / "preprocessing" / "phase_2b1_extract_landmarks.py",
            ML_PIPELINE_DIR / "src" / "preprocessing" / "phase_2c1_prepare_sequences.py",
            ML_PIPELINE_DIR / "src" / "training" / "phase_3d1_transformer_temporal_model.py",
            ML_PIPELINE_DIR / "src" / "training" / "phase_3e1_transformer_optuna_tuning.py",
            ML_PIPELINE_DIR / "src" / "training" / "phase_3e2_tuned_transformer_validation_confirmation.py",
        ]

        for source in source_candidates:
            if source.exists():
                copied.append(
                    copy_file(
                        source,
                        FREEZE_ROOT / "source" / source.name,
                    )
                )

        frozen_checkpoint = FREEZE_ROOT / "best_transformer_model_v1.pt"
        frozen_sha = sha256_file(frozen_checkpoint)

        if frozen_sha != ORIGINAL_EXPECTED["checkpoint_sha256"]:
            fail("Frozen checkpoint hash changed during copy.")

        accuracy_delta = (
            float(tuned_metrics["validation_accuracy"])
            - float(original_metrics["validation_accuracy"])
        )
        precision_delta = (
            float(tuned_metrics["validation_macro_precision"])
            - float(original_metrics["validation_macro_precision"])
        )
        recall_delta = (
            float(tuned_metrics["validation_macro_recall"])
            - float(original_metrics["validation_macro_recall"])
        )
        f1_delta = (
            float(tuned_metrics["validation_macro_f1"])
            - float(original_metrics["validation_macro_f1"])
        )

        manifest = {
            "freeze_name": "Sinhala Sign Language Model v1 — Final",
            "freeze_status": "FROZEN",
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "test_used_before_freeze": False,

            "selection_decision": {
                "selected_model": "Original pre-tuning Compact Transformer",
                "selected_reason": (
                    "The TRAIN-only Optuna search produced several perfect internal "
                    "CV configurations. The preselected tuned candidate was then "
                    "evaluated once on official VALIDATION and underperformed the "
                    "original Transformer. Therefore the original Transformer is "
                    "retained according to the predeclared validation decision rule."
                ),
                "tuned_candidate_status": "REJECTED",
            },

            "selected_model": {
                "architecture": "Compact Transformer",
                "input_shape": INPUT_SHAPE,
                "feature_version": FEATURE_VERSION,
                "parameter_count": ORIGINAL_EXPECTED["parameter_count"],
                "selected_epoch": ORIGINAL_EXPECTED["best_epoch"],
                "checkpoint_file": "best_transformer_model_v1.pt",
                "checkpoint_sha256": ORIGINAL_EXPECTED["checkpoint_sha256"],
                "labels": EXPECTED_LABELS,
                "validation_metrics": {
                    "accuracy": ORIGINAL_EXPECTED["validation_accuracy"],
                    "macro_precision": ORIGINAL_EXPECTED["validation_macro_precision"],
                    "macro_recall": ORIGINAL_EXPECTED["validation_macro_recall"],
                    "macro_f1": ORIGINAL_EXPECTED["validation_macro_f1"],
                },
            },

            "tuned_candidate_confirmation": {
                "status": "REJECTED",
                "validation_metrics": {
                    "accuracy": TUNED_EXPECTED["validation_accuracy"],
                    "macro_precision": TUNED_EXPECTED["validation_macro_precision"],
                    "macro_recall": TUNED_EXPECTED["validation_macro_recall"],
                    "macro_f1": TUNED_EXPECTED["validation_macro_f1"],
                },
                "differences_tuned_minus_selected": {
                    "accuracy": accuracy_delta,
                    "macro_precision": precision_delta,
                    "macro_recall": recall_delta,
                    "macro_f1": f1_delta,
                },
            },

            "development_boundary": {
                "train_videos": 600,
                "validation_videos": 200,
                "test_videos": 200,
                "test_used_for_architecture_selection": False,
                "test_used_for_hyperparameter_tuning": False,
                "test_used_for_validation_confirmation": False,
                "test_preprocessed_at_final_freeze": False,
                "test_evaluated_at_final_freeze": False,
            },

            "post_freeze_rules": [
                "Do not retrain, retune or replace Model v1 using Dataset v1 TEST.",
                "Apply the exact frozen preprocessing contract to TEST.",
                "Audit TEST landmarks and 64-frame sequences before inference.",
                "Evaluate the frozen Model v1 on TEST once.",
                "Do not use the TEST result to revise Model v1.",
                "Any later improvements require a separately versioned future model/dataset experiment.",
            ],

            "frozen_files": copied,
        }

        manifest_path = FREEZE_ROOT / "FINAL_MODEL_V1_MANIFEST.json"
        with manifest_path.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2, ensure_ascii=False)

        # Hash inventory.
        files = sorted(
            [p for p in FREEZE_ROOT.rglob("*") if p.is_file()],
            key=lambda p: str(p).lower(),
        )

        rows = []
        for path in files:
            rows.append(
                {
                    "relative_path": str(path.relative_to(FREEZE_ROOT)),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )

        hash_csv = FREEZE_ROOT / "FINAL_MODEL_V1_SHA256.csv"
        with hash_csv.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["relative_path","size_bytes","sha256"],
            )
            writer.writeheader()
            writer.writerows(rows)

        declaration = f"""SINHALA SIGN LANGUAGE APP — FINAL MODEL v1 FREEZE
================================================================

STATUS: FROZEN

Selected model:
  Original pre-tuning Compact Transformer

Selected checkpoint:
  Epoch 18

Checkpoint SHA-256:
  {ORIGINAL_EXPECTED['checkpoint_sha256']}

Selected official VALIDATION performance:
  Accuracy        : {ORIGINAL_EXPECTED['validation_accuracy']:.4f}
  Macro Precision : {ORIGINAL_EXPECTED['validation_macro_precision']:.6f}
  Macro Recall    : {ORIGINAL_EXPECTED['validation_macro_recall']:.4f}
  Macro F1        : {ORIGINAL_EXPECTED['validation_macro_f1']:.6f}

Tuned candidate confirmation:
  Accuracy        : {TUNED_EXPECTED['validation_accuracy']:.4f}
  Macro Precision : {TUNED_EXPECTED['validation_macro_precision']:.6f}
  Macro Recall    : {TUNED_EXPECTED['validation_macro_recall']:.4f}
  Macro F1        : {TUNED_EXPECTED['validation_macro_f1']:.6f}

Decision:
  Tuned candidate rejected because official VALIDATION Macro F1 decreased by
  {f1_delta:.6f}. The original Transformer remains final Model v1.

TEST used before freeze: NO

NEXT:
  Frozen TEST preprocessing -> independent integrity audits -> ONE final TEST evaluation.
"""
        (FREEZE_ROOT / "FINAL_MODEL_V1_FROZEN.txt").write_text(
            declaration,
            encoding="utf-8",
        )

    except Exception:
        if FREEZE_ROOT.exists():
            shutil.rmtree(FREEZE_ROOT, ignore_errors=True)
        raise

    print("FINAL FREEZE VERIFICATION : PASS")
    print("FINAL MODEL v1 STATUS     : FROZEN")
    print("Selected model            : Original pre-tuning Compact Transformer")
    print("Selected epoch            : 18")
    print("Validation Accuracy       : 88.50%")
    print("Macro Precision           : 91.27%")
    print("Macro Recall              : 88.50%")
    print("Macro F1                  : 87.68%")
    print()
    print("Tuned candidate           : REJECTED")
    print("Tuned Validation Accuracy : 85.50%")
    print("Tuned Macro F1            : 83.55%")
    print()
    print("TEST used                 : NO")
    print()
    print(f"Frozen directory:\n{FREEZE_ROOT}")
    print()
    print("NEXT:")
    print(
        "Frozen TEST landmark extraction -> independent landmark audit -> "
        "frozen 64-frame sequence preparation -> independent sequence audit -> "
        "ONE final TEST evaluation."
    )


if __name__ == "__main__":
    main()
