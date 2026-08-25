from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 4B.1 — Frozen 64-frame TEST Sequence Preparation
# =============================================================================
#
# Purpose
# -------
# Convert the independently audited TEST landmark NPZ files into the exact
# frozen 64 x 258 body-centred representation used for TRAIN and VALIDATION.
#
# Methodological safeguards
# -------------------------
# - Requires FINAL Model v1 freeze.
# - Requires the independent TEST landmark audit to report PASS.
# - Imports the exact frozen Phase 2C.1 source from model_v1_final/source.
# - Verifies the frozen Phase 2C.1 source by SHA-256 before processing.
# - Verifies each TEST landmark NPZ hash against the extraction manifest.
# - Uses the frozen Phase 2C.1 prepare_sequence(), save_sequence() and
#   validate_output() functions directly.
# - Does NOT load the classifier.
# - Does NOT calculate TEST classification metrics.
#
# Expected Dataset v1 TEST behaviour
# ----------------------------------
# TEST landmark clips have 65–70 frames, so all 200 should use deterministic
# uniform downsampling to 64 frames. No padding should occur.
# =============================================================================

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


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

FROZEN_PHASE2C_SOURCE = (
    FINAL_FREEZE_DIR
    / "source"
    / "phase_2c1_prepare_sequences.py"
)

EXPECTED_FROZEN_PHASE2C_SHA256 = (
    "2be2da0949f9383feb9694c68f960799bd0484a312b8421aca386875adc9e3b1"
)

LANDMARK_TEST_DIR = (
    DATASET_DIR
    / "03_landmarks"
    / "test"
)

SEQUENCE_TEST_DIR = (
    DATASET_DIR
    / "04_sequences"
    / "test"
)

LANDMARK_EXTRACTION_REPORT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "landmark_extraction"
    / "test"
)

LANDMARK_AUDIT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "landmark_audit"
    / "test"
)

SEQUENCE_REPORT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "sequence_preparation"
    / "test"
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

EXPECTED_CLASSES = 20
EXPECTED_PER_CLASS = 10
EXPECTED_TOTAL = 200
EXPECTED_TARGET_FRAMES = 64
EXPECTED_FEATURE_WIDTH = 258
EXPECTED_FEATURE_VERSION = "ssl_v1_body_centered_64x258"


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
        "\nTEST SEQUENCE PREPARATION ABORTED\n"
        "=================================\n"
        + message
    )


def latest_file(root: Path, pattern: str):
    candidates = sorted(
        root.glob(pattern),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not candidates:
        fail(
            f"No file matching {pattern!r} found under:\n{root}"
        )

    return candidates[0]


def load_frozen_phase2c():
    if not FROZEN_PHASE2C_SOURCE.exists():
        fail(
            "Frozen Phase 2C.1 source is missing:\n"
            f"{FROZEN_PHASE2C_SOURCE}"
        )

    actual_sha = sha256_file(
        FROZEN_PHASE2C_SOURCE
    )

    if actual_sha != EXPECTED_FROZEN_PHASE2C_SHA256:
        fail(
            "Frozen Phase 2C.1 source SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_FROZEN_PHASE2C_SHA256}\n"
            f"Actual:   {actual_sha}\n\n"
            "Do not prepare TEST with an altered sequence implementation."
        )

    spec = importlib.util.spec_from_file_location(
        "ssl_frozen_phase2c1",
        FROZEN_PHASE2C_SOURCE,
    )

    if spec is None or spec.loader is None:
        fail(
            "Could not create import specification for frozen Phase 2C.1."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    if module.TARGET_FRAMES != EXPECTED_TARGET_FRAMES:
        fail(
            f"Frozen TARGET_FRAMES={module.TARGET_FRAMES}; "
            f"expected {EXPECTED_TARGET_FRAMES}."
        )

    if module.TOTAL_FEATURES != EXPECTED_FEATURE_WIDTH:
        fail(
            f"Frozen feature width={module.TOTAL_FEATURES}; "
            f"expected {EXPECTED_FEATURE_WIDTH}."
        )

    return module, actual_sha


def verify_final_freeze():
    if not FINAL_FREEZE_MANIFEST.exists():
        fail(
            "Final Model v1 freeze manifest is missing:\n"
            f"{FINAL_FREEZE_MANIFEST}"
        )

    with FINAL_FREEZE_MANIFEST.open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(
            file
        )

    if manifest.get("freeze_status") != "FROZEN":
        fail(
            "Final model manifest does not report FROZEN."
        )

    if manifest.get("test_used_before_freeze") is not False:
        fail(
            "Final model manifest does not confirm TEST was unused before freeze."
        )

    selected = manifest.get(
        "selected_model",
        {},
    )

    if selected.get("input_shape") != [
        EXPECTED_TARGET_FRAMES,
        EXPECTED_FEATURE_WIDTH,
    ]:
        fail(
            "Final model frozen input shape does not match 64x258."
        )

    if selected.get("feature_version") != EXPECTED_FEATURE_VERSION:
        fail(
            "Final model frozen feature version mismatch."
        )

    if selected.get("labels") != EXPECTED_LABELS:
        fail(
            "Final model frozen label order mismatch."
        )

    return manifest


def verify_landmark_audit():
    audit_summary_path = latest_file(
        LANDMARK_AUDIT_DIR,
        "test_landmark_audit_summary_*.json",
    )

    with audit_summary_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        audit = json.load(
            file
        )

    if audit.get("final_audit_status") != "PASS":
        fail(
            "Independent TEST landmark audit did not report PASS:\n"
            f"{audit_summary_path}"
        )

    integrity = audit.get(
        "integrity_results",
        {},
    )

    required_zero = [
        "audit_fail_rows",
        "structural_failures",
        "hash_failures",
        "qc_metric_mismatches",
        "duplicate_source_hashes_recomputed",
        "duplicate_output_hashes_recomputed",
        "zero_hand_videos",
        "missing_hand_zero_fill_failures",
    ]

    bad = {
        key: integrity.get(key)
        for key in required_zero
        if int(integrity.get(key, -1)) != 0
    }

    if bad:
        fail(
            "Independent TEST landmark audit has non-zero integrity findings:\n"
            + json.dumps(
                bad,
                indent=2,
            )
        )

    if int(
        integrity.get(
            "audit_pass_rows",
            -1,
        )
    ) != EXPECTED_TOTAL:
        fail(
            "Independent TEST landmark audit did not pass 200/200 outputs."
        )

    return audit_summary_path, audit


def load_extraction_manifest():
    manifest_path = latest_file(
        LANDMARK_EXTRACTION_REPORT_DIR,
        "test_landmark_manifest_*.csv",
    )

    manifest = pd.read_csv(
        manifest_path
    )

    if len(manifest) != EXPECTED_TOTAL:
        fail(
            f"Expected {EXPECTED_TOTAL} extraction-manifest rows, "
            f"found {len(manifest)}."
        )

    required = {
        "sign",
        "output_npz",
        "output_sha256",
        "status",
        "decoded_frames",
    }

    missing = sorted(
        required - set(
            manifest.columns
        )
    )

    if missing:
        fail(
            "Extraction manifest missing columns:\n"
            + "\n".join(
                missing
            )
        )

    return manifest_path, manifest


def validate_landmark_inventory(
    frozen,
    manifest,
):
    items = frozen.list_landmark_files(
        LANDMARK_TEST_DIR
    )

    if len(items) != EXPECTED_TOTAL:
        fail(
            f"Expected {EXPECTED_TOTAL} TEST landmark NPZ files, "
            f"found {len(items)}."
        )

    class_counts = Counter(
        sign
        for sign, _
        in items
    )

    if sorted(
        class_counts.keys()
    ) != sorted(
        EXPECTED_LABELS
    ):
        fail(
            "TEST landmark class set does not match frozen labels."
        )

    wrong_counts = {
        label: count
        for label, count
        in class_counts.items()
        if count != EXPECTED_PER_CLASS
    }

    if wrong_counts:
        fail(
            "TEST landmark class counts are not 10 each:\n"
            + json.dumps(
                wrong_counts,
                indent=2,
            )
        )

    manifest_by_output = {
        str(row["output_npz"]).replace("\\", "/"):
            row
        for _, row
        in manifest.iterrows()
    }

    for sign, path in items:
        relative = (
            path
            .relative_to(
                DATASET_DIR
            )
            .as_posix()
        )

        if relative not in manifest_by_output:
            fail(
                "TEST landmark NPZ is not represented in extraction manifest:\n"
                f"{relative}"
            )

        expected_hash = str(
            manifest_by_output[
                relative
            ][
                "output_sha256"
            ]
        )

        actual_hash = sha256_file(
            path
        )

        if actual_hash != expected_hash:
            fail(
                "Audited TEST landmark NPZ SHA-256 mismatch:\n"
                f"{relative}\n"
                f"Expected: {expected_hash}\n"
                f"Actual:   {actual_hash}"
            )

    return items, class_counts


def existing_sequence_outputs():
    if not SEQUENCE_TEST_DIR.exists():
        return []

    return sorted(
        SEQUENCE_TEST_DIR.rglob(
            "*.npz"
        )
    )


def main():
    print("=" * 92)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 4B.1 — FROZEN 64-FRAME TEST SEQUENCE PREPARATION")
    print("=" * 92)
    print()

    freeze_manifest = verify_final_freeze()
    audit_summary_path, audit = verify_landmark_audit()
    extraction_manifest_path, extraction_manifest = (
        load_extraction_manifest()
    )

    frozen, phase2c_sha = load_frozen_phase2c()

    items, class_counts = validate_landmark_inventory(
        frozen,
        extraction_manifest,
    )

    existing = existing_sequence_outputs()

    if existing:
        fail(
            f"Found {len(existing)} existing TEST sequence NPZ files under:\n"
            f"{SEQUENCE_TEST_DIR}\n\n"
            "For the formal first TEST sequence-preparation run this directory "
            "must be empty/nonexistent. Do not silently mix runs."
        )

    SEQUENCE_TEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    SEQUENCE_REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    manifest_path = (
        SEQUENCE_REPORT_DIR
        / f"test_sequence_manifest_{stamp}.csv"
    )

    summary_path = (
        SEQUENCE_REPORT_DIR
        / f"test_sequence_summary_{stamp}.json"
    )

    print(
        "Final Model v1 freeze     : VERIFIED"
    )
    print(
        "Independent landmark audit: PASS"
    )
    print(
        "Frozen Phase 2C.1 SHA-256 : "
        f"{phase2c_sha}"
    )
    print(
        "TEST landmark files       : "
        f"{len(items)}"
    )
    print(
        "Classes                   : "
        f"{len(class_counts)}"
    )
    print(
        "Target frames             : "
        f"{frozen.TARGET_FRAMES}"
    )
    print(
        "Feature width             : "
        f"{frozen.TOTAL_FEATURES}"
    )
    print(
        "Normalization             : shoulder midpoint + shoulder width"
    )
    print(
        "Presence masks in features: NO"
    )
    print(
        "Classifier inference      : NO"
    )
    print(
        "TEST classification metrics: NO"
    )
    print()

    rows = []

    success_count = 0
    error_count = 0
    exact_count = 0
    downsampled_count = 0
    padded_count = 0

    source_frame_counts = []
    output_hashes = []

    for number, (
        sign,
        source_path,
    ) in enumerate(
        items,
        start=1,
    ):
        relative_source = (
            source_path
            .relative_to(
                DATASET_DIR
            )
            .as_posix()
        )

        output_path = (
            SEQUENCE_TEST_DIR
            / sign
            / source_path.name
        )

        print(
            f"[{number:03d}/{len(items):03d}] "
            f"{sign:<20} "
            f"{source_path.name}",
            end=" ",
            flush=True,
        )

        try:
            source_hash = sha256_file(
                source_path
            )

            prepared = frozen.prepare_sequence(
                source_path
            )

            frozen.save_sequence(
                output_path,
                sign,
                relative_source,
                prepared,
            )

            validation = frozen.validate_output(
                output_path,
                sign,
            )

            output_hash = sha256_file(
                output_path
            )

            output_hashes.append(
                output_hash
            )

            sampling_mode = prepared[
                "sampling_mode"
            ]

            source_frame_count = int(
                prepared[
                    "source_frame_count"
                ]
            )

            source_frame_counts.append(
                source_frame_count
            )

            if sampling_mode == "exact":
                exact_count += 1
            elif sampling_mode == "uniform_downsample":
                downsampled_count += 1
            elif sampling_mode == "repeat_last_padding":
                padded_count += 1

            rows.append(
                {
                    "split": "test",
                    "sign": sign,
                    "source_npz": relative_source,
                    "output_npz": (
                        output_path
                        .relative_to(
                            DATASET_DIR
                        )
                        .as_posix()
                    ),
                    "source_sha256": source_hash,
                    "output_sha256": output_hash,
                    "source_frame_count": source_frame_count,
                    "sampling_mode": sampling_mode,
                    "target_frames": frozen.TARGET_FRAMES,
                    "feature_width": frozen.TOTAL_FEATURES,
                    "valid_temporal_frames": validation[
                        "valid_temporal_frames"
                    ],
                    "feature_shape": validation[
                        "feature_shape"
                    ],
                    "mask_shape": validation[
                        "mask_shape"
                    ],
                    "status": "PASS",
                    "error": "",
                }
            )

            success_count += 1

            print(
                "PASS | "
                f"source={source_frame_count} | "
                f"mode={sampling_mode} | "
                f"out={validation['feature_shape']}"
            )

        except Exception as exc:
            error_count += 1

            rows.append(
                {
                    "split": "test",
                    "sign": sign,
                    "source_npz": relative_source,
                    "output_npz": (
                        output_path
                        .relative_to(
                            DATASET_DIR
                        )
                        .as_posix()
                    ),
                    "source_sha256": "",
                    "output_sha256": "",
                    "source_frame_count": "",
                    "sampling_mode": "",
                    "target_frames": frozen.TARGET_FRAMES,
                    "feature_width": frozen.TOTAL_FEATURES,
                    "valid_temporal_frames": "",
                    "feature_shape": "",
                    "mask_shape": "",
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

            print(
                "ERROR - "
                f"{type(exc).__name__}: {exc}"
            )

    fieldnames = [
        "split",
        "sign",
        "source_npz",
        "output_npz",
        "source_sha256",
        "output_sha256",
        "source_frame_count",
        "sampling_mode",
        "target_frames",
        "feature_width",
        "valid_temporal_frames",
        "feature_shape",
        "mask_shape",
        "status",
        "error",
    ]

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            rows
        )

    duplicate_output_hashes = (
        len(output_hashes)
        - len(
            set(
                output_hashes
            )
        )
    )

    if source_frame_counts:
        frame_stats = {
            "minimum": int(
                min(
                    source_frame_counts
                )
            ),
            "maximum": int(
                max(
                    source_frame_counts
                )
            ),
            "mean": float(
                np.mean(
                    source_frame_counts
                )
            ),
            "median": float(
                np.median(
                    source_frame_counts
                )
            ),
        }
    else:
        frame_stats = {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
        }

    final_status = (
        "PASS"
        if (
            success_count == EXPECTED_TOTAL
            and error_count == 0
            and exact_count == 0
            and downsampled_count == EXPECTED_TOTAL
            and padded_count == 0
            and duplicate_output_hashes == 0
        )
        else "FAIL"
    )

    summary = {
        "phase":
            "Phase 4B.1 Frozen 64-frame TEST Sequence Preparation",

        "generated_utc":
            utc_now(),

        "dataset_version":
            "Dataset v1",

        "split":
            "test",

        "final_model_freeze_verified":
            True,

        "independent_test_landmark_audit_verified":
            True,

        "input_evidence": {
            "final_model_freeze_manifest":
                str(
                    FINAL_FREEZE_MANIFEST
                ),
            "test_landmark_audit_summary":
                str(
                    audit_summary_path
                ),
            "test_landmark_extraction_manifest":
                str(
                    extraction_manifest_path
                ),
        },

        "frozen_phase2c_source": {
            "path":
                str(
                    FROZEN_PHASE2C_SOURCE
                ),
            "sha256":
                phase2c_sha,
        },

        "selected_model_checkpoint_sha256":
            (
                freeze_manifest
                .get(
                    "selected_model",
                    {}
                )
                .get(
                    "checkpoint_sha256"
                )
            ),

        "classifier_inference_performed":
            False,

        "test_classification_metrics_calculated":
            False,

        "representation": {
            "target_frames":
                frozen.TARGET_FRAMES,
            "feature_width":
                frozen.TOTAL_FEATURES,
            "feature_version":
                EXPECTED_FEATURE_VERSION,
            "normalization":
                (
                    "shoulder midpoint xyz centre + 2D shoulder width scale; "
                    "pose visibility unchanged; missing hands zero; "
                    "presence masks saved separately"
                ),
            "temporal_sampling":
                (
                    "deterministic uniform whole-sequence downsampling to 64 "
                    "when source >64; exact retention at 64; repeat-last "
                    "padding only as future fallback"
                ),
            "presence_masks_concatenated":
                False,
        },

        "inventory": {
            "classes":
                len(
                    class_counts
                ),
            "expected_classes":
                EXPECTED_CLASSES,
            "expected_per_class":
                EXPECTED_PER_CLASS,
            "sequences_expected":
                EXPECTED_TOTAL,
            "sequences_prepared":
                success_count,
            "errors":
                error_count,
            "class_counts":
                dict(
                    sorted(
                        class_counts.items()
                    )
                ),
        },

        "sampling_results": {
            "exact_64":
                exact_count,
            "uniform_downsample":
                downsampled_count,
            "repeat_last_padding":
                padded_count,
            "source_frame_statistics":
                frame_stats,
        },

        "integrity": {
            "duplicate_output_hashes":
                duplicate_output_hashes,
        },

        "final_preparation_status":
            final_status,

        "decision": (
            "Frozen TEST sequence preparation passed. Proceed to independent "
            "TEST sequence audit before any classifier inference."
            if final_status == "PASS"
            else
            "TEST sequence preparation did not pass. Do not evaluate the "
            "classifier until resolved."
        ),

        "evidence_files": {
            "manifest_csv":
                str(
                    manifest_path
                ),
            "summary_json":
                str(
                    summary_path
                ),
        },
    }

    with summary_path.open(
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
    print("=" * 92)
    print("PHASE 4B.1 TEST SEQUENCE PREPARATION COMPLETE")
    print("=" * 92)
    print(
        f"Sequences prepared        : {success_count}/{EXPECTED_TOTAL}"
    )
    print(
        f"Errors                    : {error_count}"
    )
    print(
        f"Exact 64-frame            : {exact_count}"
    )
    print(
        f"Uniform downsampled       : {downsampled_count}"
    )
    print(
        f"Padded                    : {padded_count}"
    )
    print(
        f"Duplicate output hashes   : {duplicate_output_hashes}"
    )
    print(
        f"Final preparation status  : {final_status}"
    )
    print()
    print(
        "Classifier inference      : NO"
    )
    print(
        "TEST classification metrics: NO"
    )
    print()
    print(
        f"Manifest:\n{manifest_path}"
    )
    print()
    print(
        f"Summary:\n{summary_path}"
    )
    print()
    print("STOP HERE.")
    print(
        "Next: independent TEST sequence audit. "
        "Do not run the classifier yet."
    )


if __name__ == "__main__":
    main()
