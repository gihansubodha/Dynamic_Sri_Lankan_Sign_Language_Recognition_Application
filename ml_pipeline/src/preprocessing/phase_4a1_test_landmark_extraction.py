from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 4A.1 — FINAL TEST Landmark Extraction
# =============================================================================
#
# This script processes the 200 TEST videos only AFTER final Model v1 freeze.
#
# IMPORTANT DESIGN:
#   - It DOES NOT reimplement MediaPipe extraction.
#   - It imports the exact Phase 2B.1 source frozen inside model_v1_final.
#   - It verifies that frozen source by SHA-256 before processing.
#   - Therefore TEST uses the same feature ordering, MediaPipe thresholds,
#     missing-landmark rules, masks and VIDEO-mode tracking implementation
#     already used for TRAIN and VALIDATION.
#
# TEST is still NOT evaluated by the classifier here.
# This stage only creates raw TEST landmark NPZ files and QC evidence.
# =============================================================================

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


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

FROZEN_PHASE2B_SOURCE = (
    FINAL_FREEZE_DIR
    / "source"
    / "phase_2b1_extract_landmarks.py"
)

EXPECTED_FROZEN_PHASE2B_SHA256 = (
    "442078da385aa6a5e9fcd6e9d98328a7a1c9a8e6fa6debc16c57750f23129341"
)

# The frozen Phase 2B source computes MODEL_PATH relative to its own file.
# Because that source is now stored inside model_v1_final/source for audit
# purposes, its original relative path would incorrectly point inside the
# freeze folder. We therefore bind its path globals back to the canonical
# project locations used when TRAIN and VALIDATION were processed.
CANONICAL_MEDIAPIPE_MODEL = (
    ML_PIPELINE_DIR
    / "models"
    / "mediapipe"
    / "holistic_landmarker.task"
)

# SHA-256 of the exact holistic_landmarker.task preserved in the pre-freeze
# project evidence (part2 archive). This prevents silent model-asset drift.
EXPECTED_MEDIAPIPE_MODEL_SHA256 = (
    "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"
)

RAW_TEST_DIR = (
    DATASET_DIR
    / "01_raw_videos"
    / "test"
)

LANDMARK_TEST_DIR = (
    DATASET_DIR
    / "03_landmarks"
    / "test"
)

REPORT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "landmark_extraction"
    / "test"
)

EXPECTED_CLASSES = 20
EXPECTED_PER_CLASS = 10
EXPECTED_TOTAL = 200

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


def utc_now_iso():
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
        "\nTEST LANDMARK EXTRACTION ABORTED\n"
        "================================\n"
        + message
    )


def load_frozen_phase2b():
    if not FROZEN_PHASE2B_SOURCE.exists():
        fail(
            "Frozen Phase 2B.1 source not found:\n"
            f"{FROZEN_PHASE2B_SOURCE}"
        )

    actual_sha = sha256_file(
        FROZEN_PHASE2B_SOURCE
    )

    if actual_sha != EXPECTED_FROZEN_PHASE2B_SHA256:
        fail(
            "Frozen Phase 2B.1 source SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_FROZEN_PHASE2B_SHA256}\n"
            f"Actual:   {actual_sha}\n\n"
            "Do not process TEST with an altered preprocessing implementation."
        )

    spec = importlib.util.spec_from_file_location(
        "ssl_frozen_phase2b1",
        FROZEN_PHASE2B_SOURCE,
    )

    if spec is None or spec.loader is None:
        fail(
            "Could not create import specification for frozen Phase 2B.1 source."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    # Rebind only path globals. The extraction functions/thresholds/feature
    # logic remain exactly those of the verified frozen Phase 2B.1 source.
    module.ML_PIPELINE_DIR = ML_PIPELINE_DIR
    module.CODES_DIR = CODES_DIR
    module.DATASET_DIR = DATASET_DIR
    module.MODEL_PATH = CANONICAL_MEDIAPIPE_MODEL

    if not module.MODEL_PATH.exists():
        fail(
            "Canonical MediaPipe model asset is missing:\n"
            f"{module.MODEL_PATH}"
        )

    model_asset_sha = sha256_file(
        module.MODEL_PATH
    )

    if model_asset_sha != EXPECTED_MEDIAPIPE_MODEL_SHA256:
        fail(
            "MediaPipe holistic_landmarker.task SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_MEDIAPIPE_MODEL_SHA256}\n"
            f"Actual:   {model_asset_sha}\n\n"
            "Do not process TEST with a different MediaPipe model asset."
        )

    module.FROZEN_MODEL_ASSET_SHA256 = model_asset_sha

    return module, actual_sha


def verify_final_freeze():
    if not FINAL_FREEZE_MANIFEST.exists():
        fail(
            "Final Model v1 freeze manifest not found:\n"
            f"{FINAL_FREEZE_MANIFEST}\n\n"
            "TEST must not be processed before final model freeze."
        )

    with FINAL_FREEZE_MANIFEST.open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(
            file
        )

    if manifest.get(
        "freeze_status"
    ) != "FROZEN":
        fail(
            "FINAL_MODEL_V1_MANIFEST.json does not report FROZEN status."
        )

    if manifest.get(
        "test_used_before_freeze"
    ) is not False:
        fail(
            "Final freeze manifest does not confirm TEST was unused before freeze."
        )

    labels = (
        manifest
        .get(
            "selected_model",
            {},
        )
        .get(
            "labels"
        )
    )

    if labels != EXPECTED_LABELS:
        fail(
            "Final frozen label order does not match expected Dataset v1 order."
        )

    return manifest


def validate_test_inventory(
    frozen,
):
    if not RAW_TEST_DIR.exists():
        fail(
            "Raw TEST directory not found:\n"
            f"{RAW_TEST_DIR}"
        )

    videos = frozen.list_videos(
        RAW_TEST_DIR
    )

    class_counts = {}

    for sign, _ in videos:
        class_counts[sign] = (
            class_counts.get(
                sign,
                0,
            )
            + 1
        )

    if len(videos) != EXPECTED_TOTAL:
        fail(
            f"Expected {EXPECTED_TOTAL} TEST videos, "
            f"found {len(videos)}."
        )

    if sorted(
        class_counts.keys()
    ) != sorted(
        EXPECTED_LABELS
    ):
        fail(
            "TEST class names do not match the frozen 20-class label set."
        )

    wrong_counts = {
        sign: count
        for sign, count
        in class_counts.items()
        if count != EXPECTED_PER_CLASS
    }

    if wrong_counts:
        fail(
            "TEST is not balanced at 10 clips/class:\n"
            + json.dumps(
                wrong_counts,
                indent=2,
            )
        )

    return videos, class_counts


def existing_test_outputs():
    if not LANDMARK_TEST_DIR.exists():
        return []

    return sorted(
        LANDMARK_TEST_DIR.rglob(
            "*.npz"
        )
    )


def write_manifest_csv(
    frozen,
    path: Path,
    rows,
):
    # Reuse exact frozen field order/writer.
    frozen.write_manifest_csv(
        path,
        rows,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract MediaPipe Holistic landmarks from the FINAL TEST split "
            "using the exact frozen Phase 2B.1 implementation."
        )
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume an interrupted TEST extraction by validating and skipping "
            "existing NPZ outputs. Do not use this for ordinary first execution."
        ),
    )

    args = parser.parse_args()

    print("=" * 84)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 4A.1 — FINAL TEST LANDMARK EXTRACTION")
    print("=" * 84)
    print()

    freeze_manifest = verify_final_freeze()
    frozen, frozen_source_sha = load_frozen_phase2b()

    videos, class_counts = validate_test_inventory(
        frozen
    )

    existing = existing_test_outputs()

    if existing and not args.resume:
        fail(
            f"Found {len(existing)} existing TEST landmark NPZ files under:\n"
            f"{LANDMARK_TEST_DIR}\n\n"
            "For a clean first run, this directory must be empty/nonexistent.\n"
            "If this is a verified interrupted run, rerun with --resume."
        )

    if not frozen.MODEL_PATH.exists():
        fail(
            "Frozen Phase 2B MediaPipe model asset is missing:\n"
            f"{frozen.MODEL_PATH}"
        )

    LANDMARK_TEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    manifest_csv = (
        REPORT_DIR
        / f"test_landmark_manifest_{stamp}.csv"
    )

    summary_json = (
        REPORT_DIR
        / f"test_landmark_summary_{stamp}.json"
    )

    print(
        "Final Model v1 freeze     : VERIFIED"
    )
    print(
        "Frozen Phase 2B.1 SHA-256 : "
        f"{frozen_source_sha}"
    )
    print(
        "MediaPipe asset SHA-256   : "
        f"{frozen.FROZEN_MODEL_ASSET_SHA256}"
    )
    print(
        "Split                     : TEST"
    )
    print(
        "Raw videos                : "
        f"{len(videos)}"
    )
    print(
        "Classes                   : "
        f"{len(class_counts)}"
    )
    print(
        "Expected per class        : "
        f"{EXPECTED_PER_CLASS}"
    )
    print(
        "Feature width/frame       : "
        f"{frozen.TOTAL_FEATURES}"
    )
    print(
        "MediaPipe model           : "
        f"{frozen.MODEL_PATH}"
    )
    print(
        "Output                    : "
        f"{LANDMARK_TEST_DIR}"
    )
    print()
    print(
        "Classifier inference      : NOT PERFORMED"
    )
    print(
        "TEST performance metrics  : NOT CALCULATED"
    )
    print()

    options = frozen.build_holistic_options()

    rows = []
    extracted_count = 0
    resumed_count = 0
    error_count = 0

    for number, (
        sign,
        video_path,
    ) in enumerate(
        videos,
        start=1,
    ):
        relative_video = (
            video_path
            .relative_to(
                RAW_TEST_DIR
            )
        )

        output_path = (
            LANDMARK_TEST_DIR
            / relative_video.parent
            / f"{video_path.stem}.npz"
        )

        print(
            f"[{number:03d}/{len(videos):03d}] "
            f"{sign:<20} "
            f"{video_path.name}",
            end=" ",
            flush=True,
        )

        source_hash = ""

        try:
            source_hash = sha256_file(
                video_path
            )

            if output_path.exists():
                if not args.resume:
                    fail(
                        "Unexpected existing output encountered:\n"
                        f"{output_path}"
                    )

                validation = frozen.validate_npz_output(
                    output_path
                )

                output_hash = sha256_file(
                    output_path
                )

                row = {
                    "split": "test",
                    "sign": sign,
                    "video": video_path.name,
                    "relative_video_path":
                        relative_video.as_posix(),
                    "output_npz":
                        output_path
                        .relative_to(
                            DATASET_DIR
                        )
                        .as_posix(),
                    "source_sha256":
                        source_hash,
                    "output_sha256":
                        output_hash,
                    "error": "",
                    **validation,
                    "status":
                        "RESUMED_EXISTING",
                    "flags": "",
                }

                rows.append(
                    row
                )

                resumed_count += 1

                print(
                    "RESUMED (existing output validated)"
                )

                continue

            result = frozen.process_video(
                video_path,
                output_path,
                options,
            )

            validation = frozen.validate_npz_output(
                output_path
            )

            output_hash = sha256_file(
                output_path
            )

            row = {
                "split": "test",
                "sign": sign,
                "video": video_path.name,
                "relative_video_path":
                    relative_video.as_posix(),
                "output_npz":
                    output_path
                    .relative_to(
                        DATASET_DIR
                    )
                    .as_posix(),
                "source_sha256":
                    source_hash,
                "output_sha256":
                    output_hash,
                "error": "",
                **validation,
                **result,
            }

            rows.append(
                row
            )

            extracted_count += 1

            print(
                f"{result['status']} | "
                f"frames={result['decoded_frames']} | "
                f"pose={result['pose_percent']:.1f}% | "
                f"hand={result['either_hand_percent']:.1f}% | "
                f"active={result['active_hand_coverage_percent']:.1f}%"
            )

        except SystemExit:
            raise

        except Exception as exc:
            error_count += 1

            row = {
                "split": "test",
                "sign": sign,
                "video": video_path.name,
                "relative_video_path":
                    relative_video.as_posix(),
                "output_npz":
                    output_path
                    .relative_to(
                        DATASET_DIR
                    )
                    .as_posix(),
                "source_sha256":
                    source_hash,
                "output_sha256": "",
                "error":
                    f"{type(exc).__name__}: {exc}",
                "npz_validated":
                    False,
                "validated_feature_shape":
                    "",
                "validated_mask_shape":
                    "",
                "status":
                    "ERROR",
                "flags":
                    "",
            }

            rows.append(
                row
            )

            print(
                "ERROR - "
                f"{type(exc).__name__}: {exc}"
            )

    write_manifest_csv(
        frozen,
        manifest_csv,
        rows,
    )

    good_rows = [
        row
        for row in rows
        if row.get(
            "status"
        ) not in {
            "ERROR",
        }
    ]

    pass_rows = [
        row
        for row in good_rows
        if row.get(
            "status"
        ) == "PASS"
    ]

    review_rows = [
        row
        for row in good_rows
        if row.get(
            "status"
        ) == "REVIEW"
    ]

    resumed_rows = [
        row
        for row in good_rows
        if row.get(
            "status"
        ) == "RESUMED_EXISTING"
    ]

    frame_counts = [
        int(
            row["decoded_frames"]
        )
        for row in good_rows
        if row.get(
            "decoded_frames"
        ) not in {
            None,
            "",
        }
    ]

    if frame_counts:
        frame_stats = {
            "minimum":
                int(
                    min(
                        frame_counts
                    )
                ),
            "maximum":
                int(
                    max(
                        frame_counts
                    )
                ),
            "mean":
                round(
                    float(
                        np.mean(
                            frame_counts
                        )
                    ),
                    3,
                ),
            "median":
                float(
                    np.median(
                        frame_counts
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
        "PASS_WITH_TRACKING_REVIEW"
        if (
            error_count == 0
            and len(good_rows)
            == EXPECTED_TOTAL
        )
        else "FAIL"
    )

    summary = {
        "phase":
            "Phase 4A.1 Final TEST Landmark Extraction",

        "generated_utc":
            utc_now_iso(),

        "dataset_version":
            "Dataset v1",

        "dataset_split":
            "test",

        "run_mode":
            (
                "resume"
                if args.resume
                else "clean_full_extraction"
            ),

        "final_model_freeze_verified":
            True,

        "final_model_freeze_manifest":
            str(
                FINAL_FREEZE_MANIFEST
            ),

        "selected_model_checkpoint_sha256":
            (
                freeze_manifest
                .get(
                    "selected_model",
                    {},
                )
                .get(
                    "checkpoint_sha256"
                )
            ),

        "classifier_inference_performed":
            False,

        "test_metrics_calculated":
            False,

        "frozen_phase2b_source": {
            "path":
                str(
                    FROZEN_PHASE2B_SOURCE
                ),
            "sha256":
                frozen_source_sha,
        },

        "raw_test_directory":
            str(
                RAW_TEST_DIR
            ),

        "landmark_output_directory":
            str(
                LANDMARK_TEST_DIR
            ),

        "mediapipe_model_file":
            str(
                frozen.MODEL_PATH
            ),

        "mediapipe_model_sha256":
            frozen.FROZEN_MODEL_ASSET_SHA256,

        "mediapipe_version":
            frozen.mp.__version__,

        "representation": {
            "pose_landmarks":
                frozen.POSE_LANDMARKS,
            "left_hand_landmarks":
                frozen.HAND_LANDMARKS,
            "right_hand_landmarks":
                frozen.HAND_LANDMARKS,
            "feature_width_per_frame":
                frozen.TOTAL_FEATURES,
            "feature_version":
                "ssl_v1_raw_holistic_pose33_hands21x2",
            "face_landmarks_saved":
                False,
            "presence_mask_columns": [
                "pose",
                "left_hand",
                "right_hand",
            ],
            "temporal_resampling":
                "NONE",
            "missing_landmarks":
                (
                    "zero-filled coordinates plus explicit presence masks; "
                    "no interpolation"
                ),
        },

        "mediapipe_confidence_thresholds": {
            "face_detection":
                0.5,
            "face_landmarks":
                0.5,
            "pose_detection":
                0.5,
            "pose_landmarks":
                0.5,
            "hand_landmarks":
                0.5,
        },

        "screening_thresholds": {
            "minimum_pose_percent":
                frozen.MIN_POSE_PERCENT,
            "minimum_active_hand_coverage_percent":
                frozen.MIN_ACTIVE_HAND_COVERAGE,
            "minimum_longest_hand_streak_frames":
                frozen.MIN_LONGEST_HAND_STREAK,
        },

        "expected_classes":
            EXPECTED_CLASSES,

        "classes_found":
            len(
                class_counts
            ),

        "expected_per_class":
            EXPECTED_PER_CLASS,

        "class_counts":
            dict(
                sorted(
                    class_counts.items()
                )
            ),

        "videos_expected":
            EXPECTED_TOTAL,

        "videos_seen":
            len(
                rows
            ),

        "newly_extracted":
            extracted_count,

        "resumed_existing":
            resumed_count,

        "errors":
            error_count,

        "pass_count":
            len(
                pass_rows
            ),

        "review_count":
            len(
                review_rows
            ),

        "validated_outputs":
            len(
                good_rows
            ),

        "decoded_frame_statistics":
            frame_stats,

        "final_extraction_status":
            final_status,

        "review_is_not_structural_failure":
            True,

        "next_stage":
            (
                "Independent TEST landmark audit. "
                "Do not prepare 64-frame TEST sequences until that audit passes."
            ),

        "evidence_files": {
            "manifest_csv":
                str(
                    manifest_csv
                ),
            "summary_json":
                str(
                    summary_json
                ),
        },
    }

    with summary_json.open(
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
    print("=" * 84)
    print("PHASE 4A.1 TEST LANDMARK EXTRACTION COMPLETE")
    print("=" * 84)
    print(
        f"Videos seen               : {len(rows)}/{EXPECTED_TOTAL}"
    )
    print(
        f"Newly extracted           : {extracted_count}"
    )
    print(
        f"Resumed existing          : {resumed_count}"
    )
    print(
        f"Errors                    : {error_count}"
    )
    print(
        f"PASS                      : {len(pass_rows)}"
    )
    print(
        f"REVIEW                    : {len(review_rows)}"
    )
    print(
        f"Validated outputs         : {len(good_rows)}/{EXPECTED_TOTAL}"
    )
    print(
        f"Final extraction status   : {final_status}"
    )
    print()
    print(
        "Classifier inference      : NO"
    )
    print(
        "TEST metrics calculated   : NO"
    )
    print()
    print(
        f"Manifest:\n{manifest_csv}"
    )
    print()
    print(
        f"Summary:\n{summary_json}"
    )
    print()
    print("STOP HERE.")
    print(
        "Next: independent TEST landmark audit before sequence preparation."
    )


if __name__ == "__main__":
    main()
