from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 4B.2 — Independent FINAL TEST Sequence Integrity Audit
# =============================================================================
#
# Purpose
# -------
# Independently audit all 200 frozen TEST sequences produced in Phase 4B.1
# BEFORE the frozen Transformer is allowed to perform classifier inference.
#
# This audit does NOT import Phase 2C.1 and does NOT load the classifier.
#
# Checks
# ------
# Manifest / inventory:
#   - 200 rows, 20 classes, 10 sequences/class
#   - all manifest rows PASS
#   - all feature shapes 64x258
#   - all mask shapes 64x3
#   - all temporal masks contain 64 valid frames
#   - all 200 source clips used uniform_downsample
#   - no preparation errors
#
# Provenance / hashes:
#   - source landmark NPZ exists and SHA-256 matches manifest
#   - prepared sequence NPZ exists and SHA-256 matches manifest
#   - no duplicate source or output hashes
#
# NPZ representation:
#   - required keys exist
#   - features [64,258]
#   - masks [64,3]
#   - temporal_mask [64]
#   - source_indices [64]
#   - source_timestamps_ms [64]
#   - shoulder_scales [64]
#   - target_frames == 64
#   - source_frame_count agrees with source NPZ / manifest
#   - label and feature_version are correct
#   - all numeric values finite; masks binary
#
# Exact deterministic temporal sampling:
#   - source_indices must equal:
#       round(linspace(0, source_frame_count - 1, 64))
#   - indices strictly increase and remain in range
#   - saved source timestamps equal source timestamps at those indices
#   - saved masks equal source masks at those indices
#
# Mathematical normalization invariants:
#   - normalized shoulder midpoint ~= (0,0,0)
#   - normalized 2D shoulder distance ~= 1
#   - saved shoulder scale equals original sampled-frame shoulder width
#   - missing-hand coordinate blocks remain exactly zero
#
# Classifier inference and TEST metrics:
#   - NOT performed here
# =============================================================================

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

SEQUENCE_REPORT_DIR = (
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

FINAL_FREEZE_MANIFEST = (
    DATASET_DIR
    / "06_models"
    / "frozen"
    / "model_v1_final"
    / "FINAL_MODEL_V1_MANIFEST.json"
)

EXPECTED_LABELS = [
    "Again","Ayubowan","Baby","Dont_Know","Food","Help","How_are_you","How_many",
    "How_much","I","One","Police","Problem","Road","Small","Thank_you","Time",
    "Where","Wrong","You",
]

EXPECTED_CLASSES = 20
EXPECTED_PER_CLASS = 10
EXPECTED_TOTAL = 200

TARGET_FRAMES = 64
FEATURE_WIDTH = 258
MASK_WIDTH = 3
EXPECTED_FEATURE_VERSION = "ssl_v1_body_centered_64x258"

POSE_LANDMARKS = 33
POSE_VALUES = 4
HAND_LANDMARKS = 21
HAND_VALUES = 3

POSE_FEATURES = POSE_LANDMARKS * POSE_VALUES  # 132
LEFT_HAND_START = POSE_FEATURES              # 132
LEFT_HAND_END = LEFT_HAND_START + HAND_LANDMARKS * HAND_VALUES  # 195
RIGHT_HAND_START = LEFT_HAND_END             # 195
RIGHT_HAND_END = RIGHT_HAND_START + HAND_LANDMARKS * HAND_VALUES  # 258

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

CENTER_TOLERANCE = 1e-4
SHOULDER_DISTANCE_TOLERANCE = 1e-4
SHOULDER_SCALE_TOLERANCE = 1e-6
ZERO_TOLERANCE = 1e-7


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
        "\nINDEPENDENT TEST SEQUENCE AUDIT ABORTED\n"
        "=======================================\n"
        + message
    )


def latest_manifest():
    files = sorted(
        SEQUENCE_REPORT_DIR.glob(
            "test_sequence_manifest_*.csv"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not files:
        fail(
            "No TEST sequence manifest found under:\n"
            f"{SEQUENCE_REPORT_DIR}"
        )

    return files[0]


def latest_summary():
    files = sorted(
        SEQUENCE_REPORT_DIR.glob(
            "test_sequence_summary_*.json"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    if not files:
        fail(
            "No TEST sequence summary found under:\n"
            f"{SEQUENCE_REPORT_DIR}"
        )

    return files[0]


def read_csv(path: Path):
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def safe_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def reshape_pose(frame_features):
    return (
        frame_features[:POSE_FEATURES]
        .reshape(
            POSE_LANDMARKS,
            POSE_VALUES,
        )
    )


def expected_uniform_indices(source_frame_count):
    return np.rint(
        np.linspace(
            0,
            source_frame_count - 1,
            TARGET_FRAMES,
        )
    ).astype(np.int32)


def validate_sequence_npz(row):
    issues = []

    output_relative = (
        row.get(
            "output_npz",
            "",
        )
        or ""
    ).replace("\\", "/")

    source_relative = (
        row.get(
            "source_npz",
            "",
        )
        or ""
    ).replace("\\", "/")

    output_path = (
        DATASET_DIR
        / Path(output_relative)
    )

    source_path = (
        DATASET_DIR
        / Path(source_relative)
    )

    actual_output_hash = ""
    actual_source_hash = ""

    if not output_path.exists():
        return {
            "ok": False,
            "issues": [
                "OUTPUT_NPZ_MISSING"
            ],
        }

    if not source_path.exists():
        issues.append(
            "SOURCE_LANDMARK_NPZ_MISSING"
        )

    actual_output_hash = sha256_file(
        output_path
    )

    if source_path.exists():
        actual_source_hash = sha256_file(
            source_path
        )

    expected_output_hash = (
        row.get(
            "output_sha256",
            "",
        )
        or ""
    )

    expected_source_hash = (
        row.get(
            "source_sha256",
            "",
        )
        or ""
    )

    if (
        actual_output_hash
        != expected_output_hash
    ):
        issues.append(
            "OUTPUT_SHA256_MISMATCH"
        )

    if (
        source_path.exists()
        and actual_source_hash
        != expected_source_hash
    ):
        issues.append(
            "SOURCE_SHA256_MISMATCH"
        )

    try:
        with np.load(
            output_path,
            allow_pickle=False,
        ) as data:

            required = {
                "features",
                "masks",
                "temporal_mask",
                "source_indices",
                "source_timestamps_ms",
                "shoulder_scales",
                "source_frame_count",
                "target_frames",
                "label",
                "normalization",
                "temporal_sampling",
                "source_landmark_npz",
                "feature_version",
            }

            missing = sorted(
                required
                - set(
                    data.files
                )
            )

            if missing:
                issues.append(
                    "MISSING_OUTPUT_KEYS:"
                    + ",".join(
                        missing
                    )
                )

                return {
                    "ok": False,
                    "issues": issues,
                    "actual_output_sha256":
                        actual_output_hash,
                    "actual_source_sha256":
                        actual_source_hash,
                }

            features = (
                data["features"]
                .astype(
                    np.float32,
                    copy=True,
                )
            )

            masks = (
                data["masks"]
                .astype(
                    np.uint8,
                    copy=True,
                )
            )

            temporal_mask = (
                data["temporal_mask"]
                .astype(
                    np.uint8,
                    copy=True,
                )
            )

            source_indices = (
                data["source_indices"]
                .astype(
                    np.int32,
                    copy=True,
                )
            )

            source_timestamps = (
                data["source_timestamps_ms"]
                .astype(
                    np.int32,
                    copy=True,
                )
            )

            shoulder_scales = (
                data["shoulder_scales"]
                .astype(
                    np.float32,
                    copy=True,
                )
            )

            source_frame_count = int(
                data[
                    "source_frame_count"
                ]
            )

            target_frames = int(
                data[
                    "target_frames"
                ]
            )

            label = str(
                data[
                    "label"
                ]
            )

            normalization = str(
                data[
                    "normalization"
                ]
            )

            sampling_mode = str(
                data[
                    "temporal_sampling"
                ]
            )

            source_landmark_npz = str(
                data[
                    "source_landmark_npz"
                ]
            ).replace("\\", "/")

            feature_version = str(
                data[
                    "feature_version"
                ]
            )

        # ---------------------------------------------------------------------
        # Basic shape / metadata integrity
        # ---------------------------------------------------------------------
        if (
            features.shape
            != (
                TARGET_FRAMES,
                FEATURE_WIDTH,
            )
        ):
            issues.append(
                "FEATURE_SHAPE_INVALID:"
                f"{features.shape}"
            )

        if (
            masks.shape
            != (
                TARGET_FRAMES,
                MASK_WIDTH,
            )
        ):
            issues.append(
                "MASK_SHAPE_INVALID:"
                f"{masks.shape}"
            )

        if (
            temporal_mask.shape
            != (
                TARGET_FRAMES,
            )
        ):
            issues.append(
                "TEMPORAL_MASK_SHAPE_INVALID"
            )

        if (
            source_indices.shape
            != (
                TARGET_FRAMES,
            )
        ):
            issues.append(
                "SOURCE_INDEX_SHAPE_INVALID"
            )

        if (
            source_timestamps.shape
            != (
                TARGET_FRAMES,
            )
        ):
            issues.append(
                "SOURCE_TIMESTAMP_SHAPE_INVALID"
            )

        if (
            shoulder_scales.shape
            != (
                TARGET_FRAMES,
            )
        ):
            issues.append(
                "SHOULDER_SCALE_SHAPE_INVALID"
            )

        if (
            target_frames
            != TARGET_FRAMES
        ):
            issues.append(
                "TARGET_FRAMES_METADATA_MISMATCH"
            )

        manifest_source_frames = safe_int(
            row.get(
                "source_frame_count"
            )
        )

        if (
            manifest_source_frames
            is not None
            and source_frame_count
            != manifest_source_frames
        ):
            issues.append(
                "SOURCE_FRAME_COUNT_MANIFEST_MISMATCH"
            )

        expected_label = (
            row.get(
                "sign",
                "",
            )
            or ""
        )

        if label != expected_label:
            issues.append(
                "LABEL_MISMATCH:"
                f"{label}!="
                f"{expected_label}"
            )

        if (
            feature_version
            != EXPECTED_FEATURE_VERSION
        ):
            issues.append(
                "FEATURE_VERSION_MISMATCH:"
                f"{feature_version}"
            )

        if (
            source_landmark_npz
            != source_relative
        ):
            issues.append(
                "SOURCE_PATH_METADATA_MISMATCH"
            )

        if (
            sampling_mode
            != "uniform_downsample"
        ):
            issues.append(
                "UNEXPECTED_SAMPLING_MODE:"
                f"{sampling_mode}"
            )

        expected_normalization = (
            "shoulder_midpoint_xyz_center;"
            "2d_shoulder_width_scale;"
            "pose_visibility_unchanged;"
            "missing_hands_zero;"
            "masks_saved_separately"
        )

        if normalization != expected_normalization:
            issues.append(
                "NORMALIZATION_METADATA_MISMATCH"
            )

        if not np.isfinite(
            features
        ).all():
            issues.append(
                "NONFINITE_FEATURES"
            )

        if not np.isfinite(
            shoulder_scales
        ).all():
            issues.append(
                "NONFINITE_SHOULDER_SCALES"
            )

        if np.any(
            shoulder_scales <= 0
        ):
            issues.append(
                "NONPOSITIVE_SHOULDER_SCALE"
            )

        if not np.isin(
            masks,
            [0, 1],
        ).all():
            issues.append(
                "INVALID_MASK_VALUES"
            )

        if not np.isin(
            temporal_mask,
            [0, 1],
        ).all():
            issues.append(
                "INVALID_TEMPORAL_MASK_VALUES"
            )

        # TEST should have no padding at all.
        if not np.all(
            temporal_mask == 1
        ):
            issues.append(
                "UNEXPECTED_TEMPORAL_PADDING"
            )

        if (
            int(
                temporal_mask.sum()
            )
            != TARGET_FRAMES
        ):
            issues.append(
                "VALID_TEMPORAL_FRAME_COUNT_NOT_64"
            )

        if (
            source_frame_count
            <= TARGET_FRAMES
        ):
            issues.append(
                "SOURCE_NOT_LONGER_THAN_64_FOR_EXPECTED_DOWNSAMPLE"
            )

        if (
            len(
                source_indices
            )
            > 1
            and np.any(
                np.diff(
                    source_indices
                )
                <= 0
            )
        ):
            issues.append(
                "SOURCE_INDICES_NOT_STRICTLY_INCREASING"
            )

        if (
            np.any(
                source_indices < 0
            )
            or np.any(
                source_indices
                >= source_frame_count
            )
        ):
            issues.append(
                "SOURCE_INDEX_OUT_OF_RANGE"
            )

        # ---------------------------------------------------------------------
        # Exact deterministic sampling audit
        # ---------------------------------------------------------------------
        expected_indices = (
            expected_uniform_indices(
                source_frame_count
            )
        )

        if not np.array_equal(
            source_indices,
            expected_indices,
        ):
            issues.append(
                "SOURCE_INDICES_NOT_EXACT_FROZEN_UNIFORM_RULE"
            )

        # ---------------------------------------------------------------------
        # Source NPZ cross-check
        # ---------------------------------------------------------------------
        source_mask_match = False
        source_timestamp_match = False
        shoulder_scale_match = False
        max_shoulder_scale_error = 0.0

        if source_path.exists():
            with np.load(
                source_path,
                allow_pickle=False,
            ) as source_data:

                required_source = {
                    "features",
                    "masks",
                    "timestamps_ms",
                    "decoded_frames",
                }

                missing_source = sorted(
                    required_source
                    - set(
                        source_data.files
                    )
                )

                if missing_source:
                    issues.append(
                        "MISSING_SOURCE_KEYS:"
                        + ",".join(
                            missing_source
                        )
                    )

                else:
                    source_features = (
                        source_data[
                            "features"
                        ]
                        .astype(
                            np.float32,
                            copy=True,
                        )
                    )

                    source_masks = (
                        source_data[
                            "masks"
                        ]
                        .astype(
                            np.uint8,
                            copy=True,
                        )
                    )

                    source_all_timestamps = (
                        source_data[
                            "timestamps_ms"
                        ]
                        .astype(
                            np.int32,
                            copy=True,
                        )
                    )

                    decoded_frames = int(
                        source_data[
                            "decoded_frames"
                        ]
                    )

                    if (
                        source_features.shape
                        != (
                            source_frame_count,
                            FEATURE_WIDTH,
                        )
                    ):
                        issues.append(
                            "SOURCE_FEATURE_SHAPE_MISMATCH"
                        )

                    if (
                        source_masks.shape
                        != (
                            source_frame_count,
                            MASK_WIDTH,
                        )
                    ):
                        issues.append(
                            "SOURCE_MASK_SHAPE_MISMATCH"
                        )

                    if (
                        source_all_timestamps.shape
                        != (
                            source_frame_count,
                        )
                    ):
                        issues.append(
                            "SOURCE_TIMESTAMP_SHAPE_MISMATCH"
                        )

                    if (
                        decoded_frames
                        != source_frame_count
                    ):
                        issues.append(
                            "SOURCE_DECODED_FRAME_COUNT_MISMATCH"
                        )

                    if (
                        source_features.shape[0]
                        == source_frame_count
                        and source_masks.shape[0]
                        == source_frame_count
                        and source_all_timestamps.shape[0]
                        == source_frame_count
                    ):
                        expected_masks = (
                            source_masks[
                                source_indices
                            ]
                        )

                        expected_timestamps = (
                            source_all_timestamps[
                                source_indices
                            ]
                        )

                        source_mask_match = (
                            np.array_equal(
                                masks,
                                expected_masks,
                            )
                        )

                        source_timestamp_match = (
                            np.array_equal(
                                source_timestamps,
                                expected_timestamps,
                            )
                        )

                        if not source_mask_match:
                            issues.append(
                                "SAMPLED_MASKS_DO_NOT_MATCH_SOURCE"
                            )

                        if not source_timestamp_match:
                            issues.append(
                                "SAMPLED_TIMESTAMPS_DO_NOT_MATCH_SOURCE"
                            )

                        # Independently recompute shoulder width from raw source
                        # pose coordinates at the exact sampled indices.
                        expected_scales = []

                        for source_index in source_indices:
                            raw_frame = source_features[
                                int(
                                    source_index
                                )
                            ]

                            raw_pose = (
                                raw_frame[
                                    :POSE_FEATURES
                                ]
                                .reshape(
                                    POSE_LANDMARKS,
                                    POSE_VALUES,
                                )
                            )

                            left_shoulder = raw_pose[
                                LEFT_SHOULDER,
                                :3,
                            ]

                            right_shoulder = raw_pose[
                                RIGHT_SHOULDER,
                                :3,
                            ]

                            dx = float(
                                left_shoulder[0]
                                - right_shoulder[0]
                            )

                            dy = float(
                                left_shoulder[1]
                                - right_shoulder[1]
                            )

                            expected_scales.append(
                                (
                                    dx ** 2
                                    + dy ** 2
                                ) ** 0.5
                            )

                        expected_scales = np.asarray(
                            expected_scales,
                            dtype=np.float32,
                        )

                        max_shoulder_scale_error = float(
                            np.max(
                                np.abs(
                                    expected_scales
                                    - shoulder_scales
                                )
                            )
                        )

                        shoulder_scale_match = (
                            max_shoulder_scale_error
                            <= SHOULDER_SCALE_TOLERANCE
                        )

                        if not shoulder_scale_match:
                            issues.append(
                                "SHOULDER_SCALE_NOT_EQUAL_SOURCE:"
                                f"{max_shoulder_scale_error}"
                            )

        # ---------------------------------------------------------------------
        # Mathematical body-normalization invariants
        # ---------------------------------------------------------------------
        max_center_error = 0.0
        max_shoulder_distance_error = 0.0
        missing_left_nonzero_frames = 0
        missing_right_nonzero_frames = 0

        if (
            features.shape
            == (
                TARGET_FRAMES,
                FEATURE_WIDTH,
            )
            and masks.shape
            == (
                TARGET_FRAMES,
                MASK_WIDTH,
            )
        ):
            for frame_index in range(
                TARGET_FRAMES
            ):
                frame = features[
                    frame_index
                ]

                pose = reshape_pose(
                    frame
                )

                left_shoulder = pose[
                    LEFT_SHOULDER,
                    :3,
                ]

                right_shoulder = pose[
                    RIGHT_SHOULDER,
                    :3,
                ]

                midpoint = (
                    left_shoulder
                    + right_shoulder
                ) / 2.0

                center_error = float(
                    np.max(
                        np.abs(
                            midpoint
                        )
                    )
                )

                max_center_error = max(
                    max_center_error,
                    center_error,
                )

                shoulder_dx = float(
                    left_shoulder[0]
                    - right_shoulder[0]
                )

                shoulder_dy = float(
                    left_shoulder[1]
                    - right_shoulder[1]
                )

                normalized_shoulder_distance = (
                    shoulder_dx ** 2
                    + shoulder_dy ** 2
                ) ** 0.5

                distance_error = abs(
                    normalized_shoulder_distance
                    - 1.0
                )

                max_shoulder_distance_error = max(
                    max_shoulder_distance_error,
                    distance_error,
                )

                if (
                    masks[
                        frame_index,
                        1,
                    ]
                    == 0
                ):
                    left_block = frame[
                        LEFT_HAND_START:
                        LEFT_HAND_END
                    ]

                    if np.max(
                        np.abs(
                            left_block
                        )
                    ) > ZERO_TOLERANCE:
                        missing_left_nonzero_frames += 1

                if (
                    masks[
                        frame_index,
                        2,
                    ]
                    == 0
                ):
                    right_block = frame[
                        RIGHT_HAND_START:
                        RIGHT_HAND_END
                    ]

                    if np.max(
                        np.abs(
                            right_block
                        )
                    ) > ZERO_TOLERANCE:
                        missing_right_nonzero_frames += 1

            if (
                max_center_error
                > CENTER_TOLERANCE
            ):
                issues.append(
                    "SHOULDER_MIDPOINT_NOT_CENTERED:"
                    f"{max_center_error}"
                )

            if (
                max_shoulder_distance_error
                > SHOULDER_DISTANCE_TOLERANCE
            ):
                issues.append(
                    "SHOULDER_SCALE_INVARIANT_FAILED:"
                    f"{max_shoulder_distance_error}"
                )

            if (
                missing_left_nonzero_frames
                > 0
            ):
                issues.append(
                    "MISSING_LEFT_HAND_NOT_ZERO:"
                    f"{missing_left_nonzero_frames}"
                )

            if (
                missing_right_nonzero_frames
                > 0
            ):
                issues.append(
                    "MISSING_RIGHT_HAND_NOT_ZERO:"
                    f"{missing_right_nonzero_frames}"
                )

        return {
            "ok":
                not issues,

            "issues":
                issues,

            "actual_output_sha256":
                actual_output_hash,

            "actual_source_sha256":
                actual_source_hash,

            "source_frame_count":
                source_frame_count,

            "sampling_mode":
                sampling_mode,

            "source_indices_exact":
                bool(
                    np.array_equal(
                        source_indices,
                        expected_indices,
                    )
                ),

            "source_mask_match":
                source_mask_match,

            "source_timestamp_match":
                source_timestamp_match,

            "shoulder_scale_match":
                shoulder_scale_match,

            "max_shoulder_scale_error":
                max_shoulder_scale_error,

            "max_shoulder_midpoint_error":
                max_center_error,

            "max_shoulder_distance_error":
                max_shoulder_distance_error,

            "missing_left_nonzero_frames":
                missing_left_nonzero_frames,

            "missing_right_nonzero_frames":
                missing_right_nonzero_frames,
        }

    except Exception as exc:
        issues.append(
            "NPZ_READ_ERROR:"
            f"{type(exc).__name__}:"
            f"{exc}"
        )

        return {
            "ok":
                False,

            "issues":
                issues,

            "actual_output_sha256":
                actual_output_hash,

            "actual_source_sha256":
                actual_source_hash,
        }


def write_csv(path, rows, fieldnames):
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


def main():
    print("=" * 92)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 4B.2 — INDEPENDENT FINAL TEST SEQUENCE INTEGRITY AUDIT")
    print("=" * 92)
    print()

    if not FINAL_FREEZE_MANIFEST.exists():
        fail(
            "Final Model v1 freeze manifest is missing:\n"
            f"{FINAL_FREEZE_MANIFEST}"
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

    manifest_path = latest_manifest()
    preparation_summary_path = latest_summary()

    rows = read_csv(
        manifest_path
    )

    with preparation_summary_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        preparation_summary = json.load(
            file
        )

    if preparation_summary.get(
        "final_preparation_status"
    ) != "PASS":
        fail(
            "TEST sequence preparation summary does not report PASS."
        )

    if preparation_summary.get(
        "classifier_inference_performed"
    ) is not False:
        fail(
            "TEST sequence preparation unexpectedly reports classifier inference."
        )

    if preparation_summary.get(
        "test_classification_metrics_calculated"
    ) is not False:
        fail(
            "TEST sequence preparation unexpectedly reports classification metrics."
        )

    SEQUENCE_AUDIT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    issues_csv = (
        SEQUENCE_AUDIT_DIR
        / f"test_sequence_integrity_issues_{stamp}.csv"
    )

    class_csv = (
        SEQUENCE_AUDIT_DIR
        / f"test_sequence_class_audit_{stamp}.csv"
    )

    detail_csv = (
        SEQUENCE_AUDIT_DIR
        / f"test_sequence_integrity_details_{stamp}.csv"
    )

    summary_json = (
        SEQUENCE_AUDIT_DIR
        / f"test_sequence_audit_summary_{stamp}.json"
    )

    critical_failures = []

    # -------------------------------------------------------------------------
    # Manifest structure
    # -------------------------------------------------------------------------
    class_counts = Counter(
        row.get(
            "sign",
            "",
        )
        for row in rows
    )

    status_counts = Counter(
        row.get(
            "status",
            "",
        )
        for row in rows
    )

    manifest_error_count = sum(
        bool(
            (
                row.get(
                    "error",
                    "",
                )
                or ""
            ).strip()
        )
        for row in rows
    )

    feature_shape_counts = Counter(
        row.get(
            "feature_shape",
            "",
        )
        for row in rows
    )

    mask_shape_counts = Counter(
        row.get(
            "mask_shape",
            "",
        )
        for row in rows
    )

    valid_temporal_counts = Counter(
        safe_int(
            row.get(
                "valid_temporal_frames"
            )
        )
        for row in rows
    )

    sampling_counts = Counter(
        row.get(
            "sampling_mode",
            "",
        )
        for row in rows
    )

    if len(rows) != EXPECTED_TOTAL:
        critical_failures.append(
            "MANIFEST_ROW_COUNT:"
            f"{len(rows)}"
            "_EXPECTED:"
            f"{EXPECTED_TOTAL}"
        )

    if (
        len(
            class_counts
        )
        != EXPECTED_CLASSES
    ):
        critical_failures.append(
            "CLASS_COUNT:"
            f"{len(class_counts)}"
            "_EXPECTED:"
            f"{EXPECTED_CLASSES}"
        )

    if (
        sorted(
            class_counts.keys()
        )
        != sorted(
            EXPECTED_LABELS
        )
    ):
        critical_failures.append(
            "CLASS_LABEL_SET_MISMATCH"
        )

    for sign, count in sorted(
        class_counts.items()
    ):
        if (
            count
            != EXPECTED_PER_CLASS
        ):
            critical_failures.append(
                f"CLASS_{sign}_COUNT:"
                f"{count}_EXPECTED:"
                f"{EXPECTED_PER_CLASS}"
            )

    if (
        status_counts
        != Counter(
            {
                "PASS":
                    EXPECTED_TOTAL
            }
        )
    ):
        critical_failures.append(
            "MANIFEST_STATUS_NOT_ALL_PASS"
        )

    if (
        manifest_error_count
        != 0
    ):
        critical_failures.append(
            "MANIFEST_ERRORS:"
            f"{manifest_error_count}"
        )

    if (
        feature_shape_counts
        != Counter(
            {
                "64x258":
                    EXPECTED_TOTAL
            }
        )
    ):
        critical_failures.append(
            "MANIFEST_FEATURE_SHAPE_INCONSISTENCY"
        )

    if (
        mask_shape_counts
        != Counter(
            {
                "64x3":
                    EXPECTED_TOTAL
            }
        )
    ):
        critical_failures.append(
            "MANIFEST_MASK_SHAPE_INCONSISTENCY"
        )

    if (
        valid_temporal_counts
        != Counter(
            {
                64:
                    EXPECTED_TOTAL
            }
        )
    ):
        critical_failures.append(
            "MANIFEST_VALID_TEMPORAL_COUNT_INCONSISTENCY"
        )

    if (
        sampling_counts
        != Counter(
            {
                "uniform_downsample":
                    EXPECTED_TOTAL
            }
        )
    ):
        critical_failures.append(
            "MANIFEST_SAMPLING_NOT_ALL_UNIFORM_DOWNSAMPLE"
        )

    # -------------------------------------------------------------------------
    # Independent file-level audit
    # -------------------------------------------------------------------------
    issue_rows = []
    detail_rows = []

    source_hashes = []
    output_hashes = []

    source_frame_counts = []

    max_center_error_seen = 0.0
    max_shoulder_distance_error_seen = 0.0
    max_shoulder_scale_error_seen = 0.0

    exact_source_index_pass = 0
    source_mask_match_pass = 0
    source_timestamp_match_pass = 0
    shoulder_scale_match_pass = 0

    for number, row in enumerate(
        rows,
        start=1,
    ):
        result = validate_sequence_npz(
            row
        )

        if result.get(
            "actual_source_sha256"
        ):
            source_hashes.append(
                result[
                    "actual_source_sha256"
                ]
            )

        if result.get(
            "actual_output_sha256"
        ):
            output_hashes.append(
                result[
                    "actual_output_sha256"
                ]
            )

        if result.get(
            "source_frame_count"
        ) is not None:
            source_frame_counts.append(
                int(
                    result[
                        "source_frame_count"
                    ]
                )
            )

        max_center_error_seen = max(
            max_center_error_seen,
            float(
                result.get(
                    "max_shoulder_midpoint_error",
                    0.0,
                )
                or 0.0
            ),
        )

        max_shoulder_distance_error_seen = max(
            max_shoulder_distance_error_seen,
            float(
                result.get(
                    "max_shoulder_distance_error",
                    0.0,
                )
                or 0.0
            ),
        )

        max_shoulder_scale_error_seen = max(
            max_shoulder_scale_error_seen,
            float(
                result.get(
                    "max_shoulder_scale_error",
                    0.0,
                )
                or 0.0
            ),
        )

        exact_source_index_pass += int(
            bool(
                result.get(
                    "source_indices_exact",
                    False,
                )
            )
        )

        source_mask_match_pass += int(
            bool(
                result.get(
                    "source_mask_match",
                    False,
                )
            )
        )

        source_timestamp_match_pass += int(
            bool(
                result.get(
                    "source_timestamp_match",
                    False,
                )
            )
        )

        shoulder_scale_match_pass += int(
            bool(
                result.get(
                    "shoulder_scale_match",
                    False,
                )
            )
        )

        detail_rows.append(
            {
                "sign":
                    row.get(
                        "sign",
                        "",
                    ),

                "output_npz":
                    row.get(
                        "output_npz",
                        "",
                    ),

                "audit_status":
                    (
                        "PASS"
                        if result.get(
                            "ok"
                        )
                        else "FAIL"
                    ),

                "source_frame_count":
                    result.get(
                        "source_frame_count",
                        "",
                    ),

                "sampling_mode":
                    result.get(
                        "sampling_mode",
                        "",
                    ),

                "source_indices_exact":
                    result.get(
                        "source_indices_exact",
                        "",
                    ),

                "source_mask_match":
                    result.get(
                        "source_mask_match",
                        "",
                    ),

                "source_timestamp_match":
                    result.get(
                        "source_timestamp_match",
                        "",
                    ),

                "shoulder_scale_match":
                    result.get(
                        "shoulder_scale_match",
                        "",
                    ),

                "max_shoulder_scale_error":
                    result.get(
                        "max_shoulder_scale_error",
                        "",
                    ),

                "max_shoulder_midpoint_error":
                    result.get(
                        "max_shoulder_midpoint_error",
                        "",
                    ),

                "max_shoulder_distance_error":
                    result.get(
                        "max_shoulder_distance_error",
                        "",
                    ),

                "missing_left_nonzero_frames":
                    result.get(
                        "missing_left_nonzero_frames",
                        "",
                    ),

                "missing_right_nonzero_frames":
                    result.get(
                        "missing_right_nonzero_frames",
                        "",
                    ),

                "issues":
                    ";".join(
                        result.get(
                            "issues",
                            [],
                        )
                    ),
            }
        )

        if not result.get(
            "ok"
        ):
            issue_rows.append(
                {
                    "sign":
                        row.get(
                            "sign",
                            "",
                        ),

                    "output_npz":
                        row.get(
                            "output_npz",
                            "",
                        ),

                    "issues":
                        ";".join(
                            result.get(
                                "issues",
                                [],
                            )
                        ),
                }
            )

        if (
            number == 1
            or number % 25 == 0
            or number == len(
                rows
            )
        ):
            print(
                f"Audited {number}/{len(rows)} sequences..."
            )

    duplicate_source_hashes = (
        len(
            source_hashes
        )
        - len(
            set(
                source_hashes
            )
        )
    )

    duplicate_output_hashes = (
        len(
            output_hashes
        )
        - len(
            set(
                output_hashes
            )
        )
    )

    if issue_rows:
        critical_failures.append(
            "INDEPENDENT_SEQUENCE_INTEGRITY_FAILURES:"
            f"{len(issue_rows)}"
        )

    if (
        duplicate_source_hashes
        != 0
    ):
        critical_failures.append(
            "DUPLICATE_SOURCE_HASHES:"
            f"{duplicate_source_hashes}"
        )

    if (
        duplicate_output_hashes
        != 0
    ):
        critical_failures.append(
            "DUPLICATE_OUTPUT_HASHES:"
            f"{duplicate_output_hashes}"
        )

    if (
        exact_source_index_pass
        != EXPECTED_TOTAL
    ):
        critical_failures.append(
            "EXACT_SOURCE_INDEX_RULE_PASS:"
            f"{exact_source_index_pass}"
            f"_EXPECTED:{EXPECTED_TOTAL}"
        )

    if (
        source_mask_match_pass
        != EXPECTED_TOTAL
    ):
        critical_failures.append(
            "SOURCE_MASK_MATCH_PASS:"
            f"{source_mask_match_pass}"
            f"_EXPECTED:{EXPECTED_TOTAL}"
        )

    if (
        source_timestamp_match_pass
        != EXPECTED_TOTAL
    ):
        critical_failures.append(
            "SOURCE_TIMESTAMP_MATCH_PASS:"
            f"{source_timestamp_match_pass}"
            f"_EXPECTED:{EXPECTED_TOTAL}"
        )

    if (
        shoulder_scale_match_pass
        != EXPECTED_TOTAL
    ):
        critical_failures.append(
            "SHOULDER_SCALE_MATCH_PASS:"
            f"{shoulder_scale_match_pass}"
            f"_EXPECTED:{EXPECTED_TOTAL}"
        )

    # -------------------------------------------------------------------------
    # Per-class evidence
    # -------------------------------------------------------------------------
    class_rows = []

    for sign in EXPECTED_LABELS:
        sign_rows = [
            row
            for row in rows
            if row.get(
                "sign"
            ) == sign
        ]

        sign_detail = [
            row
            for row in detail_rows
            if row.get(
                "sign"
            ) == sign
        ]

        frames = [
            safe_int(
                row.get(
                    "source_frame_count"
                )
            )
            for row in sign_rows
        ]

        frames = [
            value
            for value in frames
            if value is not None
        ]

        class_rows.append(
            {
                "sign":
                    sign,

                "sequences":
                    len(
                        sign_rows
                    ),

                "manifest_pass":
                    sum(
                        row.get(
                            "status"
                        ) == "PASS"
                        for row in sign_rows
                    ),

                "independent_pass":
                    sum(
                        row.get(
                            "audit_status"
                        ) == "PASS"
                        for row in sign_detail
                    ),

                "source_frames_min":
                    (
                        min(
                            frames
                        )
                        if frames
                        else ""
                    ),

                "source_frames_max":
                    (
                        max(
                            frames
                        )
                        if frames
                        else ""
                    ),

                "uniform_downsample_count":
                    sum(
                        row.get(
                            "sampling_mode"
                        )
                        == "uniform_downsample"
                        for row in sign_rows
                    ),

                "exact_source_indices_count":
                    sum(
                        bool(
                            row.get(
                                "source_indices_exact"
                            )
                        )
                        for row in sign_detail
                    ),
            }
        )

    write_csv(
        issues_csv,
        issue_rows,
        [
            "sign",
            "output_npz",
            "issues",
        ],
    )

    write_csv(
        detail_csv,
        detail_rows,
        [
            "sign",
            "output_npz",
            "audit_status",
            "source_frame_count",
            "sampling_mode",
            "source_indices_exact",
            "source_mask_match",
            "source_timestamp_match",
            "shoulder_scale_match",
            "max_shoulder_scale_error",
            "max_shoulder_midpoint_error",
            "max_shoulder_distance_error",
            "missing_left_nonzero_frames",
            "missing_right_nonzero_frames",
            "issues",
        ],
    )

    write_csv(
        class_csv,
        class_rows,
        [
            "sign",
            "sequences",
            "manifest_pass",
            "independent_pass",
            "source_frames_min",
            "source_frames_max",
            "uniform_downsample_count",
            "exact_source_indices_count",
        ],
    )

    if source_frame_counts:
        source_frame_stats = {
            "minimum":
                int(
                    min(
                        source_frame_counts
                    )
                ),

            "maximum":
                int(
                    max(
                        source_frame_counts
                    )
                ),

            "mean":
                round(
                    float(
                        np.mean(
                            source_frame_counts
                        )
                    ),
                    3,
                ),

            "median":
                float(
                    np.median(
                        source_frame_counts
                    )
                ),
        }

    else:
        source_frame_stats = {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
        }

    final_status = (
        "FAIL"
        if critical_failures
        else "PASS"
    )

    summary = {
        "phase":
            "Phase 4B.2 Independent FINAL TEST Sequence Integrity Audit",

        "generated_utc":
            utc_now_iso(),

        "dataset_version":
            "Dataset v1",

        "split":
            "test",

        "classifier_inference_performed":
            False,

        "test_classification_metrics_calculated":
            False,

        "source_manifest":
            str(
                manifest_path
            ),

        "sequence_preparation_summary":
            str(
                preparation_summary_path
            ),

        "final_model_freeze_manifest":
            str(
                FINAL_FREEZE_MANIFEST
            ),

        "expected": {
            "classes":
                EXPECTED_CLASSES,

            "sequences_per_class":
                EXPECTED_PER_CLASS,

            "total_sequences":
                EXPECTED_TOTAL,

            "target_frames":
                TARGET_FRAMES,

            "feature_width":
                FEATURE_WIDTH,

            "mask_width":
                MASK_WIDTH,

            "feature_version":
                EXPECTED_FEATURE_VERSION,

            "sampling_mode":
                "uniform_downsample",
        },

        "observed": {
            "manifest_rows":
                len(
                    rows
                ),

            "classes":
                len(
                    class_counts
                ),

            "class_counts":
                dict(
                    sorted(
                        class_counts.items()
                    )
                ),

            "status_counts":
                dict(
                    status_counts
                ),

            "manifest_errors":
                manifest_error_count,

            "feature_shape_counts":
                dict(
                    feature_shape_counts
                ),

            "mask_shape_counts":
                dict(
                    mask_shape_counts
                ),

            "valid_temporal_frame_counts":
                {
                    str(
                        key
                    ):
                        value
                    for key, value
                    in valid_temporal_counts.items()
                },

            "sampling_counts":
                dict(
                    sampling_counts
                ),

            "independent_integrity_pass":
                len(
                    rows
                )
                - len(
                    issue_rows
                ),

            "independent_integrity_fail":
                len(
                    issue_rows
                ),

            "duplicate_source_hashes":
                duplicate_source_hashes,

            "duplicate_output_hashes":
                duplicate_output_hashes,

            "exact_frozen_source_indices_pass":
                exact_source_index_pass,

            "sampled_source_masks_match_pass":
                source_mask_match_pass,

            "sampled_source_timestamps_match_pass":
                source_timestamp_match_pass,

            "shoulder_scale_source_match_pass":
                shoulder_scale_match_pass,

            "source_frame_statistics":
                source_frame_stats,

            "max_shoulder_midpoint_error":
                max_center_error_seen,

            "max_normalized_shoulder_distance_error":
                max_shoulder_distance_error_seen,

            "max_saved_vs_source_shoulder_scale_error":
                max_shoulder_scale_error_seen,
        },

        "critical_failures":
            critical_failures,

        "final_audit_status":
            final_status,

        "decision":
            (
                "FINAL TEST sequences passed independent structural, "
                "provenance, temporal-sampling and body-normalization audit. "
                "The frozen Model v1 may now be evaluated once on TEST."
                if final_status == "PASS"
                else
                "FINAL TEST sequence integrity did not pass. Do not load "
                "the frozen classifier on TEST until all audit failures are resolved."
            ),

        "interpretation": [
            (
                "All 200 TEST sequences are independently re-opened and "
                "checked against preparation-manifest SHA-256 hashes."
            ),
            (
                "Source indices are independently recomputed from the exact "
                "frozen round(linspace()) temporal-sampling rule."
            ),
            (
                "Saved masks and timestamps must correspond exactly to the "
                "selected source landmark frames."
            ),
            (
                "Shoulder-centering and unit shoulder-width invariants verify "
                "the intended body-centred normalization mathematically."
            ),
            (
                "Missing-hand coordinate blocks must remain zero whenever "
                "their presence mask is zero."
            ),
            (
                "This audit performs no classifier inference and reveals no "
                "TEST classification performance."
            ),
        ],

        "evidence_files": {
            "issues_csv":
                str(
                    issues_csv
                ),

            "details_csv":
                str(
                    detail_csv
                ),

            "class_audit_csv":
                str(
                    class_csv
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
    print("=" * 92)
    print("PHASE 4B.2 TEST SEQUENCE AUDIT RESULT")
    print("=" * 92)
    print(
        "Manifest rows                 : "
        f"{len(rows)}/{EXPECTED_TOTAL}"
    )
    print(
        "Independent integrity PASS    : "
        f"{len(rows) - len(issue_rows)}/{EXPECTED_TOTAL}"
    )
    print(
        "Independent integrity FAIL    : "
        f"{len(issue_rows)}"
    )
    print(
        "Duplicate source hashes       : "
        f"{duplicate_source_hashes}"
    )
    print(
        "Duplicate output hashes       : "
        f"{duplicate_output_hashes}"
    )
    print(
        "Exact source-index rule PASS  : "
        f"{exact_source_index_pass}/{EXPECTED_TOTAL}"
    )
    print(
        "Source masks match PASS       : "
        f"{source_mask_match_pass}/{EXPECTED_TOTAL}"
    )
    print(
        "Source timestamps match PASS  : "
        f"{source_timestamp_match_pass}/{EXPECTED_TOTAL}"
    )
    print(
        "Shoulder-scale source PASS    : "
        f"{shoulder_scale_match_pass}/{EXPECTED_TOTAL}"
    )
    print(
        "Max shoulder midpoint error   : "
        f"{max_center_error_seen:.10g}"
    )
    print(
        "Max shoulder distance error   : "
        f"{max_shoulder_distance_error_seen:.10g}"
    )
    print(
        "Max saved/source scale error  : "
        f"{max_shoulder_scale_error_seen:.10g}"
    )
    print()
    print(
        "FINAL INDEPENDENT AUDIT       : "
        f"{final_status}"
    )
    print()
    print(
        "Classifier inference          : NO"
    )
    print(
        "TEST classification metrics   : NO"
    )
    print()
    print(
        f"Summary:\n{summary_json}"
    )
    print()

    if final_status == "PASS":
        print("NEXT:")
        print(
            "ONE final evaluation of the frozen Model v1 on the "
            "independently audited 200-sequence TEST split."
        )
    else:
        print(
            "STOP. Do not run final TEST classifier inference."
        )


if __name__ == "__main__":
    main()
