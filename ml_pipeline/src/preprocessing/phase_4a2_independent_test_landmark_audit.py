from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 4A.2 — Independent TEST Landmark Audit
# =============================================================================
#
# Purpose
# -------
# Independently verify the 200 TEST landmark outputs created in Phase 4A.1
# before any TEST sequence preparation or classifier inference.
#
# This audit DOES NOT call the Phase 2B extractor/validator and DOES NOT load
# the classifier. It re-opens raw videos/NPZ outputs independently and checks:
#   - 20 classes x 10 TEST clips = 200
#   - manifest integrity
#   - source/output SHA-256 integrity
#   - no duplicate source/output hashes
#   - features shape [decoded_frames, 258]
#   - masks shape [decoded_frames, 3]
#   - finite feature values
#   - binary presence masks
#   - missing-hand zero-fill invariants
#   - decoded-frame / feature-frame consistency
#   - pose/hand coverage recomputed from masks and compared with manifest
#   - no zero-hand videos
#
# Tracking REVIEW is retained as a QC warning, not treated as structural failure.
# TEST classification metrics are NOT calculated here.
# =============================================================================

import csv
import hashlib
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

RAW_TEST_DIR = DATASET_DIR / "01_raw_videos" / "test"
LANDMARK_TEST_DIR = DATASET_DIR / "03_landmarks" / "test"
EXTRACTION_REPORT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "landmark_extraction"
    / "test"
)
AUDIT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "landmark_audit"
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
FEATURE_WIDTH = 258
MASK_WIDTH = 3

POSE_SLICE = slice(0, 132)
LEFT_HAND_SLICE = slice(132, 195)
RIGHT_HAND_SLICE = slice(195, 258)

FLOAT_TOL = 1e-5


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
        "\nINDEPENDENT TEST LANDMARK AUDIT ABORTED\n"
        "=======================================\n"
        + message
    )


def latest_file(root: Path, pattern: str):
    candidates = sorted(
        root.glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        fail(f"No file matching {pattern!r} found under:\n{root}")
    return candidates[0]


def compare_close(actual, expected, tolerance=0.02):
    return abs(float(actual) - float(expected)) <= tolerance


def recompute_longest_streak(any_hand):
    longest = 0
    current = 0
    for value in any_hand.astype(bool):
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def recompute_active_span(any_hand):
    indices = np.flatnonzero(any_hand)
    if len(indices) == 0:
        return {
            "first_hand_frame": -1,
            "last_hand_frame": -1,
            "active_span_frames": 0,
            "active_hand_frames": 0,
            "active_hand_coverage_percent": 0.0,
        }

    first = int(indices[0])
    last = int(indices[-1])
    span = last - first + 1
    active = int(any_hand[first:last + 1].sum())
    coverage = 100.0 * active / span if span > 0 else 0.0

    return {
        "first_hand_frame": first,
        "last_hand_frame": last,
        "active_span_frames": span,
        "active_hand_frames": active,
        "active_hand_coverage_percent": coverage,
    }


def main():
    print("=" * 92)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 4A.2 — INDEPENDENT TEST LANDMARK AUDIT")
    print("=" * 92)
    print()

    if not FINAL_FREEZE_MANIFEST.exists():
        fail(f"Final model freeze manifest is missing:\n{FINAL_FREEZE_MANIFEST}")

    with FINAL_FREEZE_MANIFEST.open("r", encoding="utf-8") as file:
        freeze = json.load(file)

    if freeze.get("freeze_status") != "FROZEN":
        fail("Final model manifest does not report FROZEN.")

    manifest_path = latest_file(
        EXTRACTION_REPORT_DIR,
        "test_landmark_manifest_*.csv",
    )
    extraction_summary_path = latest_file(
        EXTRACTION_REPORT_DIR,
        "test_landmark_summary_*.json",
    )

    manifest = pd.read_csv(manifest_path)

    with extraction_summary_path.open("r", encoding="utf-8") as file:
        extraction_summary = json.load(file)

    if extraction_summary.get("classifier_inference_performed") is not False:
        fail("Extraction summary unexpectedly reports classifier inference.")
    if extraction_summary.get("test_metrics_calculated") is not False:
        fail("Extraction summary unexpectedly reports TEST metrics.")

    if len(manifest) != EXPECTED_TOTAL:
        fail(f"Expected {EXPECTED_TOTAL} manifest rows, found {len(manifest)}.")

    required_columns = {
        "split","sign","video","relative_video_path","output_npz",
        "source_sha256","output_sha256","error","npz_validated",
        "decoded_frames","feature_frames","feature_width","status",
        "pose_percent","either_hand_frames","either_hand_percent",
        "left_hand_frames","right_hand_frames","both_hands_frames",
        "active_hand_coverage_percent","longest_continuous_hand_streak",
    }

    missing_columns = sorted(required_columns - set(manifest.columns))
    if missing_columns:
        fail(
            "Extraction manifest is missing required columns:\n"
            + "\n".join(missing_columns)
        )

    class_counts = Counter(manifest["sign"].astype(str).tolist())

    if sorted(class_counts) != sorted(EXPECTED_LABELS):
        fail("Manifest class set does not match frozen label set.")

    bad_counts = {
        label: count
        for label, count in class_counts.items()
        if count != EXPECTED_PER_CLASS
    }
    if bad_counts:
        fail(f"Unexpected TEST class counts: {bad_counts}")

    duplicate_source_manifest = int(
        manifest["source_sha256"].astype(str).duplicated().sum()
    )
    duplicate_output_manifest = int(
        manifest["output_sha256"].astype(str).duplicated().sum()
    )

    audit_rows = []
    structural_failures = 0
    hash_failures = 0
    metric_mismatches = 0
    zero_hand_videos = 0
    pose_not_full = 0
    missing_hand_zero_fill_failures = 0

    actual_source_hashes = []
    actual_output_hashes = []

    for index, row in manifest.iterrows():
        issues = []

        label = str(row["sign"])
        video_name = str(row["video"])

        relative_video = Path(str(row["relative_video_path"]))
        raw_path = RAW_TEST_DIR / relative_video

        npz_path = DATASET_DIR / Path(str(row["output_npz"]))

        if str(row["split"]).lower() != "test":
            issues.append("SPLIT_NOT_TEST")

        if not raw_path.exists():
            issues.append("RAW_VIDEO_MISSING")
            actual_source_sha = ""
        else:
            actual_source_sha = sha256_file(raw_path)
            actual_source_hashes.append(actual_source_sha)

            if actual_source_sha != str(row["source_sha256"]):
                issues.append("SOURCE_SHA256_MISMATCH")
                hash_failures += 1

        if not npz_path.exists():
            issues.append("NPZ_MISSING")
            actual_output_sha = ""
        else:
            actual_output_sha = sha256_file(npz_path)
            actual_output_hashes.append(actual_output_sha)

            if actual_output_sha != str(row["output_sha256"]):
                issues.append("OUTPUT_SHA256_MISMATCH")
                hash_failures += 1

        decoded_frames = int(row["decoded_frames"])
        feature_frames_manifest = int(row["feature_frames"])
        feature_width_manifest = int(row["feature_width"])

        recomputed = {}

        if npz_path.exists():
            try:
                with np.load(npz_path, allow_pickle=False) as data:
                    keys = set(data.files)

                    if "features" not in keys:
                        issues.append("NPZ_FEATURES_KEY_MISSING")
                    if "masks" not in keys:
                        issues.append("NPZ_MASKS_KEY_MISSING")

                    if "features" in keys:
                        features = np.asarray(data["features"])
                    else:
                        features = None

                    if "masks" in keys:
                        masks = np.asarray(data["masks"])
                    else:
                        masks = None

                if features is not None:
                    if features.ndim != 2:
                        issues.append("FEATURES_NOT_2D")
                    else:
                        if features.shape[1] != FEATURE_WIDTH:
                            issues.append("FEATURE_WIDTH_NOT_258")
                        if features.shape[0] != decoded_frames:
                            issues.append("FEATURE_FRAMES_NE_DECODED")
                        if features.shape[0] != feature_frames_manifest:
                            issues.append("FEATURE_FRAMES_NE_MANIFEST")

                    if not np.isfinite(features).all():
                        issues.append("FEATURES_NAN_OR_INF")

                if masks is not None:
                    if masks.ndim != 2 or masks.shape[1] != MASK_WIDTH:
                        issues.append("MASK_SHAPE_INVALID")
                    elif features is not None and masks.shape[0] != features.shape[0]:
                        issues.append("MASK_FRAMES_NE_FEATURE_FRAMES")

                    unique_mask_values = set(np.unique(masks).tolist())
                    if not unique_mask_values.issubset({0, 1, 0.0, 1.0, False, True}):
                        issues.append("MASK_NOT_BINARY")

                if features is not None and masks is not None:
                    pose_mask = masks[:, 0].astype(bool)
                    left_mask = masks[:, 1].astype(bool)
                    right_mask = masks[:, 2].astype(bool)
                    any_hand = np.logical_or(left_mask, right_mask)
                    both_hands = np.logical_and(left_mask, right_mask)

                    frames = len(masks)

                    recomputed["pose_frames"] = int(pose_mask.sum())
                    recomputed["pose_percent"] = 100.0 * pose_mask.mean()
                    recomputed["left_hand_frames"] = int(left_mask.sum())
                    recomputed["left_hand_percent"] = 100.0 * left_mask.mean()
                    recomputed["right_hand_frames"] = int(right_mask.sum())
                    recomputed["right_hand_percent"] = 100.0 * right_mask.mean()
                    recomputed["either_hand_frames"] = int(any_hand.sum())
                    recomputed["either_hand_percent"] = 100.0 * any_hand.mean()
                    recomputed["both_hands_frames"] = int(both_hands.sum())
                    recomputed["both_hands_percent"] = 100.0 * both_hands.mean()
                    recomputed["longest_continuous_hand_streak"] = (
                        recompute_longest_streak(any_hand)
                    )
                    recomputed.update(recompute_active_span(any_hand))

                    if int(any_hand.sum()) == 0:
                        zero_hand_videos += 1
                        issues.append("ZERO_HAND_VIDEO")

                    if not bool(np.all(pose_mask)):
                        pose_not_full += 1

                    # Exact missing-hand invariant: if a hand presence mask is 0,
                    # all 63 coordinates for that hand must remain zero.
                    missing_left = ~left_mask
                    missing_right = ~right_mask

                    if missing_left.any():
                        left_missing_values = features[
                            missing_left,
                            LEFT_HAND_SLICE,
                        ]
                        if not np.all(np.abs(left_missing_values) <= FLOAT_TOL):
                            issues.append("LEFT_HAND_MISSING_NOT_ZERO")
                            missing_hand_zero_fill_failures += 1

                    if missing_right.any():
                        right_missing_values = features[
                            missing_right,
                            RIGHT_HAND_SLICE,
                        ]
                        if not np.all(np.abs(right_missing_values) <= FLOAT_TOL):
                            issues.append("RIGHT_HAND_MISSING_NOT_ZERO")
                            missing_hand_zero_fill_failures += 1

                    # Independently compare mask-derived QC metrics with
                    # extraction manifest values.
                    comparisons = {
                        "pose_percent": float(row["pose_percent"]),
                        "left_hand_frames": int(row["left_hand_frames"]),
                        "right_hand_frames": int(row["right_hand_frames"]),
                        "either_hand_frames": int(row["either_hand_frames"]),
                        "either_hand_percent": float(row["either_hand_percent"]),
                        "both_hands_frames": int(row["both_hands_frames"]),
                        "active_hand_coverage_percent": float(
                            row["active_hand_coverage_percent"]
                        ),
                        "longest_continuous_hand_streak": int(
                            row["longest_continuous_hand_streak"]
                        ),
                    }

                    for key, manifest_value in comparisons.items():
                        recomputed_value = recomputed[key]

                        if isinstance(manifest_value, float):
                            match = compare_close(
                                recomputed_value,
                                manifest_value,
                                tolerance=0.02,
                            )
                        else:
                            match = int(recomputed_value) == int(manifest_value)

                        if not match:
                            issues.append(f"QC_MISMATCH_{key.upper()}")
                            metric_mismatches += 1

            except Exception as exc:
                issues.append(f"NPZ_READ_ERROR:{type(exc).__name__}")

        if feature_width_manifest != FEATURE_WIDTH:
            issues.append("MANIFEST_FEATURE_WIDTH_NOT_258")
        if feature_frames_manifest != decoded_frames:
            issues.append("MANIFEST_FEATURE_FRAMES_NE_DECODED")
        if str(row.get("error", "")).strip() not in {"", "nan"}:
            issues.append("EXTRACTION_ERROR_RECORDED")

        structural_issue = any(
            issue.startswith(prefix)
            for issue in issues
            for prefix in (
                "RAW_",
                "NPZ_",
                "FEATURE",
                "MASK_",
                "MANIFEST_",
                "EXTRACTION_",
                "LEFT_HAND_MISSING",
                "RIGHT_HAND_MISSING",
            )
        )

        if structural_issue:
            structural_failures += 1

        audit_rows.append(
            {
                "row_number": index + 1,
                "sign": label,
                "video": video_name,
                "raw_exists": raw_path.exists(),
                "npz_exists": npz_path.exists(),
                "source_sha256_match": (
                    bool(actual_source_sha)
                    and actual_source_sha == str(row["source_sha256"])
                ),
                "output_sha256_match": (
                    bool(actual_output_sha)
                    and actual_output_sha == str(row["output_sha256"])
                ),
                "decoded_frames": decoded_frames,
                "feature_frames": feature_frames_manifest,
                "feature_width": feature_width_manifest,
                "extraction_status": str(row["status"]),
                "audit_status": "PASS" if not issues else "FAIL",
                "issues": ";".join(issues),
            }
        )

    duplicate_source_actual = (
        len(actual_source_hashes) - len(set(actual_source_hashes))
    )
    duplicate_output_actual = (
        len(actual_output_hashes) - len(set(actual_output_hashes))
    )

    pass_count = sum(row["audit_status"] == "PASS" for row in audit_rows)
    fail_count = EXPECTED_TOTAL - pass_count

    final_status = (
        "PASS"
        if (
            structural_failures == 0
            and hash_failures == 0
            and metric_mismatches == 0
            and duplicate_source_manifest == 0
            and duplicate_output_manifest == 0
            and duplicate_source_actual == 0
            and duplicate_output_actual == 0
            and zero_hand_videos == 0
            and missing_hand_zero_fill_failures == 0
            and fail_count == 0
        )
        else "FAIL"
    )

    review_counts = (
        manifest.loc[manifest["status"].astype(str) == "REVIEW", "sign"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    overall_status_counts = (
        manifest["status"].astype(str).value_counts().to_dict()
    )

    frame_stats = {
        "minimum": int(manifest["decoded_frames"].min()),
        "maximum": int(manifest["decoded_frames"].max()),
        "mean": float(manifest["decoded_frames"].mean()),
        "median": float(manifest["decoded_frames"].median()),
    }

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    issues_csv = AUDIT_DIR / f"test_landmark_audit_rows_{stamp}.csv"
    summary_json = AUDIT_DIR / f"test_landmark_audit_summary_{stamp}.json"
    class_csv = AUDIT_DIR / f"test_landmark_class_audit_{stamp}.csv"

    pd.DataFrame(audit_rows).to_csv(
        issues_csv,
        index=False,
        encoding="utf-8-sig",
    )

    class_rows = []
    for label in EXPECTED_LABELS:
        class_df = manifest[manifest["sign"].astype(str) == label]
        class_rows.append(
            {
                "sign": label,
                "videos": int(len(class_df)),
                "pass_tracking_screen": int(
                    (class_df["status"].astype(str) == "PASS").sum()
                ),
                "review_tracking_screen": int(
                    (class_df["status"].astype(str) == "REVIEW").sum()
                ),
                "mean_pose_percent": float(class_df["pose_percent"].mean()),
                "mean_either_hand_percent": float(
                    class_df["either_hand_percent"].mean()
                ),
                "mean_active_hand_coverage_percent": float(
                    class_df["active_hand_coverage_percent"].mean()
                ),
            }
        )

    pd.DataFrame(class_rows).to_csv(
        class_csv,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "phase": "Phase 4A.2 Independent TEST Landmark Audit",
        "generated_utc": utc_now(),
        "dataset_version": "Dataset v1",
        "split": "test",
        "classifier_inference_performed": False,
        "test_classification_metrics_calculated": False,

        "input_evidence": {
            "extraction_manifest_csv": str(manifest_path),
            "extraction_summary_json": str(extraction_summary_path),
            "final_model_freeze_manifest": str(FINAL_FREEZE_MANIFEST),
        },

        "inventory": {
            "videos_expected": EXPECTED_TOTAL,
            "manifest_rows": int(len(manifest)),
            "classes_expected": EXPECTED_CLASSES,
            "classes_found": int(len(class_counts)),
            "expected_per_class": EXPECTED_PER_CLASS,
            "class_counts": dict(sorted(class_counts.items())),
        },

        "integrity_results": {
            "audit_pass_rows": int(pass_count),
            "audit_fail_rows": int(fail_count),
            "structural_failures": int(structural_failures),
            "hash_failures": int(hash_failures),
            "qc_metric_mismatches": int(metric_mismatches),
            "duplicate_source_hashes_manifest": int(
                duplicate_source_manifest
            ),
            "duplicate_output_hashes_manifest": int(
                duplicate_output_manifest
            ),
            "duplicate_source_hashes_recomputed": int(
                duplicate_source_actual
            ),
            "duplicate_output_hashes_recomputed": int(
                duplicate_output_actual
            ),
            "zero_hand_videos": int(zero_hand_videos),
            "pose_not_100_percent_videos": int(pose_not_full),
            "missing_hand_zero_fill_failures": int(
                missing_hand_zero_fill_failures
            ),
        },

        "tracking_qc": {
            "extraction_status_counts": overall_status_counts,
            "review_count": int(
                (manifest["status"].astype(str) == "REVIEW").sum()
            ),
            "review_counts_by_sign": {
                str(k): int(v)
                for k, v in review_counts.items()
            },
            "review_is_structural_failure": False,
        },

        "decoded_frame_statistics": frame_stats,
        "feature_width": FEATURE_WIDTH,
        "mask_width": MASK_WIDTH,

        "final_audit_status": final_status,

        "decision": (
            "TEST landmark integrity passed independently. "
            "Proceed to frozen 64-frame TEST sequence preparation."
            if final_status == "PASS"
            else
            "TEST landmark integrity did not pass. Do not prepare sequences "
            "or evaluate the model until the audit issue is resolved."
        ),

        "evidence_files": {
            "row_audit_csv": str(issues_csv),
            "class_audit_csv": str(class_csv),
            "summary_json": str(summary_json),
        },
    }

    with summary_json.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("Independent audit rows      :", f"{pass_count}/{EXPECTED_TOTAL} PASS")
    print("Structural failures         :", structural_failures)
    print("Hash failures               :", hash_failures)
    print("QC metric mismatches        :", metric_mismatches)
    print("Duplicate source hashes     :", duplicate_source_actual)
    print("Duplicate output hashes     :", duplicate_output_actual)
    print("Zero-hand videos            :", zero_hand_videos)
    print("Pose <100% videos           :", pose_not_full)
    print("Missing-hand zero failures  :", missing_hand_zero_fill_failures)
    print()
    print("Tracking screen:")
    print("  PASS                      :", overall_status_counts.get("PASS", 0))
    print("  REVIEW                    :", overall_status_counts.get("REVIEW", 0))
    print()
    print("FINAL INDEPENDENT AUDIT     :", final_status)
    print()
    print("Classifier inference        : NO")
    print("TEST classification metrics : NO")
    print()
    print(f"Summary:\n{summary_json}")
    print()
    if final_status == "PASS":
        print("NEXT:")
        print(
            "Frozen 64-frame TEST sequence preparation, then independent "
            "TEST sequence audit."
        )
    else:
        print("STOP. Do not prepare TEST sequences.")


if __name__ == "__main__":
    main()
