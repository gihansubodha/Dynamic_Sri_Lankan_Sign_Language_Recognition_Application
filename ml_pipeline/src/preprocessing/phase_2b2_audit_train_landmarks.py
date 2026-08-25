from pathlib import Path
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np


# =============================================================================
# Sinhala Sign Language App
# PHASE 2B.2 - TRAIN LANDMARK EXTRACTION AUDIT
# =============================================================================
#
# Purpose
# -------
# Audit the completed TRAIN landmark extraction WITHOUT rerunning MediaPipe.
#
# Critical integrity checks:
#   - exactly 600 TRAIN records
#   - exactly 20 classes
#   - exactly 30 videos per class
#   - zero extraction errors
#   - every NPZ exists
#   - every NPZ reopens successfully
#   - features shape = [frames, 258]
#   - masks shape = [frames, 3]
#   - timestamps match frames and increase strictly
#   - finite feature values only
#   - masks contain only 0/1
#   - recorded output SHA-256 still matches the NPZ file
#
# Tracking-quality analysis:
#   - class-level PASS/REVIEW rates
#   - hand coverage and tracking streak statistics
#   - flag counts
#   - systematic-review classes
#
# IMPORTANT:
# Tracking REVIEW flags are screening evidence, not automatic reasons to
# discard or recollect recordings. Critical structural failures and
# landmark-coverage review are deliberately reported separately.
# =============================================================================


SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

REPORT_ROOT = (
    DATASET_DIR
    / "02_processed"
    / "landmark_extraction"
    / "train"
)

EXPECTED_CLASSES = 20
EXPECTED_PER_CLASS = 30
EXPECTED_TOTAL = 600
EXPECTED_FEATURE_WIDTH = 258
EXPECTED_MASK_WIDTH = 3

# A class is highlighted as systematic if at least 20% of its TRAIN videos
# receive a QC REVIEW flag. This is a review threshold, not a rejection rule.
SYSTEMATIC_REVIEW_RATE_PERCENT = 20.0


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


def latest_manifest():
    manifests = sorted(
        REPORT_ROOT.glob("train_landmark_manifest_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not manifests:
        raise SystemExit(
            "ERROR: no TRAIN landmark manifest found under:\n"
            f"{REPORT_ROOT}"
        )

    return manifests[0]


def read_csv(path: Path):
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def percentile(values, q):
    if not values:
        return None

    return round(
        float(
            np.percentile(
                np.asarray(values, dtype=np.float64),
                q,
            )
        ),
        3,
    )


def describe(values):
    clean = [
        float(value)
        for value in values
        if value is not None
    ]

    if not clean:
        return {
            "min": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "max": None,
        }

    arr = np.asarray(clean, dtype=np.float64)

    return {
        "min": round(float(np.min(arr)), 3),
        "p25": percentile(clean, 25),
        "median": percentile(clean, 50),
        "mean": round(float(np.mean(arr)), 3),
        "p75": percentile(clean, 75),
        "max": round(float(np.max(arr)), 3),
    }


def validate_npz(npz_path: Path, expected_hash: str):
    issues = []

    if not npz_path.exists():
        return {
            "ok": False,
            "issues": ["NPZ_MISSING"],
            "actual_sha256": "",
            "frames": None,
        }

    try:
        actual_hash = sha256_file(npz_path)

        if expected_hash and actual_hash.lower() != expected_hash.lower():
            issues.append("OUTPUT_SHA256_MISMATCH")

        with np.load(npz_path, allow_pickle=False) as data:
            required = {
                "features",
                "masks",
                "timestamps_ms",
                "decoded_frames",
            }

            missing = sorted(required - set(data.files))

            if missing:
                issues.append(
                    "NPZ_MISSING_KEYS:"
                    + ",".join(missing)
                )
                return {
                    "ok": False,
                    "issues": issues,
                    "actual_sha256": actual_hash,
                    "frames": None,
                }

            features = data["features"]
            masks = data["masks"]
            timestamps = data["timestamps_ms"]
            decoded_frames = int(data["decoded_frames"])

            if features.ndim != 2:
                issues.append(
                    f"FEATURES_NOT_2D:{features.shape}"
                )
            elif features.shape[1] != EXPECTED_FEATURE_WIDTH:
                issues.append(
                    "FEATURE_WIDTH_MISMATCH:"
                    f"{features.shape[1]}"
                )

            if masks.ndim != 2:
                issues.append(
                    f"MASKS_NOT_2D:{masks.shape}"
                )
            elif masks.shape[1] != EXPECTED_MASK_WIDTH:
                issues.append(
                    "MASK_WIDTH_MISMATCH:"
                    f"{masks.shape[1]}"
                )

            if timestamps.ndim != 1:
                issues.append(
                    f"TIMESTAMPS_NOT_1D:{timestamps.shape}"
                )

            if features.ndim == 2:
                frames = int(features.shape[0])

                if frames <= 0:
                    issues.append("ZERO_FEATURE_FRAMES")

                if masks.ndim == 2 and masks.shape[0] != frames:
                    issues.append("MASK_FRAME_COUNT_MISMATCH")

                if (
                    timestamps.ndim == 1
                    and timestamps.shape[0] != frames
                ):
                    issues.append(
                        "TIMESTAMP_FRAME_COUNT_MISMATCH"
                    )

                if decoded_frames != frames:
                    issues.append(
                        "DECODED_FRAMES_METADATA_MISMATCH"
                    )
            else:
                frames = None

            if not np.isfinite(features).all():
                issues.append("NONFINITE_FEATURE_VALUE")

            if not np.isin(masks, [0, 1]).all():
                issues.append("INVALID_MASK_VALUE")

            if (
                timestamps.ndim == 1
                and len(timestamps) > 1
                and np.any(np.diff(timestamps) <= 0)
            ):
                issues.append(
                    "NONINCREASING_TIMESTAMPS"
                )

        return {
            "ok": not issues,
            "issues": issues,
            "actual_sha256": actual_hash,
            "frames": frames,
        }

    except Exception as exc:
        return {
            "ok": False,
            "issues": [
                "NPZ_READ_ERROR:"
                f"{type(exc).__name__}:{exc}"
            ],
            "actual_sha256": "",
            "frames": None,
        }


def write_csv(path: Path, rows, fieldnames):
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
                    key: row.get(key, "")
                    for key in fieldnames
                }
            )


def main():
    if not REPORT_ROOT.exists():
        raise SystemExit(
            "ERROR: TRAIN extraction report directory not found:\n"
            f"{REPORT_ROOT}"
        )

    manifest_path = latest_manifest()
    rows = read_csv(manifest_path)

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    audit_dir = (
        DATASET_DIR
        / "02_processed"
        / "landmark_audit"
        / "train"
    )
    audit_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    class_csv = (
        audit_dir
        / f"train_landmark_class_audit_{stamp}.csv"
    )

    issue_csv = (
        audit_dir
        / f"train_landmark_integrity_issues_{stamp}.csv"
    )

    summary_json = (
        audit_dir
        / f"train_landmark_audit_summary_{stamp}.json"
    )

    print("=" * 80)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 2B.2 - TRAIN LANDMARK EXTRACTION AUDIT")
    print("=" * 80)
    print(f"Manifest: {manifest_path}")
    print(f"Rows    : {len(rows)}")
    print()

    # -------------------------------------------------------------------------
    # Dataset/manifest structure
    # -------------------------------------------------------------------------
    class_counter = Counter(
        row.get("sign", "")
        for row in rows
    )

    status_counter = Counter(
        row.get("status", "")
        for row in rows
    )

    flag_counter = Counter()

    for row in rows:
        flags = (
            row.get("flags", "")
            or ""
        )

        for flag in flags.split(";"):
            flag = flag.strip()

            if flag:
                flag_counter[flag] += 1

    critical_failures = []

    if len(rows) != EXPECTED_TOTAL:
        critical_failures.append(
            f"TOTAL_RECORDS:{len(rows)}"
            f"_EXPECTED:{EXPECTED_TOTAL}"
        )

    if len(class_counter) != EXPECTED_CLASSES:
        critical_failures.append(
            f"CLASS_COUNT:{len(class_counter)}"
            f"_EXPECTED:{EXPECTED_CLASSES}"
        )

    for sign, count in sorted(class_counter.items()):
        if count != EXPECTED_PER_CLASS:
            critical_failures.append(
                f"CLASS_{sign}_COUNT:{count}"
                f"_EXPECTED:{EXPECTED_PER_CLASS}"
            )

    extraction_errors = [
        row
        for row in rows
        if row.get("status") == "ERROR"
        or (row.get("error") or "").strip()
    ]

    if extraction_errors:
        critical_failures.append(
            f"EXTRACTION_ERRORS:{len(extraction_errors)}"
        )

    # -------------------------------------------------------------------------
    # Revalidate every generated NPZ and its recorded output hash
    # -------------------------------------------------------------------------
    integrity_issue_rows = []
    npz_ok_count = 0

    for index, row in enumerate(
        rows,
        start=1,
    ):
        output_relative = row.get(
            "output_npz",
            "",
        )

        npz_path = (
            DATASET_DIR
            / Path(output_relative)
        )

        result = validate_npz(
            npz_path,
            row.get(
                "output_sha256",
                "",
            ),
        )

        if result["ok"]:
            npz_ok_count += 1
        else:
            integrity_issue_rows.append(
                {
                    "sign":
                        row.get("sign", ""),
                    "video":
                        row.get("video", ""),
                    "output_npz":
                        output_relative,
                    "issues":
                        ";".join(
                            result["issues"]
                        ),
                }
            )

        if index % 50 == 0 or index == len(rows):
            print(
                f"NPZ integrity check: "
                f"{index}/{len(rows)}"
            )

    if integrity_issue_rows:
        critical_failures.append(
            "NPZ_INTEGRITY_FAILURES:"
            f"{len(integrity_issue_rows)}"
        )

    # -------------------------------------------------------------------------
    # Class-level tracking analysis
    # -------------------------------------------------------------------------
    class_rows = []
    systematic_review_classes = []

    for sign in sorted(class_counter):
        sign_rows = [
            row
            for row in rows
            if row.get("sign") == sign
        ]

        pass_count = sum(
            row.get("status") == "PASS"
            for row in sign_rows
        )

        review_count = sum(
            row.get("status") == "REVIEW"
            for row in sign_rows
        )

        review_rate = (
            review_count
            / len(sign_rows)
            * 100.0
            if sign_rows
            else 0.0
        )

        pose_values = [
            safe_float(
                row.get("pose_percent")
            )
            for row in sign_rows
        ]

        hand_values = [
            safe_float(
                row.get(
                    "either_hand_percent"
                )
            )
            for row in sign_rows
        ]

        active_values = [
            safe_float(
                row.get(
                    "active_hand_coverage_percent"
                )
            )
            for row in sign_rows
        ]

        streak_values = [
            safe_float(
                row.get(
                    "longest_continuous_hand_streak"
                )
            )
            for row in sign_rows
        ]

        pose_stats = describe(pose_values)
        hand_stats = describe(hand_values)
        active_stats = describe(active_values)
        streak_stats = describe(streak_values)

        systematic = (
            review_rate
            >= SYSTEMATIC_REVIEW_RATE_PERCENT
        )

        if systematic:
            systematic_review_classes.append(
                {
                    "sign": sign,
                    "review_count": review_count,
                    "review_rate_percent":
                        round(review_rate, 2),
                }
            )

        class_rows.append(
            {
                "sign": sign,
                "videos": len(sign_rows),
                "pass_count": pass_count,
                "review_count": review_count,
                "review_rate_percent":
                    round(review_rate, 2),

                "mean_pose_percent":
                    pose_stats["mean"],
                "min_pose_percent":
                    pose_stats["min"],

                "mean_any_hand_percent":
                    hand_stats["mean"],
                "min_any_hand_percent":
                    hand_stats["min"],

                "mean_active_hand_coverage_percent":
                    active_stats["mean"],
                "min_active_hand_coverage_percent":
                    active_stats["min"],

                "mean_longest_hand_streak":
                    streak_stats["mean"],
                "min_longest_hand_streak":
                    streak_stats["min"],

                "systematic_tracking_review":
                    systematic,
            }
        )

    # -------------------------------------------------------------------------
    # Overall quantitative summaries
    # -------------------------------------------------------------------------
    pose_all = [
        safe_float(
            row.get("pose_percent")
        )
        for row in rows
    ]

    hand_all = [
        safe_float(
            row.get("either_hand_percent")
        )
        for row in rows
    ]

    active_all = [
        safe_float(
            row.get(
                "active_hand_coverage_percent"
            )
        )
        for row in rows
    ]

    streak_all = [
        safe_float(
            row.get(
                "longest_continuous_hand_streak"
            )
        )
        for row in rows
    ]

    frames_all = [
        safe_int(
            row.get("decoded_frames")
        )
        for row in rows
    ]

    no_hand_videos = sum(
        safe_int(
            row.get("either_hand_frames")
        ) == 0
        for row in rows
    )

    feature_widths = Counter(
        safe_int(
            row.get("feature_width")
        )
        for row in rows
    )

    if feature_widths != Counter(
        {EXPECTED_FEATURE_WIDTH: EXPECTED_TOTAL}
    ):
        critical_failures.append(
            "MANIFEST_FEATURE_WIDTH_INCONSISTENCY"
        )

    audit_status = (
        "FAIL_CRITICAL_INTEGRITY"
        if critical_failures
        else (
            "PASS_WITH_TRACKING_REVIEW"
            if status_counter.get("REVIEW", 0) > 0
            else "PASS"
        )
    )

    # -------------------------------------------------------------------------
    # Save audit evidence
    # -------------------------------------------------------------------------
    write_csv(
        class_csv,
        class_rows,
        [
            "sign",
            "videos",
            "pass_count",
            "review_count",
            "review_rate_percent",
            "mean_pose_percent",
            "min_pose_percent",
            "mean_any_hand_percent",
            "min_any_hand_percent",
            "mean_active_hand_coverage_percent",
            "min_active_hand_coverage_percent",
            "mean_longest_hand_streak",
            "min_longest_hand_streak",
            "systematic_tracking_review",
        ],
    )

    write_csv(
        issue_csv,
        integrity_issue_rows,
        [
            "sign",
            "video",
            "output_npz",
            "issues",
        ],
    )

    summary = {
        "phase":
            "Phase 2B.2 TRAIN Landmark Extraction Audit",

        "generated_utc":
            utc_now_iso(),

        "source_manifest":
            str(manifest_path),

        "expected": {
            "classes": EXPECTED_CLASSES,
            "videos_per_class":
                EXPECTED_PER_CLASS,
            "total_videos":
                EXPECTED_TOTAL,
            "feature_width":
                EXPECTED_FEATURE_WIDTH,
            "mask_width":
                EXPECTED_MASK_WIDTH,
        },

        "observed": {
            "manifest_rows":
                len(rows),
            "classes":
                len(class_counter),
            "class_counts":
                dict(
                    sorted(
                        class_counter.items()
                    )
                ),
            "status_counts":
                dict(status_counter),
            "flag_counts":
                dict(flag_counter),
            "npz_integrity_pass":
                npz_ok_count,
            "npz_integrity_fail":
                len(
                    integrity_issue_rows
                ),
            "extraction_errors":
                len(extraction_errors),
            "videos_with_zero_hand_detection":
                no_hand_videos,
            "feature_width_counts":
                {
                    str(key): value
                    for key, value
                    in feature_widths.items()
                },
        },

        "overall_tracking_statistics": {
            "pose_percent":
                describe(pose_all),
            "any_hand_percent":
                describe(hand_all),
            "active_hand_coverage_percent":
                describe(active_all),
            "longest_continuous_hand_streak":
                describe(streak_all),
            "decoded_frames":
                describe(frames_all),
        },

        "systematic_review_definition": {
            "minimum_review_rate_percent":
                SYSTEMATIC_REVIEW_RATE_PERCENT,
            "meaning":
                (
                    "Class is highlighted for "
                    "tracking analysis only; "
                    "this is not a dataset "
                    "rejection rule."
                ),
        },

        "systematic_review_classes":
            systematic_review_classes,

        "critical_failures":
            critical_failures,

        "final_audit_status":
            audit_status,

        "interpretation": [
            (
                "Structural/NPZ integrity and "
                "tracking-quality screening are "
                "reported separately."
            ),
            (
                "A QC REVIEW flag is not an "
                "automatic reason to delete or "
                "recollect a recording."
            ),
            (
                "TEST remains untouched during "
                "development."
            ),
        ],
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
    print("=" * 80)
    print("PHASE 2B.2 AUDIT SUMMARY")
    print("=" * 80)
    print(
        f"Manifest records          : "
        f"{len(rows)}/{EXPECTED_TOTAL}"
    )
    print(
        f"Classes                   : "
        f"{len(class_counter)}/{EXPECTED_CLASSES}"
    )
    print(
        f"PASS                      : "
        f"{status_counter.get('PASS', 0)}"
    )
    print(
        f"REVIEW                    : "
        f"{status_counter.get('REVIEW', 0)}"
    )
    print(
        f"Extraction errors         : "
        f"{len(extraction_errors)}"
    )
    print(
        f"NPZ integrity PASS        : "
        f"{npz_ok_count}/{len(rows)}"
    )
    print(
        f"NPZ integrity failures    : "
        f"{len(integrity_issue_rows)}"
    )
    print(
        f"Zero-hand videos          : "
        f"{no_hand_videos}"
    )
    print()

    if systematic_review_classes:
        print(
            "Classes needing systematic "
            "tracking review:"
        )

        for item in systematic_review_classes:
            print(
                f"  - {item['sign']}: "
                f"{item['review_count']}/"
                f"{EXPECTED_PER_CLASS} "
                f"({item['review_rate_percent']:.1f}%)"
            )
    else:
        print(
            "Systematic tracking-review "
            "classes: none"
        )

    print()
    print(
        f"FINAL AUDIT STATUS: "
        f"{audit_status}"
    )

    if critical_failures:
        print()
        print("Critical failures:")

        for failure in critical_failures:
            print(f"  - {failure}")

    print()
    print(f"Class audit CSV:\n{class_csv}")
    print()
    print(f"Integrity issues CSV:\n{issue_csv}")
    print()
    print(f"Audit summary JSON:\n{summary_json}")
    print()
    print("No raw videos or landmark files were modified.")


if __name__ == "__main__":
    main()
