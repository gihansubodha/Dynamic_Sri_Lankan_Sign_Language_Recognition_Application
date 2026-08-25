from pathlib import Path
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np


# =============================================================================
# Sinhala Sign Language App
# PHASE 2B.3 - VALIDATION LANDMARK EXTRACTION AUDIT
# =============================================================================
#
# Audits the completed VALIDATION landmark extraction without rerunning
# MediaPipe or modifying any raw/landmark files.
#
# It performs:
#   1. Dataset/manifest integrity checks
#   2. Independent re-opening + structural validation of all 200 NPZ files
#   3. SHA-256 verification of generated NPZ files
#   4. Per-class landmark tracking statistics
#   5. TRAIN-vs-VALIDATION tracking comparison when the TRAIN manifest exists
#
# REVIEW flags are tracking-quality screening evidence only. They are not an
# automatic reason to delete/recollect videos.
# =============================================================================


SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]

DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

EXTRACTION_REPORT_ROOT = (
    DATASET_DIR
    / "02_processed"
    / "landmark_extraction"
)

EXPECTED_CLASSES = 20
EXPECTED_VALIDATION_PER_CLASS = 10
EXPECTED_VALIDATION_TOTAL = 200
EXPECTED_FEATURE_WIDTH = 258
EXPECTED_MASK_WIDTH = 3

SYSTEMATIC_REVIEW_RATE_PERCENT = 20.0
LARGE_ACTIVE_COVERAGE_DROP_PP = 15.0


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


def latest_file(folder: Path, pattern: str, required=True):
    files = sorted(
        folder.glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if files:
        return files[0]

    if required:
        raise SystemExit(
            "ERROR: required file not found:\n"
            f"{folder / pattern}"
        )

    return None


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


def describe(values):
    clean = [
        float(v)
        for v in values
        if v is not None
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
        "p25": round(float(np.percentile(arr, 25)), 3),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p75": round(float(np.percentile(arr, 75)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def validate_npz(npz_path: Path, expected_hash: str):
    issues = []

    if not npz_path.exists():
        return {
            "ok": False,
            "issues": ["NPZ_MISSING"],
            "actual_sha256": "",
        }

    try:
        actual_hash = sha256_file(npz_path)

        if (
            expected_hash
            and actual_hash.lower()
            != expected_hash.lower()
        ):
            issues.append(
                "OUTPUT_SHA256_MISMATCH"
            )

        with np.load(
            npz_path,
            allow_pickle=False,
        ) as data:

            required = {
                "features",
                "masks",
                "timestamps_ms",
                "decoded_frames",
            }

            missing = sorted(
                required - set(data.files)
            )

            if missing:
                issues.append(
                    "NPZ_MISSING_KEYS:"
                    + ",".join(missing)
                )

                return {
                    "ok": False,
                    "issues": issues,
                    "actual_sha256":
                        actual_hash,
                }

            features = data["features"]
            masks = data["masks"]
            timestamps = data["timestamps_ms"]
            decoded_frames = int(
                data["decoded_frames"]
            )

            if features.ndim != 2:
                issues.append(
                    f"FEATURES_NOT_2D:"
                    f"{features.shape}"
                )
                frames = None
            else:
                frames = int(
                    features.shape[0]
                )

                if (
                    features.shape[1]
                    != EXPECTED_FEATURE_WIDTH
                ):
                    issues.append(
                        "FEATURE_WIDTH_MISMATCH:"
                        f"{features.shape[1]}"
                    )

                if frames <= 0:
                    issues.append(
                        "ZERO_FEATURE_FRAMES"
                    )

            if masks.ndim != 2:
                issues.append(
                    f"MASKS_NOT_2D:"
                    f"{masks.shape}"
                )
            else:
                if (
                    masks.shape[1]
                    != EXPECTED_MASK_WIDTH
                ):
                    issues.append(
                        "MASK_WIDTH_MISMATCH:"
                        f"{masks.shape[1]}"
                    )

                if (
                    frames is not None
                    and masks.shape[0]
                    != frames
                ):
                    issues.append(
                        "MASK_FRAME_COUNT_MISMATCH"
                    )

            if timestamps.ndim != 1:
                issues.append(
                    "TIMESTAMPS_NOT_1D:"
                    f"{timestamps.shape}"
                )
            elif frames is not None:
                if (
                    timestamps.shape[0]
                    != frames
                ):
                    issues.append(
                        "TIMESTAMP_FRAME_COUNT_MISMATCH"
                    )

                if (
                    len(timestamps) > 1
                    and np.any(
                        np.diff(timestamps)
                        <= 0
                    )
                ):
                    issues.append(
                        "NONINCREASING_TIMESTAMPS"
                    )

            if (
                frames is not None
                and decoded_frames != frames
            ):
                issues.append(
                    "DECODED_FRAMES_METADATA_MISMATCH"
                )

            if not np.isfinite(
                features
            ).all():
                issues.append(
                    "NONFINITE_FEATURE_VALUE"
                )

            if not np.isin(
                masks,
                [0, 1],
            ).all():
                issues.append(
                    "INVALID_MASK_VALUE"
                )

        return {
            "ok": not issues,
            "issues": issues,
            "actual_sha256":
                actual_hash,
        }

    except Exception as exc:
        return {
            "ok": False,
            "issues": [
                "NPZ_READ_ERROR:"
                f"{type(exc).__name__}:"
                f"{exc}"
            ],
            "actual_sha256": "",
        }


def build_class_stats(rows):
    signs = sorted(
        {
            row.get("sign", "")
            for row in rows
        }
    )

    output = []

    for sign in signs:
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

        pose_stats = describe(
            [
                safe_float(
                    row.get("pose_percent")
                )
                for row in sign_rows
            ]
        )

        hand_stats = describe(
            [
                safe_float(
                    row.get(
                        "either_hand_percent"
                    )
                )
                for row in sign_rows
            ]
        )

        active_stats = describe(
            [
                safe_float(
                    row.get(
                        "active_hand_coverage_percent"
                    )
                )
                for row in sign_rows
            ]
        )

        streak_stats = describe(
            [
                safe_float(
                    row.get(
                        "longest_continuous_hand_streak"
                    )
                )
                for row in sign_rows
            ]
        )

        output.append(
            {
                "sign": sign,
                "videos":
                    len(sign_rows),
                "pass_count":
                    pass_count,
                "review_count":
                    review_count,
                "review_rate_percent":
                    round(
                        review_rate,
                        2,
                    ),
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
                    review_rate
                    >= SYSTEMATIC_REVIEW_RATE_PERCENT,
            }
        )

    return output


def class_stats_by_sign(rows):
    return {
        row["sign"]: row
        for row in build_class_stats(
            rows
        )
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
    validation_report_dir = (
        EXTRACTION_REPORT_ROOT
        / "validation"
    )

    train_report_dir = (
        EXTRACTION_REPORT_ROOT
        / "train"
    )

    validation_manifest = latest_file(
        validation_report_dir,
        "validation_landmark_manifest_*.csv",
    )

    train_manifest = latest_file(
        train_report_dir,
        "train_landmark_manifest_*.csv",
        required=False,
    )

    validation_rows = read_csv(
        validation_manifest
    )

    print("=" * 82)
    print("SINHALA SIGN LANGUAGE APP")
    print(
        "PHASE 2B.3 - "
        "VALIDATION LANDMARK EXTRACTION AUDIT"
    )
    print("=" * 82)
    print(
        f"Validation manifest : "
        f"{validation_manifest}"
    )
    print(
        f"Validation rows     : "
        f"{len(validation_rows)}"
    )
    print()

    # -------------------------------------------------------------------------
    # Manifest/dataset integrity
    # -------------------------------------------------------------------------
    class_counter = Counter(
        row.get("sign", "")
        for row in validation_rows
    )

    status_counter = Counter(
        row.get("status", "")
        for row in validation_rows
    )

    flag_counter = Counter()

    for row in validation_rows:
        flags = (
            row.get("flags", "")
            or ""
        )

        for flag in flags.split(";"):
            flag = flag.strip()

            if flag:
                flag_counter[flag] += 1

    critical_failures = []

    if (
        len(validation_rows)
        != EXPECTED_VALIDATION_TOTAL
    ):
        critical_failures.append(
            "TOTAL_RECORDS:"
            f"{len(validation_rows)}"
            "_EXPECTED:"
            f"{EXPECTED_VALIDATION_TOTAL}"
        )

    if (
        len(class_counter)
        != EXPECTED_CLASSES
    ):
        critical_failures.append(
            "CLASS_COUNT:"
            f"{len(class_counter)}"
            "_EXPECTED:"
            f"{EXPECTED_CLASSES}"
        )

    for sign, count in sorted(
        class_counter.items()
    ):
        if (
            count
            != EXPECTED_VALIDATION_PER_CLASS
        ):
            critical_failures.append(
                f"CLASS_{sign}_COUNT:"
                f"{count}_EXPECTED:"
                f"{EXPECTED_VALIDATION_PER_CLASS}"
            )

    extraction_errors = [
        row
        for row in validation_rows
        if (
            row.get("status")
            == "ERROR"
            or (
                row.get("error")
                or ""
            ).strip()
        )
    ]

    if extraction_errors:
        critical_failures.append(
            "EXTRACTION_ERRORS:"
            f"{len(extraction_errors)}"
        )

    # -------------------------------------------------------------------------
    # Re-open and independently validate every validation NPZ
    # -------------------------------------------------------------------------
    integrity_issues = []
    npz_pass = 0

    for index, row in enumerate(
        validation_rows,
        start=1,
    ):
        relative_path = row.get(
            "output_npz",
            "",
        )

        npz_path = (
            DATASET_DIR
            / Path(relative_path)
        )

        result = validate_npz(
            npz_path,
            row.get(
                "output_sha256",
                "",
            ),
        )

        if result["ok"]:
            npz_pass += 1
        else:
            integrity_issues.append(
                {
                    "sign":
                        row.get("sign", ""),
                    "video":
                        row.get("video", ""),
                    "output_npz":
                        relative_path,
                    "issues":
                        ";".join(
                            result["issues"]
                        ),
                }
            )

        if (
            index % 25 == 0
            or index
            == len(validation_rows)
        ):
            print(
                "NPZ integrity check: "
                f"{index}/"
                f"{len(validation_rows)}"
            )

    if integrity_issues:
        critical_failures.append(
            "NPZ_INTEGRITY_FAILURES:"
            f"{len(integrity_issues)}"
        )

    feature_width_counts = Counter(
        safe_int(
            row.get("feature_width")
        )
        for row in validation_rows
    )

    if feature_width_counts != Counter(
        {
            EXPECTED_FEATURE_WIDTH:
                EXPECTED_VALIDATION_TOTAL
        }
    ):
        critical_failures.append(
            "MANIFEST_FEATURE_WIDTH_INCONSISTENCY"
        )

    no_hand_videos = sum(
        safe_int(
            row.get(
                "either_hand_frames"
            )
        ) == 0
        for row in validation_rows
    )

    # -------------------------------------------------------------------------
    # Validation class-level analysis
    # -------------------------------------------------------------------------
    validation_class_rows = build_class_stats(
        validation_rows
    )

    systematic_validation = [
        {
            "sign":
                row["sign"],
            "review_count":
                row["review_count"],
            "review_rate_percent":
                row[
                    "review_rate_percent"
                ],
        }
        for row
        in validation_class_rows
        if row[
            "systematic_tracking_review"
        ]
    ]

    # -------------------------------------------------------------------------
    # TRAIN-vs-VALIDATION comparison
    # -------------------------------------------------------------------------
    comparison_rows = []

    if train_manifest:
        train_rows = read_csv(
            train_manifest
        )

        train_stats = class_stats_by_sign(
            train_rows
        )

        validation_stats = {
            row["sign"]: row
            for row
            in validation_class_rows
        }

        all_signs = sorted(
            set(train_stats)
            | set(validation_stats)
        )

        for sign in all_signs:
            train_row = train_stats.get(
                sign,
                {},
            )

            val_row = validation_stats.get(
                sign,
                {},
            )

            train_review_rate = safe_float(
                train_row.get(
                    "review_rate_percent"
                )
            )

            val_review_rate = safe_float(
                val_row.get(
                    "review_rate_percent"
                )
            )

            train_active = safe_float(
                train_row.get(
                    "mean_active_hand_coverage_percent"
                )
            )

            val_active = safe_float(
                val_row.get(
                    "mean_active_hand_coverage_percent"
                )
            )

            if (
                train_review_rate
                is not None
                and val_review_rate
                is not None
            ):
                review_delta = round(
                    val_review_rate
                    - train_review_rate,
                    2,
                )
            else:
                review_delta = None

            if (
                train_active
                is not None
                and val_active
                is not None
            ):
                active_delta = round(
                    val_active
                    - train_active,
                    3,
                )
            else:
                active_delta = None

            notes = []

            if (
                train_review_rate
                is not None
                and val_review_rate
                is not None
            ):
                if (
                    train_review_rate
                    >= SYSTEMATIC_REVIEW_RATE_PERCENT
                    and val_review_rate
                    >= SYSTEMATIC_REVIEW_RATE_PERCENT
                ):
                    notes.append(
                        "CONSISTENT_SYSTEMATIC_TRACKING_PATTERN"
                    )

                elif (
                    train_review_rate
                    < SYSTEMATIC_REVIEW_RATE_PERCENT
                    and val_review_rate
                    >= SYSTEMATIC_REVIEW_RATE_PERCENT
                ):
                    notes.append(
                        "NEW_VALIDATION_TRACKING_PATTERN"
                    )

            if (
                active_delta
                is not None
                and active_delta
                <= -LARGE_ACTIVE_COVERAGE_DROP_PP
            ):
                notes.append(
                    "LARGE_VALIDATION_ACTIVE_COVERAGE_DROP"
                )

            comparison_rows.append(
                {
                    "sign":
                        sign,
                    "train_review_rate_percent":
                        train_review_rate,
                    "validation_review_rate_percent":
                        val_review_rate,
                    "review_rate_delta_pp":
                        review_delta,
                    "train_mean_active_hand_coverage_percent":
                        train_active,
                    "validation_mean_active_hand_coverage_percent":
                        val_active,
                    "active_coverage_delta_pp":
                        active_delta,
                    "train_mean_any_hand_percent":
                        train_row.get(
                            "mean_any_hand_percent",
                            "",
                        ),
                    "validation_mean_any_hand_percent":
                        val_row.get(
                            "mean_any_hand_percent",
                            "",
                        ),
                    "train_mean_longest_hand_streak":
                        train_row.get(
                            "mean_longest_hand_streak",
                            "",
                        ),
                    "validation_mean_longest_hand_streak":
                        val_row.get(
                            "mean_longest_hand_streak",
                            "",
                        ),
                    "comparison_notes":
                        ";".join(notes),
                }
            )

    # -------------------------------------------------------------------------
    # Overall statistics
    # -------------------------------------------------------------------------
    overall_stats = {
        "pose_percent":
            describe(
                [
                    safe_float(
                        row.get(
                            "pose_percent"
                        )
                    )
                    for row
                    in validation_rows
                ]
            ),

        "any_hand_percent":
            describe(
                [
                    safe_float(
                        row.get(
                            "either_hand_percent"
                        )
                    )
                    for row
                    in validation_rows
                ]
            ),

        "active_hand_coverage_percent":
            describe(
                [
                    safe_float(
                        row.get(
                            "active_hand_coverage_percent"
                        )
                    )
                    for row
                    in validation_rows
                ]
            ),

        "longest_continuous_hand_streak":
            describe(
                [
                    safe_float(
                        row.get(
                            "longest_continuous_hand_streak"
                        )
                    )
                    for row
                    in validation_rows
                ]
            ),

        "decoded_frames":
            describe(
                [
                    safe_float(
                        row.get(
                            "decoded_frames"
                        )
                    )
                    for row
                    in validation_rows
                ]
            ),
    }

    final_status = (
        "FAIL_CRITICAL_INTEGRITY"
        if critical_failures
        else (
            "PASS_WITH_TRACKING_REVIEW"
            if status_counter.get(
                "REVIEW",
                0,
            ) > 0
            else "PASS"
        )
    )

    # -------------------------------------------------------------------------
    # Save evidence
    # -------------------------------------------------------------------------
    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    audit_dir = (
        DATASET_DIR
        / "02_processed"
        / "landmark_audit"
        / "validation"
    )

    audit_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    class_csv = (
        audit_dir
        / f"validation_landmark_class_audit_{stamp}.csv"
    )

    integrity_csv = (
        audit_dir
        / f"validation_landmark_integrity_issues_{stamp}.csv"
    )

    comparison_csv = (
        audit_dir
        / f"train_validation_tracking_comparison_{stamp}.csv"
    )

    summary_json = (
        audit_dir
        / f"validation_landmark_audit_summary_{stamp}.json"
    )

    class_fields = [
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
    ]

    write_csv(
        class_csv,
        validation_class_rows,
        class_fields,
    )

    write_csv(
        integrity_csv,
        integrity_issues,
        [
            "sign",
            "video",
            "output_npz",
            "issues",
        ],
    )

    comparison_fields = [
        "sign",
        "train_review_rate_percent",
        "validation_review_rate_percent",
        "review_rate_delta_pp",
        "train_mean_active_hand_coverage_percent",
        "validation_mean_active_hand_coverage_percent",
        "active_coverage_delta_pp",
        "train_mean_any_hand_percent",
        "validation_mean_any_hand_percent",
        "train_mean_longest_hand_streak",
        "validation_mean_longest_hand_streak",
        "comparison_notes",
    ]

    write_csv(
        comparison_csv,
        comparison_rows,
        comparison_fields,
    )

    summary = {
        "phase":
            "Phase 2B.3 VALIDATION Landmark Extraction Audit",

        "generated_utc":
            utc_now_iso(),

        "validation_manifest":
            str(validation_manifest),

        "train_manifest_used_for_comparison":
            (
                str(train_manifest)
                if train_manifest
                else None
            ),

        "expected": {
            "classes":
                EXPECTED_CLASSES,
            "videos_per_class":
                EXPECTED_VALIDATION_PER_CLASS,
            "total_videos":
                EXPECTED_VALIDATION_TOTAL,
            "feature_width":
                EXPECTED_FEATURE_WIDTH,
            "mask_width":
                EXPECTED_MASK_WIDTH,
        },

        "observed": {
            "manifest_rows":
                len(validation_rows),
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
                npz_pass,
            "npz_integrity_fail":
                len(integrity_issues),
            "extraction_errors":
                len(extraction_errors),
            "videos_with_zero_hand_detection":
                no_hand_videos,
            "feature_width_counts":
                {
                    str(key): value
                    for key, value
                    in feature_width_counts.items()
                },
        },

        "overall_tracking_statistics":
            overall_stats,

        "systematic_review_definition": {
            "minimum_review_rate_percent":
                SYSTEMATIC_REVIEW_RATE_PERCENT,
            "meaning":
                (
                    "Tracking-analysis threshold only; "
                    "not a dataset rejection rule."
                ),
        },

        "systematic_validation_review_classes":
            systematic_validation,

        "train_validation_comparison_highlights":
            [
                row
                for row in comparison_rows
                if row[
                    "comparison_notes"
                ]
            ],

        "critical_failures":
            critical_failures,

        "final_audit_status":
            final_status,

        "interpretation": [
            (
                "Structural integrity and tracking-quality "
                "screening are deliberately separated."
            ),
            (
                "QC REVIEW does not automatically justify "
                "deleting or recollecting a video."
            ),
            (
                "TRAIN-vs-VALIDATION differences are used to "
                "identify possible tracking/domain-shift "
                "patterns before sequence modelling."
            ),
            (
                "TEST remains untouched."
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

    # -------------------------------------------------------------------------
    # Console summary
    # -------------------------------------------------------------------------
    print()
    print("=" * 82)
    print("PHASE 2B.3 AUDIT SUMMARY")
    print("=" * 82)
    print(
        "Manifest records          : "
        f"{len(validation_rows)}/"
        f"{EXPECTED_VALIDATION_TOTAL}"
    )
    print(
        "Classes                   : "
        f"{len(class_counter)}/"
        f"{EXPECTED_CLASSES}"
    )
    print(
        "PASS                      : "
        f"{status_counter.get('PASS', 0)}"
    )
    print(
        "REVIEW                    : "
        f"{status_counter.get('REVIEW', 0)}"
    )
    print(
        "Extraction errors         : "
        f"{len(extraction_errors)}"
    )
    print(
        "NPZ integrity PASS        : "
        f"{npz_pass}/"
        f"{len(validation_rows)}"
    )
    print(
        "NPZ integrity failures    : "
        f"{len(integrity_issues)}"
    )
    print(
        "Zero-hand videos          : "
        f"{no_hand_videos}"
    )
    print()

    if systematic_validation:
        print(
            "Systematic VALIDATION tracking-review classes:"
        )

        for item in systematic_validation:
            print(
                f"  - {item['sign']}: "
                f"{item['review_count']}/"
                f"{EXPECTED_VALIDATION_PER_CLASS} "
                f"({item['review_rate_percent']:.1f}%)"
            )
    else:
        print(
            "Systematic VALIDATION tracking-review classes: none"
        )

    if comparison_rows:
        highlighted = [
            row
            for row in comparison_rows
            if row["comparison_notes"]
        ]

        print()
        print(
            "TRAIN-vs-VALIDATION highlighted patterns:"
        )

        if highlighted:
            for row in highlighted:
                print(
                    f"  - {row['sign']}: "
                    f"{row['comparison_notes']}"
                )
        else:
            print("  none")

    print()
    print(
        f"FINAL AUDIT STATUS: "
        f"{final_status}"
    )

    if critical_failures:
        print()
        print("Critical failures:")

        for failure in critical_failures:
            print(
                f"  - {failure}"
            )

    print()
    print(f"Class audit CSV:\n{class_csv}")
    print()
    print(f"Integrity issues CSV:\n{integrity_csv}")
    print()
    print(
        "TRAIN/VALIDATION comparison CSV:\n"
        f"{comparison_csv}"
    )
    print()
    print(f"Audit summary JSON:\n{summary_json}")
    print()
    print(
        "No raw videos or landmark files were modified."
    )


if __name__ == "__main__":
    main()
