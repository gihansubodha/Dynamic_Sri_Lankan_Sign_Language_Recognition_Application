from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5D.1 — Independent CAL-HOLDOUT Integrity Audit
# =============================================================================
#
# PURPOSE
# -------
# Audit the complete predeclared CAL-HOLDOUT collection BEFORE the one-time
# evaluation of the frozen serving policy.
#
# This script performs STRUCTURAL / PROTOCOL / INTEGRITY checks only.
# It DOES NOT evaluate serving accuracy, tune thresholds, retrain anything,
# or modify the frozen policy.
#
# Expected CAL-HOLDOUT Protocol v1:
#   20 signs x 3 = 60
#   idle         = 10
#   unknown      = 15
#   no_person    = 8
#   ----------------
#   TOTAL        = 93
#
# Important:
# - no_person may contain MediaPipe false-positive pose detections. That is NOT
#   a collection failure if the video is structurally valid; this script records
#   such detections descriptively without rejecting the sample.
# - Dataset v1 TEST is never read.
# - Frozen Model v1 and frozen serving-policy artifacts are verified by hash.
# - CAL-HOLDOUT prediction performance is NOT interpreted here.
# =============================================================================

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve()
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

CAL_HOLDOUT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "full_protocol_v1"
    / "cal_holdout"
)

PHASE_5C_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c"
)

FROZEN_POLICY_DIR = (
    PHASE_5C_ROOT
    / "serving_policy_v1"
)

UNLOCK_MANIFEST = (
    PHASE_5C_ROOT
    / "FROZEN_SERVING_RULES_V1.json"
)

OUTPUT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5d1"
)

MODEL_V1_CHECKPOINT = (
    DATASET_DIR
    / "06_models"
    / "frozen"
    / "model_v1_final"
    / "best_transformer_model_v1.pt"
)

MODEL_V1_MANIFEST = (
    DATASET_DIR
    / "06_models"
    / "frozen"
    / "model_v1_final"
    / "FINAL_MODEL_V1_MANIFEST.json"
)

PROTOCOL_ID = "ssl_live_calibration_protocol_v1"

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

EXPECTED_COUNTS = {
    **{f"sign::{label}": 3 for label in LABELS},
    "idle": 10,
    "unknown": 15,
    "no_person": 8,
}

EXPECTED_TOTAL = 93

VIDEO_EXPECTED_FPS = 30.0
VIDEO_FPS_TOLERANCE = 0.5
VIDEO_EXPECTED_WIDTH = 1280
VIDEO_EXPECTED_HEIGHT = 720
VIDEO_EXPECTED_DURATION = 4.0
VIDEO_DURATION_TOLERANCE = 0.35
VIDEO_EXPECTED_FRAMES = 120
VIDEO_FRAME_TOLERANCE = 10


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(chunk_size)
            if not block:
                break
            digest.update(block)

    return digest.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return

    fieldnames = []

    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    normalized = [
        {
            field: row.get(field, "")
            for field in fieldnames
        }
        for row in rows
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(normalized)


def video_metadata(path: Path):
    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        return {
            "open_ok": False,
            "fps": None,
            "frame_count": None,
            "width": None,
            "height": None,
            "duration_seconds": None,
        }

    fps = float(
        capture.get(
            cv2.CAP_PROP_FPS
        )
    )

    frame_count = int(
        round(
            capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )
    )

    width = int(
        round(
            capture.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )
    )

    height = int(
        round(
            capture.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )
    )

    capture.release()

    duration = (
        frame_count / fps
        if fps > 0
        else None
    )

    return {
        "open_ok": True,
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_seconds": duration,
    }


def verify_frozen_policy_integrity():
    failures = []

    if not UNLOCK_MANIFEST.exists():
        failures.append(
            f"Missing frozen serving manifest: {UNLOCK_MANIFEST}"
        )

    if not FROZEN_POLICY_DIR.exists():
        failures.append(
            f"Missing frozen serving policy directory: {FROZEN_POLICY_DIR}"
        )

    if not MODEL_V1_CHECKPOINT.exists():
        failures.append(
            f"Missing frozen Model v1 checkpoint: {MODEL_V1_CHECKPOINT}"
        )

    if not MODEL_V1_MANIFEST.exists():
        failures.append(
            f"Missing frozen Model v1 manifest: {MODEL_V1_MANIFEST}"
        )

    if failures:
        return False, failures, {}

    manifest = load_json(
        UNLOCK_MANIFEST
    )

    if (
        manifest.get(
            "freeze_status"
        )
        != "FROZEN"
    ):
        failures.append(
            "FROZEN_SERVING_RULES_V1.json does not report freeze_status=FROZEN."
        )

    integrity = manifest.get(
        "integrity_sha256",
        {},
    )

    artifact_mapping = {
        "gate_artifact_sha256":
            FROZEN_POLICY_DIR
            / "second_stage_gate_rf_diag.joblib",

        "feature_contract_sha256":
            FROZEN_POLICY_DIR
            / "GATE_FEATURE_CONTRACT.json",

        "serving_policy_contract_sha256":
            FROZEN_POLICY_DIR
            / "SERVING_POLICY_V1.json",

        "training_provenance_sha256":
            FROZEN_POLICY_DIR
            / "TRAINING_PROVENANCE.json",

        "freeze_verification_sha256":
            FROZEN_POLICY_DIR
            / "FREEZE_VERIFICATION.json",

        "model_v1_checkpoint_sha256":
            MODEL_V1_CHECKPOINT,
    }

    observed_hashes = {}

    for manifest_key, path in artifact_mapping.items():
        if not path.exists():
            failures.append(
                f"Missing frozen artifact: {path}"
            )
            continue

        observed = sha256_file(
            path
        )

        observed_hashes[
            manifest_key
        ] = observed

        expected = integrity.get(
            manifest_key
        )

        if expected != observed:
            failures.append(
                f"Frozen artifact hash mismatch for {manifest_key}: "
                f"expected={expected}, observed={observed}"
            )

    return (
        len(failures) == 0,
        failures,
        {
            "manifest": manifest,
            "observed_hashes": observed_hashes,
        },
    )


def main():
    print("=" * 100)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5D.1 — INDEPENDENT CAL-HOLDOUT INTEGRITY AUDIT")
    print("=" * 100)
    print()

    if not CAL_HOLDOUT_ROOT.exists():
        raise SystemExit(
            f"CAL-HOLDOUT root not found:\n{CAL_HOLDOUT_ROOT}"
        )

    frozen_ok, frozen_failures, frozen_info = (
        verify_frozen_policy_integrity()
    )

    critical_failures = list(
        frozen_failures
    )

    warnings = []

    session_rows = []
    sample_rows = []
    count_rows = []
    video_hash_rows = []
    no_person_rows = []

    observed_counts = defaultdict(
        int
    )

    all_video_hashes = defaultdict(
        list
    )

    formal_session_count = 0
    total_samples = 0
    total_active_videos = 0

    summary_paths = sorted(
        CAL_HOLDOUT_ROOT.glob(
            "*/collection_summary.json"
        )
    )

    if not summary_paths:
        critical_failures.append(
            "No formal CAL-HOLDOUT collection_summary.json files found."
        )

    for summary_path in summary_paths:
        session_dir = summary_path.parent
        summary = load_json(
            summary_path
        )

        protocol_id = summary.get(
            "protocol_id"
        )

        subset = summary.get(
            "subset"
        )

        scenario = summary.get(
            "scenario"
        )

        sign_label = summary.get(
            "sign_label"
        )

        completed_samples = int(
            summary.get(
                "completed_samples",
                0,
            )
        )

        formal_repetitions = int(
            summary.get(
                "formal_repetitions",
                completed_samples,
            )
        )

        if protocol_id != PROTOCOL_ID:
            critical_failures.append(
                f"{session_dir.name}: wrong protocol_id={protocol_id}"
            )

        if subset != "cal_holdout":
            critical_failures.append(
                f"{session_dir.name}: wrong subset={subset}"
            )

        if scenario == "sign":
            if sign_label not in LABELS:
                critical_failures.append(
                    f"{session_dir.name}: invalid sign label={sign_label}"
                )
                scenario_key = (
                    f"sign::{sign_label}"
                )
            else:
                scenario_key = (
                    f"sign::{sign_label}"
                )

        elif scenario in {
            "idle",
            "unknown",
            "no_person",
        }:
            scenario_key = scenario

        else:
            critical_failures.append(
                f"{session_dir.name}: invalid scenario={scenario}"
            )
            scenario_key = str(
                scenario
            )

        observed_counts[
            scenario_key
        ] += completed_samples

        total_samples += completed_samples
        formal_session_count += 1

        if completed_samples != formal_repetitions:
            critical_failures.append(
                f"{session_dir.name}: completed_samples "
                f"{completed_samples} != formal_repetitions {formal_repetitions}"
            )

        # Governance flags
        for field in [
            "dataset_v1_test_read",
            "model_v1_modified",
            "threshold_selection_performed",
        ]:
            value = summary.get(
                field
            )

            if value is not False:
                critical_failures.append(
                    f"{session_dir.name}: {field} is not False (got {value})"
                )

        frame_log_path = (
            session_dir
            / "frame_log.csv"
        )

        prediction_log_path = (
            session_dir
            / "prediction_log.csv"
        )

        config_path = (
            session_dir
            / "session_config.json"
        )

        if not frame_log_path.exists():
            critical_failures.append(
                f"{session_dir.name}: missing frame_log.csv"
            )
            frames = pd.DataFrame()

        else:
            frames = pd.read_csv(
                frame_log_path
            )

        if not prediction_log_path.exists():
            critical_failures.append(
                f"{session_dir.name}: missing prediction_log.csv"
            )
            predictions = pd.DataFrame()

        else:
            predictions = pd.read_csv(
                prediction_log_path
            )

        if not config_path.exists():
            critical_failures.append(
                f"{session_dir.name}: missing session_config.json"
            )
            config = {}

        else:
            config = load_json(
                config_path
            )

            if (
                config.get(
                    "protocol_id"
                )
                != PROTOCOL_ID
            ):
                critical_failures.append(
                    f"{session_dir.name}: session_config protocol mismatch"
                )

            if (
                config.get(
                    "subset"
                )
                != "cal_holdout"
            ):
                critical_failures.append(
                    f"{session_dir.name}: session_config subset mismatch"
                )

        session_rows.append(
            {
                "session":
                    session_dir.name,

                "scenario":
                    scenario,

                "sign_label":
                    sign_label
                    if sign_label is not None
                    else "",

                "completed_samples":
                    completed_samples,

                "formal_repetitions":
                    formal_repetitions,

                "frame_log_exists":
                    frame_log_path.exists(),

                "prediction_log_exists":
                    prediction_log_path.exists(),

                "session_config_exists":
                    config_path.exists(),

                "dataset_v1_test_read":
                    summary.get(
                        "dataset_v1_test_read"
                    ),

                "model_v1_modified":
                    summary.get(
                        "model_v1_modified"
                    ),

                "threshold_selection_performed":
                    summary.get(
                        "threshold_selection_performed"
                    ),
            }
        )

        active_frames = (
            frames[
                frames[
                    "phase"
                ].astype(str)
                == "ACTIVE"
            ].copy()
            if len(
                frames
            )
            else pd.DataFrame()
        )

        active_predictions = (
            predictions[
                predictions[
                    "phase"
                ].astype(str)
                == "ACTIVE"
            ].copy()
            if len(
                predictions
            )
            else pd.DataFrame()
        )

        # The formal Phase 5B.3 collector stores evidence clips under:
        #
        #   <session>/active_clips/<scenario_name>_NNN.mp4
        #
        # e.g.:
        #   active_clips/sign_Again_001.mp4
        #   active_clips/idle_001.mp4
        #   active_clips/no_person_001.mp4
        #
        # Audit the collector's actual frozen storage contract rather than
        # looking for legacy active_sample_*.mp4 files at the session root.
        sample_video_dir = (
            session_dir
            / "active_clips"
        )

        scenario_name = (
            f"sign_{sign_label}"
            if scenario == "sign"
            else str(scenario)
        )

        video_files = sorted(
            sample_video_dir.glob(
                "*.mp4"
            )
        )

        if len(video_files) != completed_samples:
            critical_failures.append(
                f"{session_dir.name}: video count {len(video_files)} "
                f"!= completed samples {completed_samples}"
            )

        total_active_videos += len(
            video_files
        )

        for sample_number in range(
            1,
            completed_samples
            + 1,
        ):
            if len(
                active_frames
            ):
                sample_frames = active_frames[
                    pd.to_numeric(
                        active_frames[
                            "sample_number"
                        ],
                        errors="coerce",
                    )
                    == sample_number
                ].copy()
            else:
                sample_frames = pd.DataFrame()

            if len(
                active_predictions
            ):
                sample_predictions = active_predictions[
                    pd.to_numeric(
                        active_predictions[
                            "sample_number"
                        ],
                        errors="coerce",
                    )
                    == sample_number
                ].copy()
            else:
                sample_predictions = pd.DataFrame()

            expected_video = (
                sample_video_dir
                / f"{scenario_name}_{sample_number:03d}.mp4"
            )

            video_exists = (
                expected_video.exists()
            )

            video_info = (
                video_metadata(
                    expected_video
                )
                if video_exists
                else {
                    "open_ok": False,
                    "fps": None,
                    "frame_count": None,
                    "width": None,
                    "height": None,
                    "duration_seconds": None,
                }
            )

            sample_failures = []

            if not video_exists:
                sample_failures.append(
                    "missing_video"
                )

            elif not video_info[
                "open_ok"
            ]:
                sample_failures.append(
                    "video_open_failed"
                )

            else:
                if (
                    abs(
                        video_info[
                            "fps"
                        ]
                        - VIDEO_EXPECTED_FPS
                    )
                    > VIDEO_FPS_TOLERANCE
                ):
                    sample_failures.append(
                        "fps_out_of_tolerance"
                    )

                if (
                    video_info[
                        "width"
                    ]
                    != VIDEO_EXPECTED_WIDTH
                    or video_info[
                        "height"
                    ]
                    != VIDEO_EXPECTED_HEIGHT
                ):
                    sample_failures.append(
                        "resolution_mismatch"
                    )

                if (
                    abs(
                        video_info[
                            "duration_seconds"
                        ]
                        - VIDEO_EXPECTED_DURATION
                    )
                    > VIDEO_DURATION_TOLERANCE
                ):
                    sample_failures.append(
                        "duration_out_of_tolerance"
                    )

                if (
                    abs(
                        video_info[
                            "frame_count"
                        ]
                        - VIDEO_EXPECTED_FRAMES
                    )
                    > VIDEO_FRAME_TOLERANCE
                ):
                    sample_failures.append(
                        "frame_count_out_of_tolerance"
                    )

            if video_exists:
                video_sha = sha256_file(
                    expected_video
                )

                all_video_hashes[
                    video_sha
                ].append(
                    str(
                        expected_video
                    )
                )

                video_hash_rows.append(
                    {
                        "session":
                            session_dir.name,

                        "scenario":
                            scenario,

                        "sign_label":
                            sign_label
                            if sign_label is not None
                            else "",

                        "sample_number":
                            sample_number,

                        "video":
                            expected_video.name,

                        "sha256":
                            video_sha,
                    }
                )

            else:
                video_sha = ""

            pose_positive_frames = 0

            if len(
                sample_frames
            ) and (
                "pose_present"
                in sample_frames.columns
            ):
                pose_positive_frames = int(
                    pd.to_numeric(
                        sample_frames[
                            "pose_present"
                        ],
                        errors="coerce",
                    )
                    .fillna(0)
                    .sum()
                )

            prediction_rows = len(
                sample_predictions
            )

            # no_person false-positive pose/prediction rows are VALID holdout
            # observations and are not structural failures.
            if scenario == "no_person":
                no_person_rows.append(
                    {
                        "session":
                            session_dir.name,

                        "sample_number":
                            sample_number,

                        "active_frame_rows":
                            len(
                                sample_frames
                            ),

                        "pose_positive_frames":
                            pose_positive_frames,

                        "active_prediction_rows":
                            prediction_rows,

                        "video_sha256":
                            video_sha,

                        "structural_video_status":
                            (
                                "PASS"
                                if not sample_failures
                                else "FAIL"
                            ),
                    }
                )

            sample_status = (
                "PASS"
                if not sample_failures
                else "FAIL"
            )

            sample_rows.append(
                {
                    "session":
                        session_dir.name,

                    "scenario":
                        scenario,

                    "sign_label":
                        sign_label
                        if sign_label is not None
                        else "",

                    "sample_number":
                        sample_number,

                    "video_exists":
                        video_exists,

                    "video_open_ok":
                        video_info[
                            "open_ok"
                        ],

                    "video_fps":
                        video_info[
                            "fps"
                        ],

                    "video_frame_count":
                        video_info[
                            "frame_count"
                        ],

                    "video_width":
                        video_info[
                            "width"
                        ],

                    "video_height":
                        video_info[
                            "height"
                        ],

                    "video_duration_seconds":
                        video_info[
                            "duration_seconds"
                        ],

                    "video_sha256":
                        video_sha,

                    "active_frame_rows":
                        len(
                            sample_frames
                        ),

                    "pose_positive_frames":
                        pose_positive_frames,

                    "active_prediction_rows":
                        prediction_rows,

                    "sample_status":
                        sample_status,

                    "sample_failures":
                        ";".join(
                            sample_failures
                        ),
                }
            )

            if sample_failures:
                critical_failures.append(
                    f"{session_dir.name} sample {sample_number}: "
                    + ", ".join(
                        sample_failures
                    )
                )

    # Exact protocol counts.
    for key, expected in EXPECTED_COUNTS.items():
        observed = int(
            observed_counts.get(
                key,
                0,
            )
        )

        status = (
            "PASS"
            if observed == expected
            else "FAIL"
        )

        count_rows.append(
            {
                "protocol_item":
                    key,

                "expected":
                    expected,

                "observed":
                    observed,

                "status":
                    status,
            }
        )

        if observed != expected:
            critical_failures.append(
                f"Protocol count mismatch for {key}: "
                f"expected {expected}, observed {observed}"
            )

    if total_samples != EXPECTED_TOTAL:
        critical_failures.append(
            f"Total CAL-HOLDOUT samples mismatch: "
            f"expected {EXPECTED_TOTAL}, observed {total_samples}"
        )

    if total_active_videos != EXPECTED_TOTAL:
        critical_failures.append(
            f"Total ACTIVE video count mismatch: "
            f"expected {EXPECTED_TOTAL}, observed {total_active_videos}"
        )

    # One session per planned collection group is expected:
    # 20 sign sessions + idle + unknown + no_person = 23.
    if formal_session_count != 23:
        critical_failures.append(
            f"Formal session count mismatch: expected 23, observed {formal_session_count}"
        )

    duplicate_video_hashes = {
        sha: paths
        for sha, paths in all_video_hashes.items()
        if len(
            paths
        )
        > 1
    }

    if duplicate_video_hashes:
        critical_failures.append(
            f"Duplicate ACTIVE video SHA-256 hashes detected: "
            f"{len(duplicate_video_hashes)} duplicate hash groups"
        )

    output_dir = (
        OUTPUT_ROOT
        / f"cal_holdout_audit_{datetime.now():%Y%m%d_%H%M%S}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_csv(
        output_dir
        / "cal_holdout_protocol_counts.csv",
        count_rows,
    )

    write_csv(
        output_dir
        / "cal_holdout_session_audit.csv",
        session_rows,
    )

    write_csv(
        output_dir
        / "cal_holdout_sample_audit.csv",
        sample_rows,
    )

    write_csv(
        output_dir
        / "cal_holdout_video_sha256.csv",
        video_hash_rows,
    )

    write_csv(
        output_dir
        / "cal_holdout_no_person_descriptive.csv",
        no_person_rows,
    )

    duplicate_rows = []

    for sha, paths in duplicate_video_hashes.items():
        for path in paths:
            duplicate_rows.append(
                {
                    "sha256":
                        sha,

                    "path":
                        path,
                }
            )

    if duplicate_rows:
        write_csv(
            output_dir
            / "duplicate_video_hashes.csv",
            duplicate_rows,
        )

    final_status = (
        "PASS"
        if len(
            critical_failures
        )
        == 0
        else "FAIL"
    )

    summary = {
        "phase":
            "Phase 5D.1 Independent CAL-HOLDOUT Integrity Audit",

        "generated_utc":
            utc_now(),

        "protocol_id":
            PROTOCOL_ID,

        "cal_holdout_root":
            str(
                CAL_HOLDOUT_ROOT
            ),

        "expected_total_samples":
            EXPECTED_TOTAL,

        "observed_total_samples":
            total_samples,

        "formal_sessions_audited":
            formal_session_count,

        "active_videos_hashed":
            total_active_videos,

        "duplicate_video_hash_groups":
            len(
                duplicate_video_hashes
            ),

        "frozen_policy_integrity_pass":
            frozen_ok,

        "critical_failure_count":
            len(
                critical_failures
            ),

        "warning_count":
            len(
                warnings
            ),

        "critical_failures":
            critical_failures,

        "warnings":
            warnings,

        "no_person_descriptive_note":
            (
                "Pose detections or classifier prediction rows in visually empty "
                "no-person holdout clips are recorded as genuine detector "
                "false-positive observations and are not treated as structural "
                "collection failures."
            ),

        "dataset_v1_test_read":
            False,

        "model_v1_modified":
            False,

        "threshold_or_rule_selection_performed":
            False,

        "serving_policy_modified":
            False,

        "cal_holdout_performance_evaluated":
            False,

        "final_audit_status":
            final_status,

        "next_stage":
            (
                "If PASS: run the frozen serving policy once on the 93 audited "
                "CAL-HOLDOUT samples. Do not alter Model v1, the RF gate, feature "
                "contract, threshold, temporal rule, or pose-reset rule after "
                "viewing holdout results."
                if final_status == "PASS"
                else
                "Resolve structural/protocol audit failures before any holdout "
                "performance evaluation."
            ),

        "evidence_files": {
            "protocol_counts":
                str(
                    output_dir
                    / "cal_holdout_protocol_counts.csv"
                ),

            "session_audit":
                str(
                    output_dir
                    / "cal_holdout_session_audit.csv"
                ),

            "sample_audit":
                str(
                    output_dir
                    / "cal_holdout_sample_audit.csv"
                ),

            "video_sha256":
                str(
                    output_dir
                    / "cal_holdout_video_sha256.csv"
                ),

            "no_person_descriptive":
                str(
                    output_dir
                    / "cal_holdout_no_person_descriptive.csv"
                ),
        },
    }

    write_json(
        output_dir
        / "CAL_HOLDOUT_AUDIT_SUMMARY.json",
        summary,
    )

    print(
        f"Formal sessions audited       : {formal_session_count}"
    )

    print(
        f"Formal CAL-HOLDOUT samples    : {total_samples}/{EXPECTED_TOTAL}"
    )

    print(
        f"ACTIVE videos hashed          : {total_active_videos}"
    )

    print(
        f"Duplicate video hashes        : {len(duplicate_video_hashes)}"
    )

    print(
        f"Frozen policy integrity       : {'PASS' if frozen_ok else 'FAIL'}"
    )

    print(
        f"Critical failures             : {len(critical_failures)}"
    )

    print(
        f"Warnings                      : {len(warnings)}"
    )

    print()

    print(
        f"FINAL CAL-HOLDOUT AUDIT       : {final_status}"
    )

    print()

    print(
        "Dataset v1 TEST              : NOT READ"
    )

    print(
        "Model v1 modified            : NO"
    )

    print(
        "Serving policy modified      : NO"
    )

    print(
        "Holdout performance evaluated: NO"
    )

    print()

    print(
        f"Audit evidence:\n{output_dir}"
    )

    if final_status == "PASS":
        print()
        print("NEXT:")
        print(
            "Run the frozen serving policy ONCE on this audited 93-sample "
            "CAL-HOLDOUT. No rule changes are allowed afterward."
        )


if __name__ == "__main__":
    main()
