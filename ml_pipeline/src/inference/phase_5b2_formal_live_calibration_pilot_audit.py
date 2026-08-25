from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5B.2 — Formal Live Calibration Pilot Audit
# =============================================================================
#
# Audits the completed five-session pilot:
#   sign You x3
#   sign I x3
#   idle x3
#   unknown x3
#   no_person x3
#
# This audit is descriptive and integrity-focused. It DOES NOT:
#   - read Dataset v1 TEST,
#   - modify/retrain Model v1,
#   - choose confidence/motion/NO-SIGN thresholds.
#
# It verifies session completeness, ACTIVE-window labels, pose behaviour,
# prediction behaviour, motion/hand diagnostics and saved-video playback timing.
# =============================================================================

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SCRIPT_PATH = Path(__file__).resolve()

# Normal project placement is:
# Codes/ml_pipeline/src/inference/phase_5b2_....py
# The fallback only helps standalone testing of the script.
if len(SCRIPT_PATH.parents) > 3:
    CODES_DIR = SCRIPT_PATH.parents[3]
else:
    CODES_DIR = Path.cwd()

DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

DEFAULT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5b1"
)

DEFAULT_OUTPUT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5b2"
)

REQUIRED_PILOT = [
    ("sign", "You"),
    ("sign", "I"),
    ("idle", None),
    ("unknown", None),
    ("no_person", None),
]

EXPECTED_REPETITIONS = 3
EXPECTED_ACTIVE_SECONDS = 4.0
VIDEO_DURATION_TOLERANCE_SECONDS = 0.35

EXPECTED_GT = {
    ("sign", "You"): "You",
    ("sign", "I"): "I",
    ("idle", None): "__IDLE__",
    ("unknown", None): "__UNKNOWN__",
    ("no_person", None): "__NO_PERSON__",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def fail(message):
    raise SystemExit(
        "\nPHASE 5B.2 PILOT AUDIT ABORTED\n"
        "================================\n"
        + message
    )


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def numeric_summary(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return None

    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def video_metadata(path: Path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        return {
            "opened": False,
            "fps": None,
            "frames": None,
            "duration_seconds": None,
        }

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration = (
        frames / fps
        if fps > 0
        else None
    )

    return {
        "opened": True,
        "fps": fps,
        "frames": frames,
        "duration_seconds": duration,
    }


def find_complete_sessions(root: Path):
    candidates = []

    for summary_path in root.glob("*/collection_summary.json"):
        session_dir = summary_path.parent
        config_path = session_dir / "session_config.json"

        if not config_path.exists():
            continue

        summary = load_json(summary_path)
        config = load_json(config_path)

        scenario = summary.get("scenario")
        label = summary.get("sign_label")
        requested = int(summary.get("requested_repetitions", -1))
        completed = int(summary.get("completed_samples", -1))

        if (
            requested == EXPECTED_REPETITIONS
            and completed == EXPECTED_REPETITIONS
            and summary.get("dataset_v1_test_read") is False
            and summary.get("model_v1_modified") is False
            and summary.get("threshold_selection_performed") is False
        ):
            candidates.append(
                {
                    "session_dir": session_dir,
                    "summary": summary,
                    "config": config,
                    "scenario": scenario,
                    "label": label,
                    "mtime": summary_path.stat().st_mtime,
                }
            )

    selected = {}

    for scenario, label in REQUIRED_PILOT:
        matching = [
            item
            for item in candidates
            if item["scenario"] == scenario
            and item["label"] == label
        ]

        if not matching:
            fail(
                f"No complete 3/3 pilot session found for "
                f"scenario={scenario!r}, label={label!r} under:\n{root}"
            )

        matching.sort(
            key=lambda item: item["mtime"],
            reverse=True,
        )

        selected[(scenario, label)] = matching[0]

    return selected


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
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=str,
        default=str(DEFAULT_ROOT),
        help="Phase 5B.1 session root.",
    )

    parser.add_argument(
        "--output-root",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT),
    )

    args = parser.parse_args()

    root = Path(args.root)
    output_root = Path(args.output_root)

    if not root.exists():
        fail(f"Calibration root does not exist:\n{root}")

    selected = find_complete_sessions(root)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / f"pilot_audit_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    scenario_rows = []
    sample_rows = []
    structural_failures = []
    video_timing_warnings = []

    scenario_motion_for_plot = []
    scenario_conf_for_plot = []

    for key in REQUIRED_PILOT:
        item = selected[key]
        session_dir = item["session_dir"]
        summary = item["summary"]
        config = item["config"]
        scenario, label = key
        gt_label = EXPECTED_GT[key]

        frame_path = session_dir / "frame_log.csv"
        prediction_path = session_dir / "prediction_log.csv"
        sample_summary_path = session_dir / "sample_summary.csv"

        for required_file in [
            frame_path,
            prediction_path,
            sample_summary_path,
        ]:
            if not required_file.exists():
                structural_failures.append(
                    f"MISSING:{required_file}"
                )

        if structural_failures:
            continue

        frames = pd.read_csv(frame_path)
        predictions = pd.read_csv(prediction_path)
        samples = pd.read_csv(sample_summary_path)

        if len(samples) != EXPECTED_REPETITIONS:
            structural_failures.append(
                f"{session_dir.name}: sample_summary rows={len(samples)}"
            )

        if int(summary.get("completed_samples", -1)) != EXPECTED_REPETITIONS:
            structural_failures.append(
                f"{session_dir.name}: completed_samples mismatch"
            )

        active_frames = frames[
            frames["phase"].astype(str) == "ACTIVE"
        ].copy()

        active_predictions = predictions[
            predictions["phase"].astype(str) == "ACTIVE"
        ].copy()

        if len(active_frames) == 0:
            structural_failures.append(
                f"{session_dir.name}: no ACTIVE frame rows"
            )

        if len(active_frames) > 0:
            gt_values = set(
                active_frames["ground_truth_label"]
                .astype(str)
                .unique()
                .tolist()
            )

            if gt_values != {gt_label}:
                structural_failures.append(
                    f"{session_dir.name}: ACTIVE ground truth {gt_values} "
                    f"!= {{{gt_label}}}"
                )

        active_pose_percent = (
            float(active_frames["pose_present"].mean() * 100.0)
            if len(active_frames)
            else float("nan")
        )

        active_any_hand_percent_frames = (
            float(
                (
                    (
                        active_frames["left_hand_present"].astype(int)
                        == 1
                    )
                    |
                    (
                        active_frames["right_hand_present"].astype(int)
                        == 1
                    )
                ).mean()
                * 100.0
            )
            if len(active_frames)
            else float("nan")
        )

        raw_label_counts = Counter(
            active_predictions["top1_label"].astype(str).tolist()
        )

        correct_sign_count = None
        correct_sign_fraction = None

        if scenario == "sign":
            correct_sign_count = int(
                (
                    active_predictions["top1_label"].astype(str)
                    == label
                ).sum()
            )

            correct_sign_fraction = (
                correct_sign_count / len(active_predictions)
                if len(active_predictions)
                else 0.0
            )

        mean_confidence = (
            float(active_predictions["top1_probability"].mean())
            if len(active_predictions)
            else None
        )

        mean_margin = (
            float(active_predictions["decision_margin"].mean())
            if len(active_predictions)
            else None
        )

        mean_total_motion = (
            float(active_predictions["rolling_total_motion"].mean())
            if len(active_predictions)
            else None
        )

        mean_hand_motion = (
            float(active_predictions["rolling_hand_motion"].mean())
            if len(active_predictions)
            else None
        )

        mean_rolling_any_hand = (
            float(active_predictions["rolling_any_hand_percent"].mean())
            if len(active_predictions)
            else None
        )

        # Scenario-specific validity checks.
        if scenario == "no_person":
            if int(active_frames["pose_present"].sum()) != 0:
                structural_failures.append(
                    f"{session_dir.name}: no_person ACTIVE contains pose"
                )

            if len(active_predictions) != 0:
                structural_failures.append(
                    f"{session_dir.name}: no_person generated "
                    f"{len(active_predictions)} ACTIVE predictions"
                )

        # Saved-video timing.
        clip_dir = session_dir / "active_clips"
        clip_paths = sorted(clip_dir.glob("*.mp4"))

        if len(clip_paths) != EXPECTED_REPETITIONS:
            structural_failures.append(
                f"{session_dir.name}: expected 3 active clips, "
                f"found {len(clip_paths)}"
            )

        # Per-sample ACTIVE frame duration and video metadata.
        for sample_number in range(1, EXPECTED_REPETITIONS + 1):
            sf = active_frames[
                active_frames["sample_number"].astype(int)
                == sample_number
            ]

            sp = active_predictions[
                active_predictions["sample_number"].astype(int)
                == sample_number
            ]

            active_duration = None

            if len(sf) >= 2:
                active_duration = float(
                    sf["elapsed_seconds"].max()
                    - sf["elapsed_seconds"].min()
                )

            clip_path = (
                clip_paths[sample_number - 1]
                if len(clip_paths) >= sample_number
                else None
            )

            vmeta = (
                video_metadata(clip_path)
                if clip_path is not None
                else {
                    "opened": False,
                    "fps": None,
                    "frames": None,
                    "duration_seconds": None,
                }
            )

            video_warning = ""

            if (
                clip_path is not None
                and vmeta["opened"]
                and vmeta["duration_seconds"] is not None
            ):
                if abs(
                    vmeta["duration_seconds"]
                    - EXPECTED_ACTIVE_SECONDS
                ) > VIDEO_DURATION_TOLERANCE_SECONDS:
                    video_warning = (
                        "PLAYBACK_DURATION_MISMATCH"
                    )

                    video_timing_warnings.append(
                        f"{session_dir.name}/{clip_path.name}: "
                        f"{vmeta['duration_seconds']:.3f}s"
                    )

            elif clip_path is not None:
                structural_failures.append(
                    f"Could not open video: {clip_path}"
                )

            sample_correct = None
            sample_correct_fraction = None

            if scenario == "sign":
                sample_correct = int(
                    (
                        sp["top1_label"].astype(str)
                        == label
                    ).sum()
                )

                sample_correct_fraction = (
                    sample_correct / len(sp)
                    if len(sp)
                    else 0.0
                )

            sample_rows.append(
                {
                    "session":
                        session_dir.name,

                    "scenario":
                        scenario,

                    "sign_label":
                        label or "",

                    "sample_number":
                        sample_number,

                    "active_frame_rows":
                        int(len(sf)),

                    "active_duration_from_frame_log_seconds":
                        (
                            active_duration
                            if active_duration is not None
                            else ""
                        ),

                    "active_pose_percent":
                        (
                            float(sf["pose_present"].mean() * 100.0)
                            if len(sf)
                            else ""
                        ),

                    "active_prediction_rows":
                        int(len(sp)),

                    "sign_correct_top1_rows":
                        (
                            sample_correct
                            if sample_correct is not None
                            else ""
                        ),

                    "sign_correct_top1_fraction":
                        (
                            sample_correct_fraction
                            if sample_correct_fraction is not None
                            else ""
                        ),

                    "dominant_raw_label":
                        (
                            Counter(
                                sp["top1_label"].astype(str).tolist()
                            ).most_common(1)[0][0]
                            if len(sp)
                            else ""
                        ),

                    "mean_top1_confidence":
                        (
                            float(sp["top1_probability"].mean())
                            if len(sp)
                            else ""
                        ),

                    "mean_decision_margin":
                        (
                            float(sp["decision_margin"].mean())
                            if len(sp)
                            else ""
                        ),

                    "mean_rolling_total_motion":
                        (
                            float(sp["rolling_total_motion"].mean())
                            if len(sp)
                            else ""
                        ),

                    "mean_rolling_any_hand_percent":
                        (
                            float(sp["rolling_any_hand_percent"].mean())
                            if len(sp)
                            else ""
                        ),

                    "video_file":
                        (
                            clip_path.name
                            if clip_path is not None
                            else ""
                        ),

                    "video_fps":
                        (
                            vmeta["fps"]
                            if vmeta["fps"] is not None
                            else ""
                        ),

                    "video_frames":
                        (
                            vmeta["frames"]
                            if vmeta["frames"] is not None
                            else ""
                        ),

                    "video_playback_seconds":
                        (
                            vmeta["duration_seconds"]
                            if vmeta["duration_seconds"] is not None
                            else ""
                        ),

                    "video_timing_status":
                        (
                            video_warning
                            if video_warning
                            else "PASS"
                        ),
                }
            )

        scenario_name = (
            f"sign_{label}"
            if scenario == "sign"
            else scenario
        )

        scenario_rows.append(
            {
                "session":
                    session_dir.name,

                "scenario":
                    scenario_name,

                "samples":
                    int(len(samples)),

                "active_frame_rows":
                    int(len(active_frames)),

                "active_pose_percent":
                    active_pose_percent,

                "active_any_hand_frame_percent":
                    active_any_hand_percent_frames,

                "active_prediction_rows":
                    int(len(active_predictions)),

                "sign_correct_top1_rows":
                    (
                        correct_sign_count
                        if correct_sign_count is not None
                        else ""
                    ),

                "sign_correct_top1_fraction":
                    (
                        correct_sign_fraction
                        if correct_sign_fraction is not None
                        else ""
                    ),

                "dominant_raw_label":
                    (
                        raw_label_counts.most_common(1)[0][0]
                        if raw_label_counts
                        else ""
                    ),

                "raw_label_counts":
                    json.dumps(
                        dict(raw_label_counts),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),

                "mean_top1_confidence":
                    (
                        mean_confidence
                        if mean_confidence is not None
                        else ""
                    ),

                "mean_decision_margin":
                    (
                        mean_margin
                        if mean_margin is not None
                        else ""
                    ),

                "mean_rolling_total_motion":
                    (
                        mean_total_motion
                        if mean_total_motion is not None
                        else ""
                    ),

                "mean_rolling_hand_motion":
                    (
                        mean_hand_motion
                        if mean_hand_motion is not None
                        else ""
                    ),

                "mean_rolling_any_hand_percent":
                    (
                        mean_rolling_any_hand
                        if mean_rolling_any_hand is not None
                        else ""
                    ),

                "dataset_v1_test_read":
                    summary.get("dataset_v1_test_read"),

                "model_v1_modified":
                    summary.get("model_v1_modified"),

                "threshold_selection_performed":
                    summary.get("threshold_selection_performed"),
            }
        )

        if mean_total_motion is not None:
            scenario_motion_for_plot.append(
                (scenario_name, mean_total_motion)
            )

        if mean_confidence is not None:
            scenario_conf_for_plot.append(
                (scenario_name, mean_confidence)
            )

    # -------------------------------------------------------------------------
    # Save evidence
    # -------------------------------------------------------------------------
    scenario_csv = output_dir / "pilot_scenario_summary.csv"
    sample_csv = output_dir / "pilot_sample_audit.csv"

    scenario_fields = list(scenario_rows[0].keys())
    sample_fields = list(sample_rows[0].keys())

    write_csv(
        scenario_csv,
        scenario_rows,
        scenario_fields,
    )

    write_csv(
        sample_csv,
        sample_rows,
        sample_fields,
    )

    # Motion comparison plot.
    if scenario_motion_for_plot:
        plt.figure(figsize=(9, 5.5))
        plt.bar(
            [item[0] for item in scenario_motion_for_plot],
            [item[1] for item in scenario_motion_for_plot],
        )
        plt.ylabel("Mean rolling total motion")
        plt.xlabel("Calibration scenario")
        plt.title("Phase 5B.1 Pilot — Rolling Motion by Scenario")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        motion_png = output_dir / "pilot_motion_by_scenario.png"
        plt.savefig(motion_png, dpi=180)
        plt.close()
    else:
        motion_png = None

    if scenario_conf_for_plot:
        plt.figure(figsize=(9, 5.5))
        plt.bar(
            [item[0] for item in scenario_conf_for_plot],
            [item[1] for item in scenario_conf_for_plot],
        )
        plt.ylabel("Mean raw top-1 confidence")
        plt.xlabel("Calibration scenario")
        plt.ylim(0, 1.0)
        plt.title("Phase 5B.1 Pilot — Raw Confidence by Scenario")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        confidence_png = output_dir / "pilot_raw_confidence_by_scenario.png"
        plt.savefig(confidence_png, dpi=180)
        plt.close()
    else:
        confidence_png = None

    structural_status = (
        "PASS"
        if not structural_failures
        else "FAIL"
    )

    if structural_failures:
        overall_status = "FAIL"
    elif video_timing_warnings:
        overall_status = "PASS_WITH_VIDEO_TIMING_WARNING"
    else:
        overall_status = "PASS"

    scenario_lookup = {
        row["scenario"]: row
        for row in scenario_rows
    }

    summary_json = {
        "phase":
            "Phase 5B.2 Formal Live Calibration Pilot Audit",

        "generated_utc":
            utc_now(),

        "pilot_root":
            str(root),

        "sessions_expected":
            5,

        "sessions_selected":
            len(selected),

        "samples_expected":
            15,

        "samples_audited":
            len(sample_rows),

        "dataset_v1_test_read":
            False,

        "model_v1_modified":
            False,

        "thresholds_selected":
            False,

        "structural_status":
            structural_status,

        "structural_failures":
            structural_failures,

        "video_timing_warning_count":
            len(video_timing_warnings),

        "video_timing_warnings":
            video_timing_warnings,

        "overall_status":
            overall_status,

        "key_pilot_observations": {
            "You": {
                "raw_correct_top1_fraction":
                    scenario_lookup["sign_You"][
                        "sign_correct_top1_fraction"
                    ],

                "dominant_raw_label":
                    scenario_lookup["sign_You"][
                        "dominant_raw_label"
                    ],

                "mean_raw_confidence":
                    scenario_lookup["sign_You"][
                        "mean_top1_confidence"
                    ],

                "mean_rolling_total_motion":
                    scenario_lookup["sign_You"][
                        "mean_rolling_total_motion"
                    ],
            },

            "I": {
                "raw_correct_top1_fraction":
                    scenario_lookup["sign_I"][
                        "sign_correct_top1_fraction"
                    ],

                "dominant_raw_label":
                    scenario_lookup["sign_I"][
                        "dominant_raw_label"
                    ],

                "mean_raw_confidence":
                    scenario_lookup["sign_I"][
                        "mean_top1_confidence"
                    ],

                "mean_rolling_total_motion":
                    scenario_lookup["sign_I"][
                        "mean_rolling_total_motion"
                    ],
            },

            "idle": {
                "dominant_raw_label":
                    scenario_lookup["idle"][
                        "dominant_raw_label"
                    ],

                "mean_raw_confidence":
                    scenario_lookup["idle"][
                        "mean_top1_confidence"
                    ],

                "mean_rolling_total_motion":
                    scenario_lookup["idle"][
                        "mean_rolling_total_motion"
                    ],

                "mean_rolling_any_hand_percent":
                    scenario_lookup["idle"][
                        "mean_rolling_any_hand_percent"
                    ],
            },

            "unknown": {
                "dominant_raw_label":
                    scenario_lookup["unknown"][
                        "dominant_raw_label"
                    ],

                "raw_label_counts":
                    scenario_lookup["unknown"][
                        "raw_label_counts"
                    ],

                "mean_rolling_total_motion":
                    scenario_lookup["unknown"][
                        "mean_rolling_total_motion"
                    ],
            },

            "no_person": {
                "active_pose_percent":
                    scenario_lookup["no_person"][
                        "active_pose_percent"
                    ],

                "active_prediction_rows":
                    scenario_lookup["no_person"][
                        "active_prediction_rows"
                    ],
            },
        },

        "methodological_decision": (
            "Pilot data are sufficient to demonstrate that raw classifier "
            "confidence alone is not a safe serving rule. Motion, pose presence "
            "and temporal state should be calibrated on a larger NEW live "
            "calibration dataset. Dataset v1 TEST remains excluded."
        ),

        "next_stage": (
            "Use the video-timing-fixed Phase 5B.1 collector for the full "
            "calibration dataset. Do not select thresholds until the full "
            "calibration dataset is collected and independently audited."
        ),

        "evidence_files": {
            "scenario_summary_csv":
                str(scenario_csv),

            "sample_audit_csv":
                str(sample_csv),

            "motion_plot":
                str(motion_png) if motion_png else None,

            "confidence_plot":
                str(confidence_png) if confidence_png else None,
        },
    }

    summary_path = output_dir / "pilot_audit_summary.json"

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary_json,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("=" * 92)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5B.2 — FORMAL LIVE CALIBRATION PILOT AUDIT")
    print("=" * 92)
    print(f"Sessions audited             : {len(selected)}/5")
    print(f"Samples audited              : {len(sample_rows)}/15")
    print(f"Structural status            : {structural_status}")
    print(f"Video timing warnings        : {len(video_timing_warnings)}")
    print(f"Overall status               : {overall_status}")
    print()
    print("Key raw pilot behaviour")
    print(
        "  You correct top-1          : "
        f"{scenario_lookup['sign_You']['sign_correct_top1_fraction']:.2%}"
    )
    print(
        "  I correct top-1            : "
        f"{scenario_lookup['sign_I']['sign_correct_top1_fraction']:.2%}"
    )
    print(
        "  Idle dominant raw label    : "
        f"{scenario_lookup['idle']['dominant_raw_label']}"
    )
    print(
        "  No-person ACTIVE pose      : "
        f"{scenario_lookup['no_person']['active_pose_percent']:.2f}%"
    )
    print(
        "  No-person ACTIVE preds     : "
        f"{scenario_lookup['no_person']['active_prediction_rows']}"
    )
    print()
    print("Dataset v1 TEST              : NOT READ")
    print("Model v1 modified            : NO")
    print("Thresholds selected          : NO")
    print()
    print(f"Audit evidence:\n{output_dir}")


if __name__ == "__main__":
    main()
