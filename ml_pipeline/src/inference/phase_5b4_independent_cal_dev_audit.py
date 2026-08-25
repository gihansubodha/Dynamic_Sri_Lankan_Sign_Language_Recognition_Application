from __future__ import annotations

# Sinhala Sign Language App
# Phase 5B.4 — Independent Full CAL-DEV Audit
#
# Audits the complete formal CAL-DEV Protocol v1 dataset BEFORE any
# SIGN/UNCERTAIN/NO-SIGN serving-rule calibration.
#
# Does NOT read Dataset v1 TEST, modify Model v1, select thresholds,
# or access CAL-HOLDOUT.

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SCRIPT_PATH = Path(__file__).resolve()
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

CAL_DEV_ROOT = (
    DATASET_DIR / "08_live_calibration" / "full_protocol_v1" / "cal_dev"
)
AUDIT_ROOT = DATASET_DIR / "08_live_calibration" / "phase_5b4"

PROTOCOL_ID = "ssl_live_calibration_protocol_v1"

LABELS = [
    "Again","Ayubowan","Baby","Dont_Know","Food","Help","How_are_you",
    "How_many","How_much","I","One","Police","Problem","Road","Small",
    "Thank_you","Time","Where","Wrong","You",
]

EXPECTED_COUNTS = {
    **{f"sign:{label}": 5 for label in LABELS},
    "idle": 20,
    "unknown": 25,
    "no_person": 12,
}
EXPECTED_TOTAL = 157

EXPECTED_VIDEO_SECONDS = 4.0
VIDEO_DURATION_TOLERANCE = 0.35
EXPECTED_VIDEO_FPS = 30.0
VIDEO_FPS_TOLERANCE = 0.5
EXPECTED_WIDTH = 1280
EXPECTED_HEIGHT = 720


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def video_metadata(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration_seconds": frames / fps if fps > 0 else None,
    }


def formal_key(scenario, label):
    return f"sign:{label}" if scenario == "sign" else scenario


def expected_gt(scenario, label):
    if scenario == "sign":
        return label
    return {
        "idle": "__IDLE__",
        "unknown": "__UNKNOWN__",
        "no_person": "__NO_PERSON__",
    }[scenario]


def main():
    print("=" * 92)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5B.4 — INDEPENDENT FULL CAL-DEV AUDIT")
    print("=" * 92)

    if not CAL_DEV_ROOT.exists():
        raise SystemExit(f"CAL-DEV root not found:\n{CAL_DEV_ROOT}")

    output_dir = AUDIT_ROOT / f"cal_dev_audit_{datetime.now():%Y%m%d_%H%M%S}"
    output_dir.mkdir(parents=True, exist_ok=False)

    failures = []
    warnings = []
    formal_counts = defaultdict(int)

    session_rows = []
    sample_rows = []
    hash_rows = []

    video_hashes = []
    sign_actual = []
    sign_pred = []
    scenario_prediction_frames = defaultdict(list)

    audited_sessions = 0

    for summary_path in sorted(CAL_DEV_ROOT.glob("*/collection_summary.json")):
        session_dir = summary_path.parent
        required = {
            "config": session_dir / "session_config.json",
            "frames": session_dir / "frame_log.csv",
            "preds": session_dir / "prediction_log.csv",
            "samples": session_dir / "sample_summary.csv",
        }

        missing = [str(p) for p in required.values() if not p.exists()]
        if missing:
            failures.append(f"{session_dir.name}: missing files: {' | '.join(missing)}")
            continue

        summary = load_json(summary_path)
        config = load_json(required["config"])

        if summary.get("protocol_id") != PROTOCOL_ID:
            continue
        if summary.get("subset") != "cal_dev":
            continue

        audited_sessions += 1

        scenario = summary.get("scenario")
        label = summary.get("sign_label")

        if scenario not in {"sign", "idle", "unknown", "no_person"}:
            failures.append(f"{session_dir.name}: invalid scenario {scenario}")
            continue

        if scenario == "sign" and label not in LABELS:
            failures.append(f"{session_dir.name}: invalid sign label {label}")
            continue

        key = formal_key(scenario, label)
        completed = int(summary.get("completed_samples", -1))
        requested = int(summary.get("requested_repetitions", -1))

        if completed != requested:
            failures.append(
                f"{session_dir.name}: completed {completed} != requested {requested}"
            )

        formal_counts[key] += max(completed, 0)

        if summary.get("dataset_v1_test_read") is not False:
            failures.append(f"{session_dir.name}: Dataset v1 TEST flag not false")
        if summary.get("model_v1_modified") is not False:
            failures.append(f"{session_dir.name}: Model v1 modified flag not false")
        if summary.get("threshold_selection_performed") is not False:
            failures.append(f"{session_dir.name}: threshold-selection flag not false")

        if config.get("protocol_id") != PROTOCOL_ID:
            failures.append(f"{session_dir.name}: config protocol mismatch")
        if config.get("subset") != "cal_dev":
            failures.append(f"{session_dir.name}: config subset mismatch")
        if config.get("scenario") != scenario:
            failures.append(f"{session_dir.name}: config scenario mismatch")
        if config.get("sign_label") != label:
            failures.append(f"{session_dir.name}: config label mismatch")

        frames = pd.read_csv(required["frames"])
        preds = pd.read_csv(required["preds"])
        samples = pd.read_csv(required["samples"])

        if len(samples) != completed:
            failures.append(
                f"{session_dir.name}: sample_summary rows {len(samples)} != {completed}"
            )

        active_frames = frames[frames["phase"].astype(str) == "ACTIVE"].copy()
        active_preds = preds[preds["phase"].astype(str) == "ACTIVE"].copy()

        gt = expected_gt(scenario, label)

        frame_gt = set(active_frames["ground_truth_label"].astype(str).unique())
        if frame_gt != {gt}:
            failures.append(f"{session_dir.name}: ACTIVE frame GT {frame_gt} != {{{gt}}}")

        if len(active_preds):
            pred_gt = set(active_preds["ground_truth_label"].astype(str).unique())
            if pred_gt != {gt}:
                failures.append(
                    f"{session_dir.name}: ACTIVE prediction GT {pred_gt} != {{{gt}}}"
                )

        if scenario == "no_person":
            pose_sum = int(
                pd.to_numeric(active_frames["pose_present"], errors="coerce")
                .fillna(0)
                .sum()
            )
            if pose_sum != 0:
                failures.append(
                    f"{session_dir.name}: no_person ACTIVE has {pose_sum} pose-positive frames"
                )
            if len(active_preds) != 0:
                failures.append(
                    f"{session_dir.name}: no_person ACTIVE generated {len(active_preds)} predictions"
                )

        clips = sorted((session_dir / "active_clips").glob("*.mp4"))
        if len(clips) != completed:
            failures.append(
                f"{session_dir.name}: {len(clips)} videos != {completed} completed samples"
            )

        timing_pass = 0

        for sample_number in range(1, completed + 1):
            sf = active_frames[
                pd.to_numeric(active_frames["sample_number"], errors="coerce")
                == sample_number
            ]
            sp = active_preds[
                pd.to_numeric(active_preds["sample_number"], errors="coerce")
                == sample_number
            ]

            if len(sf) == 0:
                failures.append(
                    f"{session_dir.name}: sample {sample_number} has no ACTIVE frame rows"
                )

            active_duration = ""
            if len(sf) >= 2:
                times = pd.to_numeric(sf["elapsed_seconds"], errors="coerce").dropna()
                if len(times) >= 2:
                    active_duration = float(times.max() - times.min())
                    if not 3.5 <= active_duration <= 4.3:
                        warnings.append(
                            f"{session_dir.name}: sample {sample_number} "
                            f"ACTIVE duration {active_duration:.3f}s"
                        )

            clip_path = clips[sample_number - 1] if len(clips) >= sample_number else None
            vmeta = None
            video_sha = ""
            video_status = "MISSING"

            if clip_path is not None:
                vmeta = video_metadata(clip_path)
                if vmeta is None:
                    failures.append(
                        f"{session_dir.name}: cannot open {clip_path.name}"
                    )
                    video_status = "FAIL"
                else:
                    video_sha = sha256_file(clip_path)
                    video_hashes.append(video_sha)

                    duration_ok = (
                        vmeta["duration_seconds"] is not None
                        and abs(vmeta["duration_seconds"] - EXPECTED_VIDEO_SECONDS)
                        <= VIDEO_DURATION_TOLERANCE
                    )
                    fps_ok = (
                        abs(vmeta["fps"] - EXPECTED_VIDEO_FPS)
                        <= VIDEO_FPS_TOLERANCE
                    )
                    size_ok = (
                        vmeta["width"] == EXPECTED_WIDTH
                        and vmeta["height"] == EXPECTED_HEIGHT
                    )

                    if duration_ok:
                        timing_pass += 1

                    video_status = "PASS" if duration_ok and fps_ok and size_ok else "WARNING"

                    if not duration_ok:
                        warnings.append(
                            f"{session_dir.name}/{clip_path.name}: "
                            f"duration={vmeta['duration_seconds']}"
                        )
                    if not fps_ok:
                        warnings.append(
                            f"{session_dir.name}/{clip_path.name}: fps={vmeta['fps']}"
                        )
                    if not size_ok:
                        warnings.append(
                            f"{session_dir.name}/{clip_path.name}: "
                            f"size={vmeta['width']}x{vmeta['height']}"
                        )

            correct_rows = ""
            correct_fraction = ""

            if scenario == "sign":
                correct_rows = int(
                    (sp["top1_label"].astype(str) == label).sum()
                )
                correct_fraction = (
                    correct_rows / len(sp) if len(sp) else 0.0
                )
                sign_actual.extend([label] * len(sp))
                sign_pred.extend(sp["top1_label"].astype(str).tolist())

            sample_rows.append({
                "session": session_dir.name,
                "scenario": scenario,
                "sign_label": label or "",
                "sample_number": sample_number,
                "active_frame_rows": int(len(sf)),
                "active_duration_seconds": active_duration,
                "active_pose_percent": (
                    float(
                        pd.to_numeric(sf["pose_present"], errors="coerce")
                        .fillna(0).mean() * 100.0
                    )
                    if len(sf) else ""
                ),
                "active_prediction_rows": int(len(sp)),
                "raw_correct_top1_rows": correct_rows,
                "raw_correct_top1_fraction": correct_fraction,
                "dominant_raw_top1": (
                    Counter(sp["top1_label"].astype(str).tolist()).most_common(1)[0][0]
                    if len(sp) else ""
                ),
                "mean_top1_confidence": (
                    float(pd.to_numeric(sp["top1_probability"], errors="coerce").mean())
                    if len(sp) else ""
                ),
                "mean_decision_margin": (
                    float(pd.to_numeric(sp["decision_margin"], errors="coerce").mean())
                    if len(sp) else ""
                ),
                "mean_rolling_total_motion": (
                    float(pd.to_numeric(sp["rolling_total_motion"], errors="coerce").mean())
                    if len(sp) else ""
                ),
                "mean_rolling_any_hand_percent": (
                    float(pd.to_numeric(sp["rolling_any_hand_percent"], errors="coerce").mean())
                    if len(sp) else ""
                ),
                "video_file": clip_path.name if clip_path else "",
                "video_sha256": video_sha,
                "video_fps": vmeta["fps"] if vmeta else "",
                "video_frames": vmeta["frames"] if vmeta else "",
                "video_width": vmeta["width"] if vmeta else "",
                "video_height": vmeta["height"] if vmeta else "",
                "video_playback_seconds": vmeta["duration_seconds"] if vmeta else "",
                "video_status": video_status,
            })

        if len(active_preds):
            scenario_prediction_frames[key].append(active_preds)

        raw_counts = Counter(active_preds["top1_label"].astype(str).tolist())

        session_rows.append({
            "session": session_dir.name,
            "scenario_key": key,
            "completed_samples": completed,
            "active_frame_rows": int(len(active_frames)),
            "active_prediction_rows": int(len(active_preds)),
            "dominant_raw_top1": (
                raw_counts.most_common(1)[0][0] if raw_counts else ""
            ),
            "raw_top1_counts": json.dumps(
                dict(raw_counts), ensure_ascii=False, sort_keys=True
            ),
            "video_timing_pass_count": timing_pass,
            "video_count": len(clips),
        })

        for evidence_path in [
            summary_path,
            required["config"],
            required["frames"],
            required["preds"],
            required["samples"],
        ]:
            hash_rows.append({
                "relative_path": str(evidence_path.relative_to(CAL_DEV_ROOT)),
                "size_bytes": evidence_path.stat().st_size,
                "sha256": sha256_file(evidence_path),
            })

    # Exact protocol counts.
    for key, expected in EXPECTED_COUNTS.items():
        observed = int(formal_counts.get(key, 0))
        if observed != expected:
            failures.append(
                f"COUNT MISMATCH {key}: observed={observed}, expected={expected}"
            )

    observed_total = int(sum(formal_counts.values()))
    if observed_total != EXPECTED_TOTAL:
        failures.append(
            f"TOTAL MISMATCH {observed_total} != {EXPECTED_TOTAL}"
        )

    duplicate_video_hashes = len(video_hashes) - len(set(video_hashes))
    if duplicate_video_hashes:
        warnings.append(
            f"Duplicate ACTIVE-video hashes: {duplicate_video_hashes}"
        )

    # Save protocol counts.
    count_rows = [
        {
            "scenario_key": key,
            "expected": expected,
            "observed": int(formal_counts.get(key, 0)),
            "status": (
                "PASS" if int(formal_counts.get(key, 0)) == expected else "FAIL"
            ),
        }
        for key, expected in EXPECTED_COUNTS.items()
    ]

    # Aggregate descriptive scenario evidence.
    descriptive_rows = []

    for key in EXPECTED_COUNTS:
        pieces = scenario_prediction_frames.get(key, [])

        if not pieces:
            descriptive_rows.append({
                "scenario_key": key,
                "prediction_rows": 0,
                "dominant_raw_top1": "",
                "raw_top1_counts": "{}",
                "mean_top1_confidence": "",
                "mean_decision_margin": "",
                "mean_rolling_total_motion": "",
                "mean_rolling_any_hand_percent": "",
            })
            continue

        merged = pd.concat(pieces, ignore_index=True)
        counts = Counter(merged["top1_label"].astype(str).tolist())

        descriptive_rows.append({
            "scenario_key": key,
            "prediction_rows": int(len(merged)),
            "dominant_raw_top1": counts.most_common(1)[0][0],
            "raw_top1_counts": json.dumps(
                dict(counts), ensure_ascii=False, sort_keys=True
            ),
            "mean_top1_confidence": float(
                pd.to_numeric(merged["top1_probability"], errors="coerce").mean()
            ),
            "mean_decision_margin": float(
                pd.to_numeric(merged["decision_margin"], errors="coerce").mean()
            ),
            "mean_rolling_total_motion": float(
                pd.to_numeric(merged["rolling_total_motion"], errors="coerce").mean()
            ),
            "mean_rolling_any_hand_percent": float(
                pd.to_numeric(merged["rolling_any_hand_percent"], errors="coerce").mean()
            ),
        })

    write_csv(output_dir / "cal_dev_protocol_counts.csv", count_rows)
    write_csv(output_dir / "cal_dev_session_audit.csv", session_rows)
    write_csv(output_dir / "cal_dev_sample_audit.csv", sample_rows)
    write_csv(
        output_dir / "cal_dev_scenario_descriptive_summary.csv",
        descriptive_rows,
    )
    write_csv(output_dir / "cal_dev_evidence_sha256.csv", hash_rows)

    # Descriptive figure 1: raw top-1 agreement by sign.
    sign_agreement = []

    for label in LABELS:
        rows = [
            row for row in sample_rows
            if row["scenario"] == "sign"
            and row["sign_label"] == label
        ]
        total_preds = sum(int(row["active_prediction_rows"]) for row in rows)
        correct = sum(int(row["raw_correct_top1_rows"]) for row in rows)
        fraction = correct / total_preds if total_preds else 0.0
        sign_agreement.append((label, fraction))

    plt.figure(figsize=(13, 6))
    plt.bar(
        [item[0] for item in sign_agreement],
        [item[1] for item in sign_agreement],
    )
    plt.ylim(0, 1.0)
    plt.ylabel("Raw top-1 fraction within labelled ACTIVE windows")
    plt.xlabel("Known sign")
    plt.title(
        "CAL-DEV — Raw Window-Level Top-1 Agreement by Sign\n"
        "(Descriptive only; not final live accuracy)"
    )
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    agreement_png = output_dir / "cal_dev_raw_top1_agreement_by_sign.png"
    plt.savefig(agreement_png, dpi=180)
    plt.close()

    # Descriptive figure 2: raw sign-window prediction matrix.
    index = {label: i for i, label in enumerate(LABELS)}
    matrix = np.zeros((20, 20), dtype=int)

    for actual, predicted in zip(sign_actual, sign_pred):
        if actual in index and predicted in index:
            matrix[index[actual], index[predicted]] += 1

    plt.figure(figsize=(11, 9))
    image = plt.imshow(matrix, aspect="auto")
    plt.colorbar(image)
    plt.xticks(np.arange(20), LABELS, rotation=90)
    plt.yticks(np.arange(20), LABELS)
    plt.xlabel("Raw predicted class")
    plt.ylabel("Labelled ACTIVE sign")
    plt.title(
        "CAL-DEV — Raw Window-Level Prediction Matrix\n"
        "(Descriptive only; rolling windows include transition context)"
    )
    plt.tight_layout()
    matrix_png = output_dir / "cal_dev_raw_window_prediction_matrix.png"
    plt.savefig(matrix_png, dpi=180)
    plt.close()

    # Descriptive figure 3: rolling motion by scenario.
    motion_rows = [
        (row["scenario_key"], float(row["mean_rolling_total_motion"]))
        for row in descriptive_rows
        if row["mean_rolling_total_motion"] != ""
    ]

    plt.figure(figsize=(14, 6))
    plt.bar(
        [item[0] for item in motion_rows],
        [item[1] for item in motion_rows],
    )
    plt.ylabel("Mean rolling total motion")
    plt.xlabel("CAL-DEV scenario")
    plt.title("CAL-DEV — Mean Rolling Motion by Scenario")
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    motion_png = output_dir / "cal_dev_mean_rolling_motion_by_scenario.png"
    plt.savefig(motion_png, dpi=180)
    plt.close()

    final_status = "PASS" if not failures else "FAIL"

    summary = {
        "phase": "Phase 5B.4 Independent Full CAL-DEV Audit",
        "generated_utc": utc_now(),
        "protocol_id": PROTOCOL_ID,
        "subset": "cal_dev",
        "expected_total_samples": EXPECTED_TOTAL,
        "observed_total_samples": observed_total,
        "audited_formal_sessions": audited_sessions,
        "expected_counts": EXPECTED_COUNTS,
        "observed_counts": {
            key: int(formal_counts.get(key, 0))
            for key in EXPECTED_COUNTS
        },
        "active_video_files_hashed": len(video_hashes),
        "duplicate_active_video_hashes": duplicate_video_hashes,
        "dataset_v1_test_read": False,
        "model_v1_modified": False,
        "threshold_selection_performed": False,
        "cal_holdout_accessed": False,
        "critical_failures": failures,
        "warnings": warnings,
        "final_audit_status": final_status,
        "decision": (
            "CAL-DEV Protocol v1 passed the independent audit. "
            "Serving-rule calibration may begin using CAL-DEV only; "
            "CAL-HOLDOUT remains locked."
            if final_status == "PASS"
            else
            "CAL-DEV audit failed. Do not calibrate serving rules."
        ),
        "evidence_files": {
            "protocol_counts_csv": str(
                output_dir / "cal_dev_protocol_counts.csv"
            ),
            "session_audit_csv": str(
                output_dir / "cal_dev_session_audit.csv"
            ),
            "sample_audit_csv": str(
                output_dir / "cal_dev_sample_audit.csv"
            ),
            "scenario_descriptive_summary_csv": str(
                output_dir / "cal_dev_scenario_descriptive_summary.csv"
            ),
            "evidence_sha256_csv": str(
                output_dir / "cal_dev_evidence_sha256.csv"
            ),
            "raw_top1_agreement_png": str(agreement_png),
            "raw_window_prediction_matrix_png": str(matrix_png),
            "mean_rolling_motion_png": str(motion_png),
        },
        "interpretation": [
            "Raw ACTIVE-window top-1 agreement is descriptive, not final live accuracy.",
            "No serving threshold is selected by this audit.",
            "CAL-HOLDOUT must remain untouched until the serving rules are frozen.",
        ],
    }

    summary_path = output_dir / "CAL_DEV_AUDIT_SUMMARY.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print(f"Formal sessions audited      : {audited_sessions}")
    print(f"Formal CAL-DEV samples       : {observed_total}/{EXPECTED_TOTAL}")
    print(f"ACTIVE videos hashed         : {len(video_hashes)}")
    print(f"Duplicate video hashes       : {duplicate_video_hashes}")
    print(f"Critical failures            : {len(failures)}")
    print(f"Warnings                     : {len(warnings)}")
    print()
    print(f"FINAL CAL-DEV AUDIT          : {final_status}")
    print()
    print("Dataset v1 TEST              : NOT READ")
    print("Model v1 modified            : NO")
    print("Thresholds selected          : NO")
    print("CAL-HOLDOUT accessed         : NO")
    print()
    print(f"Audit evidence:\n{output_dir}")

    if final_status == "PASS":
        print()
        print("NEXT:")
        print(
            "Phase 5C.1 — calibrate serving-layer rules on CAL-DEV only, "
            "then freeze the full rule set before CAL-HOLDOUT is unlocked."
        )
    else:
        print()
        print("STOP. Do not calibrate serving rules.")


if __name__ == "__main__":
    main()
