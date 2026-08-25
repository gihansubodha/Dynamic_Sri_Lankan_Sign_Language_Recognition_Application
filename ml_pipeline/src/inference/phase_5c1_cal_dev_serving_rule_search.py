from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5C.1 — CAL-DEV Serving-Rule Calibration Search
# =============================================================================
#
# PURPOSE
# -------
# Search serving-layer rule candidates using CAL-DEV ONLY.
#
# This stage does NOT freeze rules and does NOT unlock/access CAL-HOLDOUT.
# It produces a ranked candidate table for review.
#
# Candidate rule components:
#   1) activity gate: rolling total motion
#   2) optional hand-coverage gate
#   3) classifier confidence gate
#   4) decision-margin gate
#   5) temporal top-1 persistence window
#   6) persistence ratio
#
# Serving output semantics in the simulation:
#   - NO_SIGN    : insufficient activity / hand evidence
#   - UNCERTAIN  : active but confidence/margin/stability insufficient
#   - <SIGN>     : stable accepted known sign
#
# no_person is handled separately by pose-loss logic and is not passed to the
# closed-set classifier in the collector. This script evaluates candidate
# pose-loss reset lengths from the CAL-DEV frame logs, but does not freeze one.
#
# IMPORTANT
# ---------
# - Dataset v1 TEST is never read.
# - CAL-HOLDOUT is never read.
# - Model v1 is not modified/retrained.
# - This script does NOT create FROZEN_SERVING_RULES_V1.json.
# =============================================================================

import csv
import json
import math
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SCRIPT_PATH = Path(__file__).resolve()
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

CAL_DEV_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "full_protocol_v1"
    / "cal_dev"
)

AUDIT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5b4"
)

OUTPUT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c1"
)

PROTOCOL_ID = "ssl_live_calibration_protocol_v1"

LABELS = [
    "Again","Ayubowan","Baby","Dont_Know","Food","Help","How_are_you",
    "How_many","How_much","I","One","Police","Problem","Road","Small",
    "Thank_you","Time","Where","Wrong","You",
]

# Deliberately small, transparent search grid.
CONFIDENCE_THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90]
MARGIN_THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]
STABILITY_WINDOWS = [3, 5, 7]
STABILITY_RATIOS = [0.60, 0.75, 1.00]
HAND_COVERAGE_THRESHOLDS = [0.0, 5.0, 10.0]

POSE_LOSS_FRAME_CANDIDATES = [3, 5, 8, 10, 15]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def fail(message):
    raise SystemExit(
        "\nPHASE 5C.1 CALIBRATION SEARCH ABORTED\n"
        "====================================\n"
        + message
    )


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def latest_pass_audit():
    summaries = sorted(
        AUDIT_ROOT.glob("cal_dev_audit_*/CAL_DEV_AUDIT_SUMMARY.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for path in summaries:
        data = load_json(path)
        if (
            data.get("final_audit_status") == "PASS"
            and data.get("observed_total_samples") == 157
            and data.get("threshold_selection_performed") is False
            and data.get("cal_holdout_accessed") is False
        ):
            return path, data

    fail(
        "No PASS Phase 5B.4 CAL-DEV audit was found. "
        "Do not calibrate serving rules."
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def collect_samples():
    """
    Return one record per formal sample containing ordered ACTIVE prediction rows.
    """
    records = []
    no_person_frame_records = []

    for summary_path in sorted(CAL_DEV_ROOT.glob("*/collection_summary.json")):
        session_dir = summary_path.parent
        summary = load_json(summary_path)

        if summary.get("protocol_id") != PROTOCOL_ID:
            continue
        if summary.get("subset") != "cal_dev":
            continue

        scenario = summary.get("scenario")
        label = summary.get("sign_label")
        completed = int(summary.get("completed_samples", 0))

        frame_path = session_dir / "frame_log.csv"
        pred_path = session_dir / "prediction_log.csv"

        if not frame_path.exists() or not pred_path.exists():
            fail(f"Missing formal log in {session_dir}")

        frames = pd.read_csv(frame_path)
        preds = pd.read_csv(pred_path)

        active_frames = frames[frames["phase"].astype(str) == "ACTIVE"].copy()
        active_preds = preds[preds["phase"].astype(str) == "ACTIVE"].copy()

        for sample_number in range(1, completed + 1):
            sf = active_frames[
                pd.to_numeric(active_frames["sample_number"], errors="coerce")
                == sample_number
            ].copy()

            sp = active_preds[
                pd.to_numeric(active_preds["sample_number"], errors="coerce")
                == sample_number
            ].copy()

            sp = sp.sort_values("elapsed_seconds").reset_index(drop=True)

            gt = (
                label
                if scenario == "sign"
                else {
                    "idle": "__IDLE__",
                    "unknown": "__UNKNOWN__",
                    "no_person": "__NO_PERSON__",
                }[scenario]
            )

            record = {
                "session": session_dir.name,
                "scenario": scenario,
                "sign_label": label,
                "sample_number": sample_number,
                "ground_truth": gt,
                "predictions": sp,
                "frames": sf.sort_values("elapsed_seconds").reset_index(drop=True),
            }

            if scenario == "no_person":
                no_person_frame_records.append(record)
            else:
                records.append(record)

    return records, no_person_frame_records


def derive_motion_thresholds(records):
    """
    Build candidate motion cut-points from the observed CAL-DEV distributions
    rather than hard-coding one arbitrary threshold.
    """
    idle_values = []
    sign_values = []

    for record in records:
        pred = record["predictions"]
        if len(pred) == 0:
            continue

        values = pd.to_numeric(
            pred["rolling_total_motion"], errors="coerce"
        ).dropna().to_numpy(dtype=float)

        if record["scenario"] == "idle":
            idle_values.extend(values.tolist())
        elif record["scenario"] == "sign":
            sign_values.extend(values.tolist())

    if not idle_values or not sign_values:
        fail("Insufficient CAL-DEV motion values.")

    idle_values = np.asarray(idle_values)
    sign_values = np.asarray(sign_values)

    candidates = {
        0.0,
        float(np.quantile(idle_values, 0.75)),
        float(np.quantile(idle_values, 0.90)),
        float(np.quantile(idle_values, 0.95)),
        float(np.quantile(idle_values, 0.99)),
        float(np.quantile(sign_values, 0.05)),
        float(np.quantile(sign_values, 0.10)),
        float(np.quantile(sign_values, 0.20)),
    }

    return sorted(round(value, 8) for value in candidates if value >= 0)


def simulate_sample(
    prediction_df,
    motion_threshold,
    hand_threshold,
    confidence_threshold,
    margin_threshold,
    stability_window,
    stability_ratio,
):
    """
    Simulate sequential serving outputs for one labelled ACTIVE sample.
    """
    outputs = []
    accepted_history = deque(maxlen=stability_window)

    for _, row in prediction_df.iterrows():
        motion = float(row["rolling_total_motion"])
        hand = float(row["rolling_any_hand_percent"])
        confidence = float(row["top1_probability"])
        margin = float(row["decision_margin"])
        raw_label = str(row["top1_label"])

        # Activity gate.
        if motion < motion_threshold or hand < hand_threshold:
            outputs.append("NO_SIGN")
            accepted_history.clear()
            continue

        # Active but not sufficiently confident/separated.
        if confidence < confidence_threshold or margin < margin_threshold:
            outputs.append("UNCERTAIN")
            accepted_history.clear()
            continue

        accepted_history.append(raw_label)

        if len(accepted_history) < stability_window:
            outputs.append("UNCERTAIN")
            continue

        counts = Counter(accepted_history)
        majority_label, majority_count = counts.most_common(1)[0]
        persistence = majority_count / stability_window

        if persistence >= stability_ratio and majority_label == raw_label:
            outputs.append(majority_label)
        else:
            outputs.append("UNCERTAIN")

    return outputs


def summarize_candidate(records, params):
    sign_samples = 0
    sign_samples_with_correct = 0
    sign_samples_with_wrong = 0
    sign_samples_with_any_sign = 0

    idle_samples = 0
    idle_false_positive_samples = 0

    unknown_samples = 0
    unknown_false_positive_samples = 0

    correct_sign_rows = 0
    wrong_sign_rows = 0
    emitted_sign_rows = 0
    total_sign_rows = 0

    per_sign = defaultdict(lambda: {
        "samples": 0,
        "success": 0,
        "wrong": 0,
    })

    for record in records:
        df = record["predictions"]
        outputs = simulate_sample(df, **params)

        known_outputs = [out for out in outputs if out in LABELS]

        if record["scenario"] == "sign":
            gt = record["sign_label"]
            sign_samples += 1
            per_sign[gt]["samples"] += 1

            has_correct = gt in known_outputs
            has_wrong = any(out != gt for out in known_outputs)

            if has_correct:
                sign_samples_with_correct += 1
                per_sign[gt]["success"] += 1

            if has_wrong:
                sign_samples_with_wrong += 1
                per_sign[gt]["wrong"] += 1

            if known_outputs:
                sign_samples_with_any_sign += 1

            for output in outputs:
                total_sign_rows += 1
                if output in LABELS:
                    emitted_sign_rows += 1
                    if output == gt:
                        correct_sign_rows += 1
                    else:
                        wrong_sign_rows += 1

        elif record["scenario"] == "idle":
            idle_samples += 1
            if known_outputs:
                idle_false_positive_samples += 1

        elif record["scenario"] == "unknown":
            unknown_samples += 1
            if known_outputs:
                unknown_false_positive_samples += 1

    sign_sample_success = (
        sign_samples_with_correct / sign_samples if sign_samples else 0.0
    )
    sign_sample_wrong = (
        sign_samples_with_wrong / sign_samples if sign_samples else 0.0
    )
    idle_rejection = (
        1.0 - idle_false_positive_samples / idle_samples
        if idle_samples else 0.0
    )
    unknown_rejection = (
        1.0 - unknown_false_positive_samples / unknown_samples
        if unknown_samples else 0.0
    )

    emitted_precision = (
        correct_sign_rows / emitted_sign_rows
        if emitted_sign_rows else 0.0
    )

    correct_row_recall = (
        correct_sign_rows / total_sign_rows
        if total_sign_rows else 0.0
    )

    # Conservative selection score:
    # prioritise rejection safety and correct sample recognition, while
    # explicitly penalising wrong sign emissions.
    score = (
        0.40 * sign_sample_success
        + 0.22 * idle_rejection
        + 0.22 * unknown_rejection
        + 0.16 * emitted_precision
        - 0.30 * sign_sample_wrong
    )

    # Worst per-sign success is useful to avoid selecting a rule that works
    # only on easy classes.
    per_sign_success = {
        label: (
            stats["success"] / stats["samples"]
            if stats["samples"] else 0.0
        )
        for label, stats in per_sign.items()
    }

    worst_sign_success = (
        min(per_sign_success.values())
        if per_sign_success else 0.0
    )

    macro_sign_success = (
        float(np.mean(list(per_sign_success.values())))
        if per_sign_success else 0.0
    )

    return {
        "score": score,
        "sign_sample_success": sign_sample_success,
        "macro_sign_sample_success": macro_sign_success,
        "worst_sign_sample_success": worst_sign_success,
        "sign_sample_wrong_emission": sign_sample_wrong,
        "idle_rejection": idle_rejection,
        "unknown_rejection": unknown_rejection,
        "emitted_sign_precision_on_sign_samples": emitted_precision,
        "correct_sign_row_recall": correct_row_recall,
        "sign_samples": sign_samples,
        "idle_samples": idle_samples,
        "unknown_samples": unknown_samples,
        "sign_samples_with_correct": sign_samples_with_correct,
        "sign_samples_with_wrong": sign_samples_with_wrong,
        "idle_false_positive_samples": idle_false_positive_samples,
        "unknown_false_positive_samples": unknown_false_positive_samples,
    }, per_sign_success


def evaluate_pose_loss(no_person_records):
    rows = []

    # Person-present ACTIVE frames are 100% pose-present in the audit, so the
    # relevant CAL-DEV quantity here is time-to-expire under sustained pose loss.
    for threshold in POSE_LOSS_FRAME_CANDIDATES:
        detection_times = []

        for record in no_person_records:
            frames = record["frames"]
            if len(frames) == 0:
                continue

            missing_run = 0
            first_elapsed = float(frames.iloc[0]["elapsed_seconds"])
            detected_elapsed = None

            for _, row in frames.iterrows():
                pose_present = int(row["pose_present"])

                if pose_present == 0:
                    missing_run += 1
                else:
                    missing_run = 0

                if missing_run >= threshold:
                    detected_elapsed = float(row["elapsed_seconds"])
                    break

            if detected_elapsed is not None:
                detection_times.append(detected_elapsed - first_elapsed)

        rows.append({
            "pose_loss_frames": threshold,
            "no_person_samples_detected": len(detection_times),
            "no_person_samples_total": len(no_person_records),
            "mean_detection_seconds": (
                float(np.mean(detection_times)) if detection_times else ""
            ),
            "max_detection_seconds": (
                float(np.max(detection_times)) if detection_times else ""
            ),
        })

    return rows


def main():
    print("=" * 96)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5C.1 — CAL-DEV SERVING-RULE CALIBRATION SEARCH")
    print("=" * 96)

    audit_path, audit = latest_pass_audit()
    print(f"Verified CAL-DEV audit : {audit_path}")
    print("CAL-HOLDOUT            : LOCKED / NOT READ")
    print("Dataset v1 TEST        : NOT READ")
    print()

    records, no_person_records = collect_samples()

    sign_count = sum(r["scenario"] == "sign" for r in records)
    idle_count = sum(r["scenario"] == "idle" for r in records)
    unknown_count = sum(r["scenario"] == "unknown" for r in records)

    if (sign_count, idle_count, unknown_count, len(no_person_records)) != (
        100, 20, 25, 12
    ):
        fail(
            "Unexpected CAL-DEV sample inventory: "
            f"sign={sign_count}, idle={idle_count}, unknown={unknown_count}, "
            f"no_person={len(no_person_records)}"
        )

    motion_thresholds = derive_motion_thresholds(records)

    output_dir = (
        OUTPUT_ROOT
        / f"rule_search_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    trial_rows = []
    per_sign_for_trial = {}

    trial_number = 0

    grid = product(
        motion_thresholds,
        HAND_COVERAGE_THRESHOLDS,
        CONFIDENCE_THRESHOLDS,
        MARGIN_THRESHOLDS,
        STABILITY_WINDOWS,
        STABILITY_RATIOS,
    )

    for (
        motion_threshold,
        hand_threshold,
        confidence_threshold,
        margin_threshold,
        stability_window,
        stability_ratio,
    ) in grid:
        trial_number += 1

        params = {
            "motion_threshold": motion_threshold,
            "hand_threshold": hand_threshold,
            "confidence_threshold": confidence_threshold,
            "margin_threshold": margin_threshold,
            "stability_window": stability_window,
            "stability_ratio": stability_ratio,
        }

        metrics, per_sign = summarize_candidate(records, params)

        row = {
            "trial": trial_number,
            **params,
            **metrics,
        }

        trial_rows.append(row)
        per_sign_for_trial[trial_number] = per_sign

    # Rank conservatively:
    # score first, then lower wrong-emission, higher worst-class success,
    # higher unknown/idle rejection, and simpler shorter stability window.
    ranked = sorted(
        trial_rows,
        key=lambda row: (
            row["score"],
            -row["sign_sample_wrong_emission"],
            row["worst_sign_sample_success"],
            row["unknown_rejection"],
            row["idle_rejection"],
            -row["stability_window"],
        ),
        reverse=True,
    )

    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank

    top = ranked[0]
    top_per_sign = per_sign_for_trial[top["trial"]]

    # Do not freeze automatically.
    top_candidate = {
        "status": "PROVISIONAL_NOT_FROZEN",
        "selected_from": "CAL-DEV only",
        "trial": top["trial"],
        "rank": 1,
        "parameters": {
            key: top[key]
            for key in [
                "motion_threshold",
                "hand_threshold",
                "confidence_threshold",
                "margin_threshold",
                "stability_window",
                "stability_ratio",
            ]
        },
        "metrics": {
            key: top[key]
            for key in [
                "score",
                "sign_sample_success",
                "macro_sign_sample_success",
                "worst_sign_sample_success",
                "sign_sample_wrong_emission",
                "idle_rejection",
                "unknown_rejection",
                "emitted_sign_precision_on_sign_samples",
                "correct_sign_row_recall",
            ]
        },
        "per_sign_sample_success": top_per_sign,
        "warning": (
            "This candidate is not frozen and CAL-HOLDOUT remains locked. "
            "Review the candidate evidence before Phase 5C.2 rule freeze."
        ),
    }

    write_csv(output_dir / "all_rule_search_trials.csv", trial_rows)
    write_csv(output_dir / "top_25_rule_candidates.csv", ranked[:25])

    per_sign_rows = [
        {
            "sign": label,
            "sample_success_fraction": top_per_sign.get(label, 0.0),
        }
        for label in LABELS
    ]
    write_csv(output_dir / "provisional_candidate_per_sign_success.csv", per_sign_rows)

    pose_rows = evaluate_pose_loss(no_person_records)
    write_csv(output_dir / "pose_loss_candidate_analysis.csv", pose_rows)

    with (output_dir / "PROVISIONAL_RULE_CANDIDATE.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(top_candidate, file, indent=2, ensure_ascii=False)

    # Figure: top candidate per-sign sample success.
    plt.figure(figsize=(13, 6))
    plt.bar(
        [row["sign"] for row in per_sign_rows],
        [row["sample_success_fraction"] for row in per_sign_rows],
    )
    plt.ylim(0, 1.0)
    plt.ylabel("Fraction of 5 CAL-DEV samples with >=1 correct stable output")
    plt.xlabel("Sign")
    plt.title(
        "Phase 5C.1 — Provisional Serving Rule Candidate by Sign\n"
        "(CAL-DEV only; not frozen; not CAL-HOLDOUT performance)"
    )
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    plt.savefig(
        output_dir / "provisional_candidate_per_sign_success.png",
        dpi=180,
    )
    plt.close()

    # Figure: safety/performance trade-off for top 25.
    top25 = ranked[:25]
    plt.figure(figsize=(10, 6))
    plt.scatter(
        [row["sign_sample_success"] for row in top25],
        [
            (row["idle_rejection"] + row["unknown_rejection"]) / 2.0
            for row in top25
        ],
    )
    plt.xlabel("Known-sign sample success")
    plt.ylabel("Mean idle/unknown rejection")
    plt.title(
        "Phase 5C.1 — Top Candidate Trade-off\n"
        "(CAL-DEV only)"
    )
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(
        output_dir / "top_candidate_tradeoff.png",
        dpi=180,
    )
    plt.close()

    summary = {
        "phase": "Phase 5C.1 CAL-DEV Serving-Rule Calibration Search",
        "generated_utc": utc_now(),
        "cal_dev_audit": str(audit_path),
        "cal_dev_samples": {
            "sign": sign_count,
            "idle": idle_count,
            "unknown": unknown_count,
            "no_person": len(no_person_records),
            "total": 157,
        },
        "grid": {
            "motion_thresholds": motion_thresholds,
            "hand_coverage_thresholds": HAND_COVERAGE_THRESHOLDS,
            "confidence_thresholds": CONFIDENCE_THRESHOLDS,
            "margin_thresholds": MARGIN_THRESHOLDS,
            "stability_windows": STABILITY_WINDOWS,
            "stability_ratios": STABILITY_RATIOS,
            "total_trials": len(trial_rows),
        },
        "provisional_candidate": top_candidate,
        "pose_loss_candidates": pose_rows,
        "dataset_v1_test_read": False,
        "model_v1_modified": False,
        "cal_holdout_accessed": False,
        "rules_frozen": False,
        "next_stage": (
            "Review the provisional candidate and top-ranked trade-offs. "
            "Phase 5C.2 will explicitly freeze one serving-rule set and create "
            "the CAL-HOLDOUT unlock manifest. Do not collect/access CAL-HOLDOUT yet."
        ),
    }

    with (output_dir / "PHASE_5C1_CALIBRATION_SUMMARY.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print(f"CAL-DEV samples       : 157/157")
    print(f"Grid trials           : {len(trial_rows)}")
    print(f"Provisional trial     : {top['trial']}")
    print(f"Score                 : {top['score']:.4f}")
    print(f"Sign sample success   : {top['sign_sample_success']:.2%}")
    print(f"Wrong-sign samples    : {top['sign_sample_wrong_emission']:.2%}")
    print(f"Idle rejection        : {top['idle_rejection']:.2%}")
    print(f"Unknown rejection     : {top['unknown_rejection']:.2%}")
    print(f"Worst-sign success    : {top['worst_sign_sample_success']:.2%}")
    print()
    print("RULE STATUS           : PROVISIONAL / NOT FROZEN")
    print("CAL-HOLDOUT           : NOT READ / REMAINS LOCKED")
    print("Dataset v1 TEST       : NOT READ")
    print("Model v1 modified     : NO")
    print()
    print(f"Evidence:\n{output_dir}")
    print()
    print("NEXT: review Phase 5C.1 results before Phase 5C.2 freeze.")


if __name__ == "__main__":
    main()
