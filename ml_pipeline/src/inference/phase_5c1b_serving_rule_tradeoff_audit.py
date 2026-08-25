from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5C.1b — Serving-Rule Trade-off Audit
# =============================================================================
#
# PURPOSE
# -------
# Review the completed Phase 5C.1 CAL-DEV rule search before any rule freeze.
# This script does NOT retrain Model v1, does NOT access CAL-HOLDOUT, and does
# NOT freeze a serving rule.
#
# It checks whether any global threshold rule simultaneously provides:
#   - good known-sign coverage,
#   - no completely suppressed sign class,
#   - strong idle rejection,
#   - strong unknown rejection,
#   - controlled wrong-sign emissions.
#
# If no global threshold candidate satisfies all diagnostic targets, the script
# explicitly recommends NOT freezing the threshold-only rule family and moving
# to a second-stage serving-gate comparison on CAL-DEV.
# =============================================================================

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


SCRIPT_PATH = Path(__file__).resolve()
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

PHASE_5C1_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c1"
)

OUTPUT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c1b"
)

# These are diagnostic review targets, not frozen production requirements.
TARGETS = {
    "idle_rejection_min": 0.95,
    "unknown_rejection_min": 0.80,
    "worst_sign_sample_success_min": 0.40,
    "wrong_sign_sample_emission_max": 0.15,
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def fail(message):
    raise SystemExit(
        "\nPHASE 5C.1b TRADE-OFF AUDIT ABORTED\n"
        "==================================\n"
        + message
    )


def latest_rule_search():
    candidates = sorted(
        PHASE_5C1_ROOT.glob("rule_search_*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    for folder in candidates:
        trials = folder / "all_rule_search_trials.csv"
        summary = folder / "PHASE_5C1_CALIBRATION_SUMMARY.json"

        if trials.exists() and summary.exists():
            return folder

    fail("No complete Phase 5C.1 rule-search folder was found.")


def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def best_row(df, mask, sort_columns, ascending):
    subset = df.loc[mask].copy()

    if len(subset) == 0:
        return None

    return subset.sort_values(
        sort_columns,
        ascending=ascending,
    ).iloc[0]


def row_to_dict(row):
    if row is None:
        return None

    fields = [
        "trial",
        "motion_threshold",
        "hand_threshold",
        "confidence_threshold",
        "margin_threshold",
        "stability_window",
        "stability_ratio",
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

    result = {}

    for field in fields:
        value = row[field]

        if field in {
            "trial",
            "stability_window",
        }:
            result[field] = int(value)
        else:
            result[field] = float(value)

    return result


def main():
    search_dir = latest_rule_search()

    trials_path = search_dir / "all_rule_search_trials.csv"
    provisional_path = search_dir / "PROVISIONAL_RULE_CANDIDATE.json"

    trials = pd.read_csv(trials_path)

    required_columns = [
        "trial",
        "score",
        "sign_sample_success",
        "worst_sign_sample_success",
        "sign_sample_wrong_emission",
        "idle_rejection",
        "unknown_rejection",
        "emitted_sign_precision_on_sign_samples",
    ]

    missing = [
        col
        for col in required_columns
        if col not in trials.columns
    ]

    if missing:
        fail(
            "Missing required trial columns: "
            + ", ".join(missing)
        )

    for column in trials.columns:
        if column != "trial":
            trials[column] = pd.to_numeric(
                trials[column],
                errors="coerce",
            )

    if trials.isna().any().any():
        fail("NaN values detected in rule-search trial table.")

    provisional = None

    if provisional_path.exists():
        with provisional_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            provisional = json.load(file)

    # -------------------------------------------------------------------------
    # Diagnostic constraint audit
    # -------------------------------------------------------------------------
    constraint_mask = (
        (trials["idle_rejection"] >= TARGETS["idle_rejection_min"])
        & (
            trials["unknown_rejection"]
            >= TARGETS["unknown_rejection_min"]
        )
        & (
            trials["worst_sign_sample_success"]
            >= TARGETS["worst_sign_sample_success_min"]
        )
        & (
            trials["sign_sample_wrong_emission"]
            <= TARGETS["wrong_sign_sample_emission_max"]
        )
    )

    feasible_count = int(
        constraint_mask.sum()
    )

    # Safety-first / coverage-first / balanced diagnostic exemplars.
    safety_first = best_row(
        trials,
        (
            trials["idle_rejection"] >= 0.95
        )
        & (
            trials["unknown_rejection"] >= 0.95
        ),
        [
            "sign_sample_success",
            "sign_sample_wrong_emission",
            "emitted_sign_precision_on_sign_samples",
        ],
        [
            False,
            True,
            False,
        ],
    )

    coverage_floor = best_row(
        trials,
        (
            trials["worst_sign_sample_success"] >= 0.40
        )
        & (
            trials["idle_rejection"] >= 0.95
        ),
        [
            "sign_sample_success",
            "sign_sample_wrong_emission",
            "unknown_rejection",
        ],
        [
            False,
            True,
            False,
        ],
    )

    unknown_84 = best_row(
        trials,
        (
            trials["unknown_rejection"] >= 0.84
        )
        & (
            trials["idle_rejection"] >= 0.95
        ),
        [
            "sign_sample_success",
            "sign_sample_wrong_emission",
            "emitted_sign_precision_on_sign_samples",
        ],
        [
            False,
            True,
            False,
        ],
    )

    unknown_92 = best_row(
        trials,
        (
            trials["unknown_rejection"] >= 0.92
        )
        & (
            trials["idle_rejection"] >= 0.95
        ),
        [
            "sign_sample_success",
            "sign_sample_wrong_emission",
            "emitted_sign_precision_on_sign_samples",
        ],
        [
            False,
            True,
            False,
        ],
    )

    exemplars = []

    for name, row in [
        ("safety_first_unknown_95", safety_first),
        ("coverage_floor_worst_sign_40", coverage_floor),
        ("balanced_unknown_84", unknown_84),
        ("high_safety_unknown_92", unknown_92),
    ]:
        if row is None:
            continue

        item = {
            "candidate_family": name,
            **row_to_dict(row),
        }

        exemplars.append(item)

    # -------------------------------------------------------------------------
    # Pareto-like summary
    # -------------------------------------------------------------------------
    # Keep candidates that are not strictly dominated across these four
    # objectives: higher sign success, higher unknown rejection, lower wrong
    # emissions, higher worst-sign success.
    pareto_rows = []

    values = trials[
        [
            "sign_sample_success",
            "unknown_rejection",
            "sign_sample_wrong_emission",
            "worst_sign_sample_success",
        ]
    ].to_numpy()

    # Efficient enough for 5400 trials with simple pre-sorting.
    ordered = trials.sort_values(
        [
            "sign_sample_success",
            "unknown_rejection",
            "worst_sign_sample_success",
            "sign_sample_wrong_emission",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
    )

    best_seen = []

    for _, row in ordered.iterrows():
        dominated = False

        for prior in best_seen:
            if (
                prior["sign_sample_success"]
                >= row["sign_sample_success"]
                and prior["unknown_rejection"]
                >= row["unknown_rejection"]
                and prior["worst_sign_sample_success"]
                >= row["worst_sign_sample_success"]
                and prior["sign_sample_wrong_emission"]
                <= row["sign_sample_wrong_emission"]
                and (
                    prior["sign_sample_success"]
                    > row["sign_sample_success"]
                    or prior["unknown_rejection"]
                    > row["unknown_rejection"]
                    or prior["worst_sign_sample_success"]
                    > row["worst_sign_sample_success"]
                    or prior["sign_sample_wrong_emission"]
                    < row["sign_sample_wrong_emission"]
                )
            ):
                dominated = True
                break

        if not dominated:
            candidate = row_to_dict(row)
            pareto_rows.append(candidate)
            best_seen.append(candidate)

    # Limit evidence table to unique operating points rather than thousands of
    # tied hyperparameter configurations.
    unique_pareto = []
    seen_points = set()

    for row in pareto_rows:
        point = (
            round(row["sign_sample_success"], 8),
            round(row["unknown_rejection"], 8),
            round(row["worst_sign_sample_success"], 8),
            round(row["sign_sample_wrong_emission"], 8),
        )

        if point in seen_points:
            continue

        seen_points.add(point)
        unique_pareto.append(row)

    unique_pareto = sorted(
        unique_pareto,
        key=lambda row: (
            -row["unknown_rejection"],
            -row["sign_sample_success"],
            row["sign_sample_wrong_emission"],
        ),
    )

    # -------------------------------------------------------------------------
    # Output
    # -------------------------------------------------------------------------
    output_dir = (
        OUTPUT_ROOT
        / f"tradeoff_audit_{datetime.now():%Y%m%d_%H%M%S}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_csv(
        output_dir / "diagnostic_candidate_exemplars.csv",
        exemplars,
    )

    write_csv(
        output_dir / "pareto_operating_points.csv",
        unique_pareto,
    )

    # Scatter plot showing why the selected rule family has a genuine tradeoff.
    plt.figure(
        figsize=(10, 6)
    )

    scatter = plt.scatter(
        trials["sign_sample_success"],
        trials["unknown_rejection"],
        c=trials["sign_sample_wrong_emission"],
        s=18,
        alpha=0.55,
    )

    plt.colorbar(
        scatter,
        label="Wrong-sign sample emission",
    )

    plt.xlabel(
        "Known-sign sample success"
    )

    plt.ylabel(
        "Unknown-gesture rejection"
    )

    plt.title(
        "Phase 5C.1b — Global Serving-Rule Trade-off on CAL-DEV"
    )

    plt.xlim(
        0,
        1.0,
    )

    plt.ylim(
        0,
        1.0,
    )

    plt.tight_layout()

    tradeoff_png = (
        output_dir
        / "global_rule_tradeoff.png"
    )

    plt.savefig(
        tradeoff_png,
        dpi=180,
    )

    plt.close()

    # Worst-class coverage vs unknown rejection.
    plt.figure(
        figsize=(10, 6)
    )

    plt.scatter(
        trials["worst_sign_sample_success"],
        trials["unknown_rejection"],
        s=18,
        alpha=0.55,
    )

    plt.axvline(
        TARGETS["worst_sign_sample_success_min"],
        linestyle="--",
    )

    plt.axhline(
        TARGETS["unknown_rejection_min"],
        linestyle="--",
    )

    plt.xlabel(
        "Worst-sign CAL-DEV sample success"
    )

    plt.ylabel(
        "Unknown-gesture rejection"
    )

    plt.title(
        "Phase 5C.1b — Class Coverage vs Unknown Rejection"
    )

    plt.xlim(
        0,
        1.0,
    )

    plt.ylim(
        0,
        1.0,
    )

    plt.tight_layout()

    floor_png = (
        output_dir
        / "class_floor_vs_unknown_rejection.png"
    )

    plt.savefig(
        floor_png,
        dpi=180,
    )

    plt.close()

    provisional_zero_classes = []

    if provisional is not None:
        per_sign = provisional.get(
            "per_sign_sample_success",
            {},
        )

        provisional_zero_classes = [
            label
            for label, value in per_sign.items()
            if float(value) == 0.0
        ]

    decision = (
        "DO_NOT_FREEZE_THRESHOLD_ONLY_RULE"
        if feasible_count == 0
        else "REVIEW_FEASIBLE_THRESHOLD_RULES"
    )

    summary = {
        "phase":
            "Phase 5C.1b Serving-Rule Trade-off Audit",

        "generated_utc":
            utc_now(),

        "source_rule_search":
            str(search_dir),

        "total_trials":
            int(
                len(trials)
            ),

        "diagnostic_targets_not_frozen_requirements":
            TARGETS,

        "candidates_meeting_all_diagnostic_targets":
            feasible_count,

        "phase_5c1_provisional_zero_success_classes":
            provisional_zero_classes,

        "candidate_exemplars":
            {
                item["candidate_family"]: item
                for item in exemplars
            },

        "unique_pareto_operating_points":
            len(
                unique_pareto
            ),

        "decision":
            decision,

        "reason":
            (
                "No global threshold-only candidate simultaneously met the "
                "diagnostic targets for idle rejection, unknown rejection, "
                "minimum per-class sign coverage, and wrong-sign control. "
                "The Phase 5C.1 rank-1 candidate is safety-oriented but "
                "suppresses one or more known sign classes completely. "
                "Freezing it would knowingly remove vocabulary coverage."
                if feasible_count == 0
                else
                "At least one global threshold candidate met all diagnostic "
                "targets and may be reviewed before a freeze decision."
            ),

        "recommended_next_stage":
            (
                "Compare the threshold-only rule family against a simple "
                "second-stage serving gate trained on CAL-DEV-derived diagnostic "
                "features (pose/motion/hand coverage/confidence/margin/stability), "
                "while leaving frozen Model v1 unchanged. CAL-HOLDOUT must remain "
                "locked until one complete serving policy is selected and frozen."
                if feasible_count == 0
                else
                "Review the feasible candidates and select one explicitly; do "
                "not automatically freeze by rank."
            ),

        "dataset_v1_test_read":
            False,

        "cal_holdout_accessed":
            False,

        "model_v1_modified":
            False,

        "rules_frozen":
            False,

        "evidence_files": {
            "candidate_exemplars_csv":
                str(
                    output_dir
                    / "diagnostic_candidate_exemplars.csv"
                ),

            "pareto_operating_points_csv":
                str(
                    output_dir
                    / "pareto_operating_points.csv"
                ),

            "global_tradeoff_png":
                str(
                    tradeoff_png
                ),

            "class_floor_vs_unknown_png":
                str(
                    floor_png
                ),
        },
    }

    with (
        output_dir
        / "PHASE_5C1B_TRADEOFF_AUDIT.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("=" * 92)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5C.1b — SERVING-RULE TRADE-OFF AUDIT")
    print("=" * 92)
    print(f"Source trials                     : {len(trials)}")
    print(
        f"Candidates meeting all targets    : {feasible_count}"
    )
    print(
        "Phase 5C.1 zero-success classes  : "
        + (
            ", ".join(
                provisional_zero_classes
            )
            if provisional_zero_classes
            else "none"
        )
    )
    print()
    print(f"DECISION                          : {decision}")
    print()
    print("Dataset v1 TEST                   : NOT READ")
    print("CAL-HOLDOUT                       : NOT READ")
    print("Model v1 modified                 : NO")
    print("Rules frozen                      : NO")
    print()
    print(f"Evidence:\n{output_dir}")


if __name__ == "__main__":
    main()
