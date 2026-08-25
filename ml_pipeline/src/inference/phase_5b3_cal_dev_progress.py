from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5B.3 — CAL-DEV Protocol v1 Progress Checker
# =============================================================================
#
# Reads only formal full_protocol_v1 CAL-DEV collection summaries.
# It does not inspect Dataset v1 TEST and does not select thresholds.
# =============================================================================

import json
from collections import defaultdict
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "full_protocol_v1"
    / "cal_dev"
)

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

TARGETS = {
    **{
        f"sign:{label}": 5
        for label in LABELS
    },
    "idle": 20,
    "unknown": 25,
    "no_person": 12,
}

EXPECTED_TOTAL = 157


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    counts = defaultdict(int)
    sessions = []

    if ROOT.exists():
        for path in sorted(
            ROOT.glob("*/collection_summary.json")
        ):
            data = load_json(path)

            if data.get("subset") != "cal_dev":
                continue

            if data.get("protocol_id") != "ssl_live_calibration_protocol_v1":
                continue

            if data.get("dataset_v1_test_read") is not False:
                continue

            if data.get("model_v1_modified") is not False:
                continue

            scenario = data.get("scenario")
            label = data.get("sign_label")
            completed = int(
                data.get(
                    "completed_samples",
                    0,
                )
            )

            if scenario == "sign":
                key = f"sign:{label}"
            else:
                key = scenario

            counts[key] += completed

            sessions.append(
                (
                    path.parent.name,
                    key,
                    completed,
                )
            )

    print("=" * 88)
    print("PHASE 5B.3 — CAL-DEV PROTOCOL v1 PROGRESS")
    print("=" * 88)

    total = 0
    all_exact = True

    for key, target in TARGETS.items():
        actual = counts.get(key, 0)
        total += actual

        if actual == target:
            status = "COMPLETE"
        elif actual < target:
            status = f"NEED {target - actual}"
            all_exact = False
        else:
            status = f"OVER by {actual - target}"
            all_exact = False

        print(
            f"{key:<24} {actual:>3}/{target:<3}  {status}"
        )

    print("-" * 88)
    print(
        f"TOTAL                    {total:>3}/{EXPECTED_TOTAL}"
    )

    print()
    print("Dataset v1 TEST          : NOT READ BY THIS CHECKER")
    print("Threshold selection      : NOT PERFORMED")

    if all_exact and total == EXPECTED_TOTAL:
        print()
        print("CAL-DEV COLLECTION STATUS: COMPLETE")
        print(
            "NEXT: independent CAL-DEV audit before any serving-rule calibration."
        )
    else:
        print()
        print("CAL-DEV COLLECTION STATUS: INCOMPLETE")
        print(
            "Continue only the scenarios marked NEED. "
            "Do not collect CAL-HOLDOUT yet."
        )


if __name__ == "__main__":
    main()
