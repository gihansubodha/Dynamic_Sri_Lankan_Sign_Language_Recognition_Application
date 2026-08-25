from __future__ import annotations

# =============================================================================
# Sinhala Sign Language App
# Phase 5C.3 — Freeze Serving Policy v1 and Unlock CAL-HOLDOUT
# =============================================================================
#
# PURPOSE
# -------
# Freeze the explicitly selected Phase 5C.2 second-stage serving policy:
#
#   Frozen Transformer Model v1
#       -> diagnostic-only Random Forest safe-output gate
#       -> gate probability threshold
#       -> temporal label-persistence rule
#       -> pose-loss suppression/reset rule
#       -> SIGN / UNCERTAIN / NO_SIGN serving states
#
# This stage:
#   - verifies the PASS CAL-DEV audit,
#   - verifies rejection of the threshold-only policy family,
#   - verifies the selected Phase 5C.2 provisional gate is feasible,
#   - rebuilds the exact CAL-DEV gate training matrix,
#   - fits the selected gate ONCE on all CAL-DEV prediction rows,
#   - serializes and round-trip verifies the gate artifact,
#   - freezes the feature order and serving-state contract,
#   - hashes the frozen artifacts and source/evidence,
#   - creates FROZEN_SERVING_RULES_V1.json ONLY after every check passes.
#
# It DOES NOT:
#   - read Dataset v1 TEST,
#   - read CAL-HOLDOUT,
#   - retrain/modify frozen Transformer Model v1,
#   - tune any new hyperparameter after Phase 5C.2.
#
# IMPORTANT
# ---------
# The binary gate cannot correct class identity. It only accepts or suppresses
# the frozen Transformer's raw class.
# =============================================================================

import hashlib
import importlib.util
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn


# =============================================================================
# Paths
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
CODES_DIR = SCRIPT_PATH.parents[3]
DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

INFERENCE_DIR = SCRIPT_PATH.parent

PHASE_5C2_SOURCE = (
    INFERENCE_DIR
    / "phase_5c2_second_stage_serving_gate_comparison.py"
)

CAL_DEV_AUDIT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5b4"
)

TRADEOFF_AUDIT_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c1b"
)

GATE_COMPARISON_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c2"
)

FREEZE_ROOT = (
    DATASET_DIR
    / "08_live_calibration"
    / "phase_5c"
)

FROZEN_POLICY_DIR = (
    FREEZE_ROOT
    / "serving_policy_v1"
)

UNLOCK_MANIFEST = (
    FREEZE_ROOT
    / "FROZEN_SERVING_RULES_V1.json"
)

MODEL_V1_MANIFEST = (
    DATASET_DIR
    / "06_models"
    / "frozen"
    / "model_v1_final"
    / "FINAL_MODEL_V1_MANIFEST.json"
)

MODEL_V1_CHECKPOINT = (
    DATASET_DIR
    / "06_models"
    / "frozen"
    / "model_v1_final"
    / "best_transformer_model_v1.pt"
)

PROTOCOL_ID = "ssl_live_calibration_protocol_v1"
SERVING_POLICY_ID = "ssl_serving_policy_v1"

# These values are NOT newly tuned here.
# The script verifies that they exactly match the feasible provisional
# Phase 5C.2 candidate before freezing.
EXPECTED_SELECTED_GATE = {
    "model": "rf_diag",
    "gate_probability_threshold": 0.65,
    "stability_window": 3,
    "stability_ratio": 0.60,
}

# Pose-loss analysis in Phase 5C.1 showed 3/5/8/10/15-frame candidates all
# detected all 12 no-person CAL-DEV samples. Eight consecutive missing-pose
# frames is frozen as the buffer/history RESET point: fast (~quarter-second in
# the observed CAL-DEV stream) but less sensitive than 3/5-frame transient loss.
POSE_LOSS_RESET_FRAMES = 8

# Visible output is suppressed immediately whenever current pose is absent.
POSE_MISSING_VISIBLE_STATE = "NO_SIGN"


# =============================================================================
# Utilities
# =============================================================================

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def fail(message: str):
    raise SystemExit(
        "\nPHASE 5C.3 SERVING POLICY FREEZE ABORTED\n"
        "=======================================\n"
        + message
    )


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


def sha256_file(path: Path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(chunk_size)
            if not block:
                break
            digest.update(block)

    return digest.hexdigest()


def sha256_bytes(data: bytes):
    return hashlib.sha256(data).hexdigest()


def latest_matching_json(
    root: Path,
    pattern: str,
    predicate,
):
    paths = sorted(
        root.glob(pattern),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for path in paths:
        data = load_json(path)

        if predicate(data):
            return path, data

    return None, None


def import_module_from_path(
    module_name: str,
    path: Path,
):
    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        fail(
            f"Could not import source:\n{path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def canonical_training_matrix_sha256(
    data,
    feature_names,
):
    """
    Hash the exact ordered gate training contract:
      sample uid, raw class, feature order/values, target.
    """
    digest = hashlib.sha256()

    digest.update(
        json.dumps(
            feature_names,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    )

    for _, row in data.iterrows():
        digest.update(
            str(
                row["sample_uid"]
            ).encode("utf-8")
        )

        digest.update(
            b"\0"
        )

        digest.update(
            str(
                row["raw_top1_label"]
            ).encode("utf-8")
        )

        digest.update(
            b"\0"
        )

        feature_vector = np.asarray(
            [
                float(
                    row[
                        feature
                    ]
                )
                for feature in feature_names
            ],
            dtype=np.float64,
        )

        digest.update(
            feature_vector.tobytes(
                order="C"
            )
        )

        digest.update(
            np.asarray(
                [
                    int(
                        row[
                            "safe_accept_target"
                        ]
                    )
                ],
                dtype=np.int8,
            ).tobytes()
        )

    return digest.hexdigest()


# =============================================================================
# Evidence verification
# =============================================================================

def verify_upstream_evidence():
    failures = []

    if not MODEL_V1_MANIFEST.exists():
        failures.append(
            f"Missing Model v1 manifest: {MODEL_V1_MANIFEST}"
        )

    if not MODEL_V1_CHECKPOINT.exists():
        failures.append(
            f"Missing Model v1 checkpoint: {MODEL_V1_CHECKPOINT}"
        )

    if not PHASE_5C2_SOURCE.exists():
        failures.append(
            f"Missing Phase 5C.2 source: {PHASE_5C2_SOURCE}"
        )

    if failures:
        fail(
            "\n".join(
                failures
            )
        )

    model_manifest = load_json(
        MODEL_V1_MANIFEST
    )

    if (
        model_manifest.get(
            "freeze_status"
        )
        != "FROZEN"
    ):
        fail(
            "Frozen Transformer Model v1 manifest does not report FROZEN."
        )

    cal_dev_audit_path, cal_dev_audit = latest_matching_json(
        CAL_DEV_AUDIT_ROOT,
        "cal_dev_audit_*/CAL_DEV_AUDIT_SUMMARY.json",
        lambda data: (
            data.get(
                "final_audit_status"
            )
            == "PASS"
            and int(
                data.get(
                    "observed_total_samples",
                    -1,
                )
            )
            == 157
            and data.get(
                "cal_holdout_accessed"
            )
            is False
        ),
    )

    if cal_dev_audit_path is None:
        fail(
            "No valid PASS Phase 5B.4 CAL-DEV audit found."
        )

    tradeoff_path, tradeoff = latest_matching_json(
        TRADEOFF_AUDIT_ROOT,
        "tradeoff_audit_*/PHASE_5C1B_TRADEOFF_AUDIT.json",
        lambda data: (
            data.get(
                "decision"
            )
            == "DO_NOT_FREEZE_THRESHOLD_ONLY_RULE"
            and data.get(
                "cal_holdout_accessed"
            )
            is False
            and data.get(
                "rules_frozen"
            )
            is False
        ),
    )

    if tradeoff_path is None:
        fail(
            "No valid Phase 5C.1b threshold-only rejection audit found."
        )

    phase5c2_summary_path, phase5c2_summary = latest_matching_json(
        GATE_COMPARISON_ROOT,
        "gate_comparison_*/PHASE_5C2_GATE_COMPARISON_SUMMARY.json",
        lambda data: (
            data.get(
                "cal_holdout_accessed"
            )
            is False
            and data.get(
                "rules_frozen"
            )
            is False
            and int(
                data.get(
                    "candidates_meeting_all_diagnostic_targets",
                    0,
                )
            )
            > 0
        ),
    )

    if phase5c2_summary_path is None:
        fail(
            "No feasible Phase 5C.2 comparison summary found."
        )

    comparison_dir = (
        phase5c2_summary_path.parent
    )

    provisional_path = (
        comparison_dir
        / "PROVISIONAL_SECOND_STAGE_GATE.json"
    )

    if not provisional_path.exists():
        fail(
            f"Missing provisional Phase 5C.2 gate:\n{provisional_path}"
        )

    provisional = load_json(
        provisional_path
    )

    candidate = provisional.get(
        "candidate",
        {},
    )

    if (
        provisional.get(
            "status"
        )
        != "PROVISIONAL_FEASIBLE_NOT_FROZEN"
    ):
        fail(
            "Phase 5C.2 provisional gate is not marked feasible."
        )

    if (
        candidate.get(
            "meets_all_diagnostic_targets"
        )
        is not True
    ):
        fail(
            "Phase 5C.2 selected candidate does not meet all diagnostic targets."
        )

    for key, expected in EXPECTED_SELECTED_GATE.items():
        actual = candidate.get(
            key
        )

        if isinstance(
            expected,
            float,
        ):
            if (
                actual is None
                or abs(
                    float(
                        actual
                    )
                    - expected
                )
                > 1e-12
            ):
                fail(
                    f"Selected candidate mismatch for {key}: "
                    f"expected {expected}, got {actual}"
                )

        else:
            if actual != expected:
                fail(
                    f"Selected candidate mismatch for {key}: "
                    f"expected {expected}, got {actual}"
                )

    required_candidate_metrics = {
        "sign_sample_success":
            0.89,

        "worst_sign_sample_success":
            0.60,

        "wrong_sign_sample_emission":
            0.13,

        "idle_rejection":
            1.00,

        "unknown_rejection":
            0.92,
    }

    # Tolerance prevents freezing if a different candidate happens to occupy
    # the same parameter tuple in a changed source/evidence package.
    for key, expected in required_candidate_metrics.items():
        actual = float(
            candidate.get(
                key,
                -1.0,
            )
        )

        if abs(
            actual
            - expected
        ) > 1e-9:
            fail(
                f"Selected candidate metric mismatch for {key}: "
                f"expected {expected}, got {actual}"
            )

    return {
        "model_v1_manifest_path":
            MODEL_V1_MANIFEST,

        "model_v1_manifest":
            model_manifest,

        "cal_dev_audit_path":
            cal_dev_audit_path,

        "cal_dev_audit":
            cal_dev_audit,

        "tradeoff_path":
            tradeoff_path,

        "tradeoff":
            tradeoff,

        "phase5c2_summary_path":
            phase5c2_summary_path,

        "phase5c2_summary":
            phase5c2_summary,

        "phase5c2_comparison_dir":
            comparison_dir,

        "provisional_path":
            provisional_path,

        "provisional":
            provisional,

        "candidate":
            candidate,
    }


# =============================================================================
# Pose-loss candidate verification
# =============================================================================

def verify_pose_loss_choice(
    comparison_evidence,
):
    # Phase 5C.1 produced the pose-loss candidate table.
    # Search the rule-search roots through the path stored in 5C.1b.
    source_rule_search = Path(
        comparison_evidence[
            "tradeoff"
        ][
            "source_rule_search"
        ]
    )

    pose_csv = (
        source_rule_search
        / "pose_loss_candidate_analysis.csv"
    )

    if not pose_csv.exists():
        fail(
            "Pose-loss candidate analysis is missing:\n"
            f"{pose_csv}"
        )

    import pandas as pd

    frame = pd.read_csv(
        pose_csv
    )

    row = frame[
        pd.to_numeric(
            frame[
                "pose_loss_frames"
            ],
            errors="coerce",
        )
        == POSE_LOSS_RESET_FRAMES
    ]

    if len(
        row
    ) != 1:
        fail(
            f"Expected exactly one pose-loss row for "
            f"{POSE_LOSS_RESET_FRAMES} frames."
        )

    row = row.iloc[
        0
    ]

    detected = int(
        row[
            "no_person_samples_detected"
        ]
    )

    total = int(
        row[
            "no_person_samples_total"
        ]
    )

    if (
        detected
        != 12
        or total
        != 12
    ):
        fail(
            f"Pose-loss reset choice does not detect all 12/12 "
            f"no-person CAL-DEV samples: {detected}/{total}"
        )

    return (
        pose_csv,
        {
            "pose_loss_frames":
                POSE_LOSS_RESET_FRAMES,

            "no_person_samples_detected":
                detected,

            "no_person_samples_total":
                total,

            "mean_detection_seconds":
                float(
                    row[
                        "mean_detection_seconds"
                    ]
                ),

            "max_detection_seconds":
                float(
                    row[
                        "max_detection_seconds"
                    ]
                ),
        },
    )


# =============================================================================
# Freeze
# =============================================================================

def main():
    print("=" * 100)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 5C.3 — FREEZE SERVING POLICY v1")
    print("=" * 100)
    print()

    if UNLOCK_MANIFEST.exists():
        fail(
            "A frozen serving-rule unlock manifest already exists.\n"
            "Refusing to overwrite an existing frozen policy:\n"
            f"{UNLOCK_MANIFEST}"
        )

    if FROZEN_POLICY_DIR.exists():
        fail(
            "Frozen serving-policy directory already exists.\n"
            "Refusing to overwrite:\n"
            f"{FROZEN_POLICY_DIR}"
        )

    evidence = verify_upstream_evidence()

    pose_csv, pose_choice = verify_pose_loss_choice(
        evidence
    )

    print(
        f"Verified Model v1             : FROZEN"
    )

    print(
        f"Verified CAL-DEV audit        : PASS 157/157"
    )

    print(
        f"Threshold-only family         : REJECTED"
    )

    print(
        f"Phase 5C.2 feasible candidates: "
        f"{evidence['phase5c2_summary']['candidates_meeting_all_diagnostic_targets']}"
    )

    print(
        f"Selected gate                 : {EXPECTED_SELECTED_GATE['model']}"
    )

    print(
        f"Gate probability threshold    : "
        f"{EXPECTED_SELECTED_GATE['gate_probability_threshold']}"
    )

    print(
        f"Temporal window / persistence : "
        f"{EXPECTED_SELECTED_GATE['stability_window']} / "
        f"{EXPECTED_SELECTED_GATE['stability_ratio']:.2f}"
    )

    print(
        f"Pose reset                    : "
        f"{POSE_LOSS_RESET_FRAMES} missing frames"
    )

    print()
    print(
        "Rebuilding exact Phase 5C.2 CAL-DEV gate training matrix..."
    )

    phase5c2 = import_module_from_path(
        "ssl_phase_5c2_freeze_source",
        PHASE_5C2_SOURCE,
    )

    # Sanity-check source-level constants.
    if (
        getattr(
            phase5c2,
            "RANDOM_STATE",
            None,
        )
        != 42
    ):
        fail(
            "Phase 5C.2 RANDOM_STATE contract changed."
        )

    data, sample_records = (
        phase5c2.build_dataset()
    )

    if len(
        data
    ) != 2467:
        fail(
            f"Gate training row count changed: {len(data)} != 2467"
        )

    if int(
        data[
            "safe_accept_target"
        ].sum()
    ) != 907:
        fail(
            "Safe-accept row count changed from frozen Phase 5C.2 evidence."
        )

    if (
        int(
            (
                1
                - data[
                    "safe_accept_target"
                ]
            ).sum()
        )
        != 1560
    ):
        fail(
            "Reject row count changed from frozen Phase 5C.2 evidence."
        )

    if (
        data[
            "sample_uid"
        ].nunique()
        != 145
    ):
        fail(
            "Prediction-bearing complete-sample count changed."
        )

    model_specs = (
        phase5c2.build_model_specs()
    )

    if (
        EXPECTED_SELECTED_GATE[
            "model"
        ]
        not in model_specs
    ):
        fail(
            "Selected gate model is missing from Phase 5C.2 source."
        )

    selected_spec = model_specs[
        EXPECTED_SELECTED_GATE[
            "model"
        ]
    ]

    feature_names = list(
        selected_spec[
            "features"
        ]
    )

    # Diagnostic-only gate must not contain raw-class one-hot features.
    if any(
        feature.startswith(
            "raw_class__"
        )
        for feature in feature_names
    ):
        fail(
            "Selected rf_diag feature contract unexpectedly contains class identity."
        )

    X = data[
        feature_names
    ].to_numpy(
        dtype=np.float64
    )

    y = data[
        "safe_accept_target"
    ].to_numpy(
        dtype=np.int64
    )

    training_matrix_sha = (
        canonical_training_matrix_sha256(
            data,
            feature_names,
        )
    )

    # Fit ONCE on the entire CAL-DEV development matrix, after family/policy
    # selection was completed through grouped OOF evidence.
    from sklearn.base import clone

    frozen_gate = clone(
        selected_spec[
            "model"
        ]
    )

    frozen_gate.fit(
        X,
        y,
    )

    # -------------------------------------------------------------------------
    # Write into a temporary directory first
    # -------------------------------------------------------------------------
    temp_dir = (
        FREEZE_ROOT
        / "serving_policy_v1__FREEZING"
    )

    if temp_dir.exists():
        shutil.rmtree(
            temp_dir
        )

    temp_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    source_dir = (
        temp_dir
        / "source"
    )

    evidence_dir = (
        temp_dir
        / "selection_evidence"
    )

    source_dir.mkdir()
    evidence_dir.mkdir()

    gate_path = (
        temp_dir
        / "second_stage_gate_rf_diag.joblib"
    )

    feature_contract_path = (
        temp_dir
        / "GATE_FEATURE_CONTRACT.json"
    )

    serving_contract_path = (
        temp_dir
        / "SERVING_POLICY_V1.json"
    )

    provenance_path = (
        temp_dir
        / "TRAINING_PROVENANCE.json"
    )

    verification_path = (
        temp_dir
        / "FREEZE_VERIFICATION.json"
    )

    joblib.dump(
        frozen_gate,
        gate_path,
        compress=3,
    )

    # Round-trip verification.
    loaded_gate = joblib.load(
        gate_path
    )

    original_probability = (
        frozen_gate.predict_proba(
            X
        )[
            :,
            1,
        ]
    )

    loaded_probability = (
        loaded_gate.predict_proba(
            X
        )[
            :,
            1,
        ]
    )

    max_probability_difference = float(
        np.max(
            np.abs(
                original_probability
                - loaded_probability
            )
        )
    )

    if (
        max_probability_difference
        > 1e-12
    ):
        fail(
            "Serialized gate round-trip changed predictions: "
            f"max difference={max_probability_difference}"
        )

    probability_sha = sha256_bytes(
        np.asarray(
            loaded_probability,
            dtype=np.float64,
        ).tobytes(
            order="C"
        )
    )

    feature_contract = {
        "policy_id":
            SERVING_POLICY_ID,

        "gate_model":
            "RandomForestClassifier",

        "gate_family":
            "rf_diag",

        "class_identity_features":
            False,

        "feature_count":
            len(
                feature_names
            ),

        "feature_order":
            feature_names,

        "feature_semantics": {
            "base_probability_features":
                (
                    "Current frozen Transformer top-1/top-2/top-3 "
                    "probabilities, margins and 4-bin probability entropy."
                ),

            "motion_features":
                (
                    "Frozen rolling MediaPipe/body-centred diagnostic "
                    "motion and hand-coverage measures."
                ),

            "temporal_features":
                (
                    "Causal recent raw-label persistence, label-switch rate, "
                    "same-label run length, and recent confidence/margin/motion "
                    "statistics. No future prediction row is used."
                ),
        },

        "row_target_used_for_training": {
            "1_ACCEPT":
                (
                    "CAL-DEV scenario is a known sign AND frozen Transformer "
                    "raw top-1 equals the labelled sign."
                ),

            "0_REJECT":
                (
                    "wrong raw Transformer class OR idle OR unknown gesture."
                ),
        },
    }

    write_json(
        feature_contract_path,
        feature_contract,
    )

    serving_contract = {
        "policy_id":
            SERVING_POLICY_ID,

        "status":
            "FROZEN",

        "created_utc":
            utc_now(),

        "frozen_model_v1_unchanged":
            True,

        "gate": {
            "artifact":
                gate_path.name,

            "family":
                "RandomForestClassifier",

            "phase_5c2_name":
                "rf_diag",

            "diagnostic_only":
                True,

            "class_aware":
                False,

            "probability_threshold":
                0.65,

            "model_parameters":
                frozen_gate.get_params(
                    deep=False
                ),

            "accept_semantics":
                (
                    "Gate probability >= 0.65 makes the CURRENT raw "
                    "Transformer label eligible for temporal confirmation."
                ),

            "reject_visible_state":
                "NO_SIGN",
        },

        "temporal_confirmation": {
            "window_predictions":
                3,

            "required_persistence_ratio":
                0.60,

            "effective_minimum_matching_labels":
                2,

            "current_raw_label_must_equal_window_majority":
                True,

            "history_reset_when_gate_rejects":
                True,

            "insufficient_history_visible_state":
                "UNCERTAIN",

            "insufficient_persistence_visible_state":
                "UNCERTAIN",
        },

        "pose_and_buffer": {
            "current_pose_absent_visible_state":
                POSE_MISSING_VISIBLE_STATE,

            "pose_loss_reset_frames":
                POSE_LOSS_RESET_FRAMES,

            "after_pose_loss_reset":
                [
                    "clear 64-frame feature buffer",
                    "clear serving-gate temporal history",
                    "clear previous displayed sign",
                ],

            "buffer_not_full_visible_state":
                "NO_SIGN",

            "model_warmup_required_before_user_recognition":
                True,
        },

        "visible_state_machine": {
            "NO_SIGN": [
                "current pose is absent",
                "rolling 64-frame buffer is not ready",
                "gate probability is below 0.65",
            ],

            "UNCERTAIN": [
                "gate passes but fewer than 3 accepted predictions exist",
                "gate passes but 3-prediction label persistence is insufficient",
            ],

            "SIGN": (
                "gate passes AND at least 2 of the last 3 accepted raw labels "
                "agree AND the current raw label equals that majority label"
            ),
        },

        "known_limitation":
            (
                "The serving gate cannot relabel a wrong frozen Transformer "
                "prediction. It can only accept or suppress that raw class."
            ),
    }

    write_json(
        serving_contract_path,
        serving_contract,
    )

    provenance = {
        "policy_id":
            SERVING_POLICY_ID,

        "training_data":
            "CAL-DEV Protocol v1 only",

        "cal_dev_total_samples":
            157,

        "prediction_bearing_samples":
            145,

        "gate_training_rows":
            len(
                data
            ),

        "safe_accept_rows":
            int(
                y.sum()
            ),

        "reject_rows":
            int(
                len(
                    y
                )
                - y.sum()
            ),

        "training_matrix_sha256":
            training_matrix_sha,

        "training_probability_sha256":
            probability_sha,

        "phase_5c2_source_sha256":
            sha256_file(
                PHASE_5C2_SOURCE
            ),

        "model_v1_checkpoint_sha256":
            sha256_file(
                MODEL_V1_CHECKPOINT
            ),

        "selection_metrics_from_grouped_oof_cal_dev": {
            key:
                evidence[
                    "candidate"
                ][
                    key
                ]
            for key in [
                "sign_sample_success",
                "macro_sign_sample_success",
                "worst_sign_sample_success",
                "wrong_sign_sample_emission",
                "idle_rejection",
                "unknown_rejection",
                "emitted_sign_precision",
            ]
            if key
            in evidence[
                "candidate"
            ]
        },

        "pose_loss_choice":
            pose_choice,

        "dataset_v1_test_read":
            False,

        "cal_holdout_accessed":
            False,

        "model_v1_modified":
            False,
    }

    write_json(
        provenance_path,
        provenance,
    )

    # Copy the exact code/evidence used for the decision.
    shutil.copy2(
        PHASE_5C2_SOURCE,
        source_dir
        / PHASE_5C2_SOURCE.name,
    )

    shutil.copy2(
        SCRIPT_PATH,
        source_dir
        / SCRIPT_PATH.name,
    )

    evidence_files_to_copy = [
        evidence[
            "cal_dev_audit_path"
        ],

        evidence[
            "tradeoff_path"
        ],

        evidence[
            "phase5c2_summary_path"
        ],

        evidence[
            "provisional_path"
        ],

        pose_csv,
    ]

    for path in evidence_files_to_copy:
        shutil.copy2(
            path,
            evidence_dir
            / path.name,
        )

    artifact_paths = [
        gate_path,
        feature_contract_path,
        serving_contract_path,
        provenance_path,
        source_dir
        / PHASE_5C2_SOURCE.name,
        source_dir
        / SCRIPT_PATH.name,
    ]

    artifact_hashes = {
        str(
            path.relative_to(
                temp_dir
            )
        ):
            sha256_file(
                path
            )
        for path in artifact_paths
    }

    verification = {
        "phase":
            "Phase 5C.3 Serving Policy v1 Freeze",

        "generated_utc":
            utc_now(),

        "status":
            "PASS",

        "checks": {
            "model_v1_frozen":
                True,

            "cal_dev_audit_pass_157_of_157":
                True,

            "threshold_only_family_rejected":
                True,

            "phase_5c2_has_feasible_candidate":
                True,

            "selected_candidate_exact_match":
                True,

            "selected_gate_diagnostic_only":
                True,

            "selected_candidate_meets_review_targets":
                True,

            "cal_holdout_not_read":
                True,

            "dataset_v1_test_not_read":
                True,

            "model_v1_not_modified":
                True,

            "gate_serialization_roundtrip":
                True,

            "pose_loss_8_frames_detects_all_12_no_person_dev_samples":
                True,
        },

        "serialized_gate_max_probability_difference":
            max_probability_difference,

        "artifact_sha256":
            artifact_hashes,

        "software": {
            "python":
                sys.version,

            "platform":
                platform.platform(),

            "numpy":
                np.__version__,

            "scikit_learn":
                sklearn.__version__,

            "joblib":
                joblib.__version__,
        },
    }

    write_json(
        verification_path,
        verification,
    )

    artifact_hashes[
        verification_path.name
    ] = sha256_file(
        verification_path
    )

    # -------------------------------------------------------------------------
    # Atomic-ish finalization: rename temp directory only after PASS
    # -------------------------------------------------------------------------
    temp_dir.rename(
        FROZEN_POLICY_DIR
    )

    final_gate_path = (
        FROZEN_POLICY_DIR
        / gate_path.name
    )

    final_feature_contract_path = (
        FROZEN_POLICY_DIR
        / feature_contract_path.name
    )

    final_serving_contract_path = (
        FROZEN_POLICY_DIR
        / serving_contract_path.name
    )

    final_provenance_path = (
        FROZEN_POLICY_DIR
        / provenance_path.name
    )

    final_verification_path = (
        FROZEN_POLICY_DIR
        / verification_path.name
    )

    # Recheck hashes after directory finalization.
    final_hashes = {
        "gate_artifact_sha256":
            sha256_file(
                final_gate_path
            ),

        "feature_contract_sha256":
            sha256_file(
                final_feature_contract_path
            ),

        "serving_policy_contract_sha256":
            sha256_file(
                final_serving_contract_path
            ),

        "training_provenance_sha256":
            sha256_file(
                final_provenance_path
            ),

        "freeze_verification_sha256":
            sha256_file(
                final_verification_path
            ),

        "model_v1_checkpoint_sha256":
            sha256_file(
                MODEL_V1_CHECKPOINT
            ),
    }

    unlock_manifest = {
        "manifest_type":
            "FROZEN_SERVING_RULES_V1",

        "policy_id":
            SERVING_POLICY_ID,

        "freeze_status":
            "FROZEN",

        "created_utc":
            utc_now(),

        "frozen_policy_directory":
            str(
                FROZEN_POLICY_DIR
            ),

        "gate_artifact":
            str(
                final_gate_path
            ),

        "feature_contract":
            str(
                final_feature_contract_path
            ),

        "serving_policy_contract":
            str(
                final_serving_contract_path
            ),

        "training_provenance":
            str(
                final_provenance_path
            ),

        "freeze_verification":
            str(
                final_verification_path
            ),

        "selected_policy": {
            "gate_model":
                "rf_diag",

            "gate_probability_threshold":
                0.65,

            "stability_window":
                3,

            "stability_ratio":
                0.60,

            "pose_loss_reset_frames":
                8,
        },

        "development_evidence": {
            "cal_dev_samples":
                157,

            "sign_sample_success":
                0.89,

            "worst_sign_sample_success":
                0.60,

            "wrong_sign_sample_emission":
                0.13,

            "idle_rejection":
                1.00,

            "unknown_rejection":
                0.92,

            "evidence_type":
                "grouped out-of-fold CAL-DEV development evidence",
        },

        "integrity_sha256":
            final_hashes,

        "safety_and_evaluation_contract": {
            "dataset_v1_test_read_during_freeze":
                False,

            "cal_holdout_read_during_freeze":
                False,

            "model_v1_modified":
                False,

            "cal_holdout_now_unlocked_for_collection_and_one_final_evaluation":
                True,

            "no_serving_rule_changes_allowed_after_cal_holdout_inspection":
                True,
        },

        "next_stage":
            (
                "Collect CAL-HOLDOUT Protocol v1 exactly as predeclared "
                "(60 sign + 10 idle + 15 unknown + 8 no-person = 93 samples), "
                "audit it independently, then evaluate this frozen serving "
                "policy once without changing any rule."
            ),
    }

    # The unlock file is written LAST.
    write_json(
        UNLOCK_MANIFEST,
        unlock_manifest,
    )

    print()
    print("=" * 100)
    print("PHASE 5C.3 SERVING POLICY FREEZE COMPLETE")
    print("=" * 100)
    print(
        "Freeze verification                : PASS"
    )
    print(
        "Serving policy                      : FROZEN"
    )
    print(
        "Second-stage gate                   : Random Forest diagnostic-only"
    )
    print(
        "Gate probability threshold          : 0.65"
    )
    print(
        "Temporal confirmation               : 2 of last 3 accepted labels"
    )
    print(
        "Pose-loss buffer reset              : 8 consecutive missing frames"
    )
    print(
        f"Gate features                        : {len(feature_names)}"
    )
    print(
        f"Gate training rows                   : {len(data)}"
    )
    print(
        f"Serialized prediction max difference : {max_probability_difference:.3e}"
    )
    print()
    print(
        "Dataset v1 TEST                     : NOT READ"
    )
    print(
        "CAL-HOLDOUT                         : NOT READ DURING FREEZE"
    )
    print(
        "Model v1 modified                   : NO"
    )
    print()
    print(
        f"Frozen policy directory:\n{FROZEN_POLICY_DIR}"
    )
    print()
    print(
        f"CAL-HOLDOUT unlock manifest:\n{UNLOCK_MANIFEST}"
    )
    print()
    print("NEXT:")
    print(
        "CAL-HOLDOUT is now unlocked. Collect the predeclared 93 holdout "
        "samples with the formal collector. Do not alter this frozen policy "
        "after viewing any holdout result."
    )


if __name__ == "__main__":
    main()
