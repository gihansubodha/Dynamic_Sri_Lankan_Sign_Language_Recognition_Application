from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "contracts" / "frozen_contract_baseline.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_frozen_model_policy_and_reference_sources_match_validated_a5_baseline():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    artifacts = baseline["artifacts"]

    assert artifacts, "Frozen baseline contains no artifacts."

    mismatches = []
    for relative_path, expected in artifacts.items():
        path = ROOT / relative_path
        if not path.exists():
            mismatches.append(f"MISSING: {relative_path}")
            continue

        observed = _sha256(path)
        if observed != expected["sha256"]:
            mismatches.append(
                f"CHANGED: {relative_path}\n"
                f"  expected {expected['sha256']}\n"
                f"  observed {observed}"
            )

    assert mismatches == [], "\n".join(mismatches)


def test_baseline_documents_the_frozen_serving_contract():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    contract = baseline["documented_contract"]

    assert contract == {
        "sequence_length": 64,
        "feature_size": 258,
        "class_count": 20,
        "gate_feature_count": 28,
        "gate_threshold": 0.65,
        "inference_stride": 4,
        "temporal_window": 3,
        "temporal_persistence": 0.60,
        "pose_loss_reset_frames": 8,
    }
