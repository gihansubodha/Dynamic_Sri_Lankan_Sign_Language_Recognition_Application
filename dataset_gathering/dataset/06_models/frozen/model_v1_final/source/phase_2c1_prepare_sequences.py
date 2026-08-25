from pathlib import Path
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone

import numpy as np


# =============================================================================
# Sinhala Sign Language App
# PHASE 2C.1 - BODY-CENTRED TEMPORAL SEQUENCE PREPARATION
# =============================================================================
#
# Purpose
# -------
# Convert audited raw MediaPipe landmark sequences into fixed-length,
# body-centred sequences for dynamic sign-language modelling.
#
# Design decisions
# ----------------
# 1. TARGET_FRAMES = 64
#    TRAIN and VALIDATION landmark audits both observed a minimum of 64 frames.
#    Therefore these two development splits require NO temporal padding.
#    Longer clips are uniformly sampled down to 64 frames.
#
# 2. Preserve body-relative sign meaning
#    Coordinates are centred on the midpoint of the left/right shoulders and
#    scaled by shoulder width. This keeps hand position relative to the torso,
#    which is important for signs such as "I".
#
# 3. Do NOT normalize each hand independently
#    Independent wrist/hand centring could destroy hand-to-body position cues.
#
# 4. Missing hand landmarks remain zero
#    Presence masks are saved separately. Missing hands are not interpolated
#    in this phase.
#
# 5. Presence masks are NOT concatenated into model features here
#    This reduces the risk of the classifier directly learning class-specific
#    MediaPipe dropout as a shortcut. Masks remain available for diagnostics
#    and future controlled experiments.
#
# 6. TEST is intentionally unavailable during development.
#
# Output
# ------
# One compressed NPZ per source video containing:
#   features        [64, 258] float32
#   masks           [64, 3]   uint8
#   temporal_mask   [64]      uint8
#   source_indices  [64]      int32
#   label
#   normalization metadata
#
# Raw videos and Phase 2B landmark NPZ files are read-only.
# =============================================================================


SCRIPT_PATH = Path(__file__).resolve()
ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]

DATASET_DIR = (
    CODES_DIR
    / "dataset_gathering"
    / "dataset"
)

TARGET_FRAMES = 64

EXPECTED_CLASSES = 20
EXPECTED_PER_CLASS = {
    "train": 30,
    "validation": 10,
}

POSE_LANDMARKS = 33
HAND_LANDMARKS = 21

POSE_VALUES = 4
HAND_VALUES = 3

POSE_FEATURES = (
    POSE_LANDMARKS
    * POSE_VALUES
)  # 132

LEFT_HAND_START = POSE_FEATURES
LEFT_HAND_END = (
    LEFT_HAND_START
    + HAND_LANDMARKS
    * HAND_VALUES
)  # 195

RIGHT_HAND_START = LEFT_HAND_END
RIGHT_HAND_END = (
    RIGHT_HAND_START
    + HAND_LANDMARKS
    * HAND_VALUES
)  # 258

TOTAL_FEATURES = RIGHT_HAND_END

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12

MIN_SHOULDER_SCALE = 1e-6


def utc_now_iso():
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
    chunk_size=1024 * 1024,
):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            chunk = file.read(
                chunk_size
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def list_landmark_files(
    landmark_root: Path,
):
    items = []

    for sign_dir in sorted(
        path
        for path in landmark_root.iterdir()
        if path.is_dir()
    ):
        for path in sorted(
            sign_dir.glob("*.npz")
        ):
            items.append(
                (
                    sign_dir.name,
                    path,
                )
            )

    return items


def select_one_per_sign(items):
    selected = []
    seen = set()

    for sign, path in items:
        if sign in seen:
            continue

        selected.append(
            (
                sign,
                path,
            )
        )
        seen.add(sign)

    return selected


def temporal_indices(
    frame_count: int,
    target_frames: int,
):
    """
    Uniform deterministic temporal sampling.

    For the audited TRAIN/VALIDATION data, frame_count >= 64.
    A future-proof padding path is included for shorter sequences,
    but should not be exercised by current development splits.
    """

    if frame_count <= 0:
        raise RuntimeError(
            "Frame count must be positive"
        )

    if frame_count == target_frames:
        indices = np.arange(
            frame_count,
            dtype=np.int32,
        )

        temporal_mask = np.ones(
            target_frames,
            dtype=np.uint8,
        )

        return (
            indices,
            temporal_mask,
            "exact",
        )

    if frame_count > target_frames:
        indices = np.rint(
            np.linspace(
                0,
                frame_count - 1,
                target_frames,
            )
        ).astype(
            np.int32
        )

        if len(
            np.unique(indices)
        ) != target_frames:
            raise RuntimeError(
                "Uniform downsampling "
                "created duplicate indices"
            )

        temporal_mask = np.ones(
            target_frames,
            dtype=np.uint8,
        )

        return (
            indices,
            temporal_mask,
            "uniform_downsample",
        )

    # Future-proof fallback only.
    real_indices = np.arange(
        frame_count,
        dtype=np.int32,
    )

    pad_count = (
        target_frames
        - frame_count
    )

    padded_indices = np.concatenate(
        [
            real_indices,
            np.full(
                pad_count,
                frame_count - 1,
                dtype=np.int32,
            ),
        ]
    )

    temporal_mask = np.concatenate(
        [
            np.ones(
                frame_count,
                dtype=np.uint8,
            ),
            np.zeros(
                pad_count,
                dtype=np.uint8,
            ),
        ]
    )

    return (
        padded_indices,
        temporal_mask,
        "repeat_last_padding",
    )


def reshape_features(
    frame_features,
):
    pose = (
        frame_features[
            :POSE_FEATURES
        ]
        .reshape(
            POSE_LANDMARKS,
            POSE_VALUES,
        )
        .copy()
    )

    left = (
        frame_features[
            LEFT_HAND_START:
            LEFT_HAND_END
        ]
        .reshape(
            HAND_LANDMARKS,
            HAND_VALUES,
        )
        .copy()
    )

    right = (
        frame_features[
            RIGHT_HAND_START:
            RIGHT_HAND_END
        ]
        .reshape(
            HAND_LANDMARKS,
            HAND_VALUES,
        )
        .copy()
    )

    return (
        pose,
        left,
        right,
    )


def normalize_frame(
    frame_features,
    frame_mask,
):
    """
    Body-centre x/y/z around shoulder midpoint and divide by 2D shoulder width.

    Pose visibility is preserved unchanged.

    Missing hands remain exactly zero.
    """

    (
        pose,
        left,
        right,
    ) = reshape_features(
        frame_features
    )

    pose_present = bool(
        frame_mask[0]
    )

    if not pose_present:
        raise RuntimeError(
            "Pose is missing; cannot "
            "body-normalize frame"
        )

    left_shoulder_xyz = pose[
        LEFT_SHOULDER,
        :3,
    ]

    right_shoulder_xyz = pose[
        RIGHT_SHOULDER,
        :3,
    ]

    center_xyz = (
        left_shoulder_xyz
        + right_shoulder_xyz
    ) / 2.0

    shoulder_dx = (
        left_shoulder_xyz[0]
        - right_shoulder_xyz[0]
    )

    shoulder_dy = (
        left_shoulder_xyz[1]
        - right_shoulder_xyz[1]
    )

    scale = float(
        np.sqrt(
            shoulder_dx ** 2
            + shoulder_dy ** 2
        )
    )

    if (
        not np.isfinite(scale)
        or scale
        < MIN_SHOULDER_SCALE
    ):
        raise RuntimeError(
            "Invalid shoulder-width scale"
        )

    pose[
        :,
        :3,
    ] = (
        pose[
            :,
            :3,
        ]
        - center_xyz
    ) / scale

    if bool(
        frame_mask[1]
    ):
        left[
            :,
            :3,
        ] = (
            left[
                :,
                :3,
            ]
            - center_xyz
        ) / scale
    else:
        left[
            :,
            :3,
        ] = 0.0

    if bool(
        frame_mask[2]
    ):
        right[
            :,
            :3,
        ] = (
            right[
                :,
                :3,
            ]
            - center_xyz
        ) / scale
    else:
        right[
            :,
            :3,
        ] = 0.0

    normalized = np.concatenate(
        [
            pose.reshape(-1),
            left.reshape(-1),
            right.reshape(-1),
        ],
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    if (
        normalized.shape[0]
        != TOTAL_FEATURES
    ):
        raise RuntimeError(
            "Normalized feature width "
            "mismatch"
        )

    if not np.isfinite(
        normalized
    ).all():
        raise RuntimeError(
            "Normalized frame contains "
            "NaN or infinite values"
        )

    return (
        normalized,
        scale,
    )


def prepare_sequence(
    source_path: Path,
):
    with np.load(
        source_path,
        allow_pickle=False,
    ) as data:

        required = {
            "features",
            "masks",
            "timestamps_ms",
            "decoded_frames",
        }

        missing = sorted(
            required - set(
                data.files
            )
        )

        if missing:
            raise RuntimeError(
                "Missing source NPZ keys: "
                + ",".join(
                    missing
                )
            )

        features = (
            data["features"]
            .astype(
                np.float32,
                copy=True,
            )
        )

        masks = (
            data["masks"]
            .astype(
                np.uint8,
                copy=True,
            )
        )

        timestamps = (
            data["timestamps_ms"]
            .astype(
                np.int32,
                copy=True,
            )
        )

        decoded_frames = int(
            data["decoded_frames"]
        )

    if (
        features.ndim != 2
        or features.shape[1]
        != TOTAL_FEATURES
    ):
        raise RuntimeError(
            "Source features must have "
            f"shape [frames,{TOTAL_FEATURES}], "
            f"got {features.shape}"
        )

    if (
        masks.ndim != 2
        or masks.shape[1] != 3
    ):
        raise RuntimeError(
            "Source masks must have "
            f"shape [frames,3], "
            f"got {masks.shape}"
        )

    frame_count = int(
        features.shape[0]
    )

    if (
        masks.shape[0]
        != frame_count
        or timestamps.shape[0]
        != frame_count
        or decoded_frames
        != frame_count
    ):
        raise RuntimeError(
            "Source sequence frame-count "
            "metadata mismatch"
        )

    (
        indices,
        temporal_mask,
        sampling_mode,
    ) = temporal_indices(
        frame_count,
        TARGET_FRAMES,
    )

    sampled_features = features[
        indices
    ]

    sampled_masks = masks[
        indices
    ]

    sampled_timestamps = timestamps[
        indices
    ]

    normalized_frames = []
    shoulder_scales = []

    for frame_features, frame_mask in zip(
        sampled_features,
        sampled_masks,
    ):
        (
            normalized,
            scale,
        ) = normalize_frame(
            frame_features,
            frame_mask,
        )

        normalized_frames.append(
            normalized
        )

        shoulder_scales.append(
            scale
        )

    normalized_features = np.stack(
        normalized_frames,
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    shoulder_scales = np.asarray(
        shoulder_scales,
        dtype=np.float32,
    )

    if (
        normalized_features.shape
        != (
            TARGET_FRAMES,
            TOTAL_FEATURES,
        )
    ):
        raise RuntimeError(
            "Prepared sequence shape "
            "mismatch: "
            f"{normalized_features.shape}"
        )

    if (
        sampled_masks.shape
        != (
            TARGET_FRAMES,
            3,
        )
    ):
        raise RuntimeError(
            "Prepared mask shape mismatch"
        )

    if not np.isfinite(
        normalized_features
    ).all():
        raise RuntimeError(
            "Prepared sequence contains "
            "NaN or infinite values"
        )

    if not np.isin(
        sampled_masks,
        [0, 1],
    ).all():
        raise RuntimeError(
            "Prepared mask contains "
            "invalid values"
        )

    return {
        "features":
            normalized_features,

        "masks":
            sampled_masks,

        "temporal_mask":
            temporal_mask,

        "source_indices":
            indices,

        "source_timestamps_ms":
            sampled_timestamps,

        "shoulder_scales":
            shoulder_scales,

        "source_frame_count":
            frame_count,

        "sampling_mode":
            sampling_mode,
    }


def save_sequence(
    output_path: Path,
    label: str,
    source_relative: str,
    prepared,
):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,

        features=
            prepared["features"],

        masks=
            prepared["masks"],

        temporal_mask=
            prepared["temporal_mask"],

        source_indices=
            prepared["source_indices"],

        source_timestamps_ms=
            prepared[
                "source_timestamps_ms"
            ],

        shoulder_scales=
            prepared["shoulder_scales"],

        source_frame_count=
            np.int32(
                prepared[
                    "source_frame_count"
                ]
            ),

        target_frames=
            np.int32(
                TARGET_FRAMES
            ),

        label=
            np.array(
                label,
                dtype="<U64",
            ),

        normalization=
            np.array(
                (
                    "shoulder_midpoint_xyz_center;"
                    "2d_shoulder_width_scale;"
                    "pose_visibility_unchanged;"
                    "missing_hands_zero;"
                    "masks_saved_separately"
                ),
                dtype="<U256",
            ),

        temporal_sampling=
            np.array(
                prepared[
                    "sampling_mode"
                ],
                dtype="<U64",
            ),

        source_landmark_npz=
            np.array(
                source_relative,
                dtype="<U512",
            ),

        feature_version=
            np.array(
                "ssl_v1_body_centered_64x258",
                dtype="<U64",
            ),
    )


def validate_output(
    output_path: Path,
    expected_label: str,
):
    with np.load(
        output_path,
        allow_pickle=False,
    ) as data:

        required = {
            "features",
            "masks",
            "temporal_mask",
            "source_indices",
            "source_timestamps_ms",
            "shoulder_scales",
            "source_frame_count",
            "target_frames",
            "label",
            "normalization",
            "temporal_sampling",
            "source_landmark_npz",
            "feature_version",
        }

        missing = sorted(
            required
            - set(
                data.files
            )
        )

        if missing:
            raise RuntimeError(
                "Output NPZ missing keys: "
                + ",".join(
                    missing
                )
            )

        features = data[
            "features"
        ]

        masks = data[
            "masks"
        ]

        temporal_mask = data[
            "temporal_mask"
        ]

        source_indices = data[
            "source_indices"
        ]

        shoulder_scales = data[
            "shoulder_scales"
        ]

        label = str(
            data["label"]
        )

        if (
            features.shape
            != (
                TARGET_FRAMES,
                TOTAL_FEATURES,
            )
        ):
            raise RuntimeError(
                "Output feature shape invalid: "
                f"{features.shape}"
            )

        if (
            masks.shape
            != (
                TARGET_FRAMES,
                3,
            )
        ):
            raise RuntimeError(
                "Output mask shape invalid: "
                f"{masks.shape}"
            )

        if (
            temporal_mask.shape
            != (
                TARGET_FRAMES,
            )
        ):
            raise RuntimeError(
                "Output temporal-mask "
                "shape invalid"
            )

        if (
            source_indices.shape
            != (
                TARGET_FRAMES,
            )
        ):
            raise RuntimeError(
                "Output source-index "
                "shape invalid"
            )

        if (
            shoulder_scales.shape
            != (
                TARGET_FRAMES,
            )
        ):
            raise RuntimeError(
                "Output shoulder-scale "
                "shape invalid"
            )

        if label != expected_label:
            raise RuntimeError(
                "Output label mismatch: "
                f"{label} != "
                f"{expected_label}"
            )

        if not np.isfinite(
            features
        ).all():
            raise RuntimeError(
                "Output features contain "
                "NaN/Inf"
            )

        if not np.isfinite(
            shoulder_scales
        ).all():
            raise RuntimeError(
                "Output shoulder scales "
                "contain NaN/Inf"
            )

        if np.any(
            shoulder_scales
            <= MIN_SHOULDER_SCALE
        ):
            raise RuntimeError(
                "Output contains invalid "
                "shoulder scale"
            )

        if not np.isin(
            masks,
            [0, 1],
        ).all():
            raise RuntimeError(
                "Output masks invalid"
            )

        if not np.isin(
            temporal_mask,
            [0, 1],
        ).all():
            raise RuntimeError(
                "Output temporal mask invalid"
            )

        return {
            "validated":
                True,

            "feature_shape":
                (
                    f"{features.shape[0]}"
                    f"x{features.shape[1]}"
                ),

            "mask_shape":
                (
                    f"{masks.shape[0]}"
                    f"x{masks.shape[1]}"
                ),

            "valid_temporal_frames":
                int(
                    temporal_mask.sum()
                ),
        }


def write_csv(
    path: Path,
    rows,
    fieldnames,
):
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
    parser = argparse.ArgumentParser(
        description=(
            "Prepare 64-frame body-centred "
            "dynamic sign sequences from "
            "audited MediaPipe landmarks."
        )
    )

    parser.add_argument(
        "--split",
        choices=[
            "train",
            "validation",
        ],
        default="train",
        help=(
            "Development split to prepare. "
            "TEST is intentionally unavailable."
        ),
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Process one deterministic "
            "landmark file per sign into "
            "isolated smoke-test folders."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Overwrite existing sequence "
            "outputs. Default is to skip."
        ),
    )

    args = parser.parse_args()

    split = args.split

    landmark_root = (
        DATASET_DIR
        / "03_landmarks"
        / split
    )

    if not landmark_root.exists():
        raise SystemExit(
            "ERROR: landmark directory "
            "not found:\n"
            f"{landmark_root}"
        )

    all_items = list_landmark_files(
        landmark_root
    )

    if not all_items:
        raise SystemExit(
            "ERROR: no landmark NPZ "
            "files found:\n"
            f"{landmark_root}"
        )

    class_counts = {}

    for sign, _ in all_items:
        class_counts[sign] = (
            class_counts.get(
                sign,
                0,
            )
            + 1
        )

    if args.smoke_test:
        selected = select_one_per_sign(
            all_items
        )

        output_root = (
            DATASET_DIR
            / "04_sequences"
            / "smoke_test"
            / split
        )

        report_root = (
            DATASET_DIR
            / "02_processed"
            / "sequence_preparation"
            / "smoke_test"
            / split
        )
    else:
        selected = all_items

        output_root = (
            DATASET_DIR
            / "04_sequences"
            / split
        )

        report_root = (
            DATASET_DIR
            / "02_processed"
            / "sequence_preparation"
            / split
        )

    expected_per_class = (
        EXPECTED_PER_CLASS[
            split
        ]
    )

    wrong_counts = {
        sign: count
        for sign, count
        in class_counts.items()
        if count
        != expected_per_class
    }

    if (
        len(class_counts)
        != EXPECTED_CLASSES
    ):
        raise SystemExit(
            "ERROR: expected "
            f"{EXPECTED_CLASSES} classes, "
            f"found "
            f"{len(class_counts)}"
        )

    if wrong_counts:
        raise SystemExit(
            "ERROR: unexpected landmark "
            "file counts by class:\n"
            + json.dumps(
                wrong_counts,
                indent=2,
            )
        )

    if args.smoke_test:
        if (
            len(selected)
            != EXPECTED_CLASSES
        ):
            raise SystemExit(
                "ERROR: smoke test did not "
                "select exactly one file "
                "per class"
            )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    prefix = (
        f"{split}_sequence_smoke"
        if args.smoke_test
        else f"{split}_sequence"
    )

    manifest_path = (
        report_root
        / f"{prefix}_manifest_{stamp}.csv"
    )

    summary_path = (
        report_root
        / f"{prefix}_summary_{stamp}.json"
    )

    print("=" * 82)
    print("SINHALA SIGN LANGUAGE APP")
    print(
        "PHASE 2C.1 - "
        "BODY-CENTRED SEQUENCE PREPARATION"
    )
    print("=" * 82)
    print(
        f"Mode                  : "
        f"{'SMOKE TEST' if args.smoke_test else 'FULL'}"
    )
    print(
        f"Split                 : "
        f"{split.upper()}"
    )
    print(
        f"Landmark files        : "
        f"{len(all_items)}"
    )
    print(
        f"Selected              : "
        f"{len(selected)}"
    )
    print(
        f"Classes               : "
        f"{len(class_counts)}"
    )
    print(
        f"Target frames         : "
        f"{TARGET_FRAMES}"
    )
    print(
        f"Feature width         : "
        f"{TOTAL_FEATURES}"
    )
    print(
        "Normalization         : "
        "shoulder midpoint + shoulder width"
    )
    print(
        "Hand interpolation    : NONE"
    )
    print(
        "Masks in features     : NO "
        "(saved separately)"
    )
    print()
    print(
        "TEST is intentionally unavailable."
    )
    print()

    rows = []

    success_count = 0
    skipped_count = 0
    error_count = 0
    padded_count = 0
    downsampled_count = 0
    exact_count = 0

    source_frame_counts = []

    for number, (
        sign,
        source_path,
    ) in enumerate(
        selected,
        start=1,
    ):

        relative_source = (
            source_path
            .relative_to(
                DATASET_DIR
            )
            .as_posix()
        )

        output_path = (
            output_root
            / sign
            / source_path.name
        )

        print(
            f"[{number:03d}/"
            f"{len(selected):03d}] "
            f"{sign:<20} "
            f"{source_path.name}",
            end=" ",
            flush=True,
        )

        try:
            source_hash = sha256_file(
                source_path
            )

            if (
                output_path.exists()
                and not args.overwrite
            ):
                validation = validate_output(
                    output_path,
                    sign,
                )

                output_hash = sha256_file(
                    output_path
                )

                rows.append(
                    {
                        "split":
                            split,
                        "sign":
                            sign,
                        "source_npz":
                            relative_source,
                        "output_npz":
                            output_path
                            .relative_to(
                                DATASET_DIR
                            )
                            .as_posix(),
                        "source_sha256":
                            source_hash,
                        "output_sha256":
                            output_hash,
                        "status":
                            "SKIPPED_EXISTING",
                        "error":
                            "",
                        **validation,
                    }
                )

                skipped_count += 1

                print(
                    "SKIPPED "
                    "(validated existing)"
                )

                continue

            prepared = prepare_sequence(
                source_path
            )

            save_sequence(
                output_path,
                sign,
                relative_source,
                prepared,
            )

            validation = validate_output(
                output_path,
                sign,
            )

            output_hash = sha256_file(
                output_path
            )

            source_frames = int(
                prepared[
                    "source_frame_count"
                ]
            )

            source_frame_counts.append(
                source_frames
            )

            sampling_mode = prepared[
                "sampling_mode"
            ]

            if (
                sampling_mode
                == "uniform_downsample"
            ):
                downsampled_count += 1
            elif (
                sampling_mode
                == "repeat_last_padding"
            ):
                padded_count += 1
            elif (
                sampling_mode
                == "exact"
            ):
                exact_count += 1

            rows.append(
                {
                    "split":
                        split,
                    "sign":
                        sign,
                    "source_npz":
                        relative_source,
                    "output_npz":
                        output_path
                        .relative_to(
                            DATASET_DIR
                        )
                        .as_posix(),
                    "source_sha256":
                        source_hash,
                    "output_sha256":
                        output_hash,
                    "source_frames":
                        source_frames,
                    "target_frames":
                        TARGET_FRAMES,
                    "sampling_mode":
                        sampling_mode,
                    "status":
                        "PASS",
                    "error":
                        "",
                    **validation,
                }
            )

            success_count += 1

            print(
                "PASS | "
                f"{source_frames}"
                f"->{TARGET_FRAMES} | "
                f"{sampling_mode}"
            )

        except Exception as exc:
            error_count += 1

            rows.append(
                {
                    "split":
                        split,
                    "sign":
                        sign,
                    "source_npz":
                        relative_source,
                    "output_npz":
                        output_path
                        .relative_to(
                            DATASET_DIR
                        )
                        .as_posix(),
                    "status":
                        "ERROR",
                    "error":
                        (
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        ),
                    "validated":
                        False,
                }
            )

            print(
                "ERROR - "
                f"{type(exc).__name__}: "
                f"{exc}"
            )

    fieldnames = [
        "split",
        "sign",
        "source_npz",
        "output_npz",
        "source_sha256",
        "output_sha256",
        "source_frames",
        "target_frames",
        "sampling_mode",
        "validated",
        "feature_shape",
        "mask_shape",
        "valid_temporal_frames",
        "status",
        "error",
    ]

    write_csv(
        manifest_path,
        rows,
        fieldnames,
    )

    validated_count = sum(
        row.get("validated") is True
        for row in rows
    )

    if source_frame_counts:
        frame_stats = {
            "minimum":
                int(
                    min(
                        source_frame_counts
                    )
                ),
            "maximum":
                int(
                    max(
                        source_frame_counts
                    )
                ),
            "mean":
                round(
                    float(
                        np.mean(
                            source_frame_counts
                        )
                    ),
                    3,
                ),
            "median":
                float(
                    np.median(
                        source_frame_counts
                    )
                ),
        }
    else:
        frame_stats = {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
        }

    final_status = (
        "FAIL"
        if error_count > 0
        or validated_count
        != len(rows)
        else "PASS"
    )

    summary = {
        "phase":
            (
                "Phase 2C.1 "
                "Body-Centred Temporal "
                "Sequence Preparation"
            ),

        "generated_utc":
            utc_now_iso(),

        "run_mode":
            (
                "smoke_test"
                if args.smoke_test
                else "full"
            ),

        "split":
            split,

        "source_landmark_root":
            str(
                landmark_root
            ),

        "output_sequence_root":
            str(
                output_root
            ),

        "target_frames":
            TARGET_FRAMES,

        "feature_width":
            TOTAL_FEATURES,

        "normalization": {
            "center":
                (
                    "midpoint of MediaPipe "
                    "pose landmarks 11 and 12 "
                    "(left/right shoulder)"
                ),

            "scale":
                (
                    "2D Euclidean shoulder "
                    "width in normalized image "
                    "coordinates"
                ),

            "pose_xyz":
                (
                    "(xyz - shoulder midpoint xyz) "
                    "/ shoulder width"
                ),

            "pose_visibility":
                "unchanged",

            "hand_xyz":
                (
                    "(xyz - shoulder midpoint xyz) "
                    "/ shoulder width when hand "
                    "is detected"
                ),

            "missing_hand_xyz":
                "kept at zero",

            "presence_masks":
                (
                    "saved separately; not "
                    "concatenated to features"
                ),

            "hand_interpolation":
                "NONE",
        },

        "temporal_strategy": {
            "method":
                (
                    "deterministic uniform "
                    "frame-index sampling"
                ),

            "padding_for_current_split":
                (
                    "NONE expected because "
                    "audited TRAIN/VALIDATION "
                    "minimum is 64 frames"
                ),

            "future_short_sequence_fallback":
                (
                    "repeat final real frame "
                    "with temporal_mask=0"
                ),
        },

        "expected_classes":
            EXPECTED_CLASSES,

        "class_counts":
            dict(
                sorted(
                    class_counts.items()
                )
            ),

        "files_available":
            len(
                all_items
            ),

        "files_selected":
            len(
                selected
            ),

        "successful":
            success_count,

        "skipped_existing":
            skipped_count,

        "errors":
            error_count,

        "validated_outputs":
            validated_count,

        "sampling_counts": {
            "exact":
                exact_count,
            "uniform_downsample":
                downsampled_count,
            "repeat_last_padding":
                padded_count,
        },

        "source_frame_statistics":
            frame_stats,

        "final_status":
            final_status,

        "safeguards": [
            (
                "Raw videos are not read "
                "or modified."
            ),
            (
                "Phase 2B landmark files "
                "are read only."
            ),
            (
                "TEST is unavailable in "
                "this development script."
            ),
            (
                "Hand-to-body spatial "
                "relationships are preserved."
            ),
            (
                "Missing-hand masks remain "
                "available for diagnostics."
            ),
        ],
    }

    with summary_path.open(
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
    print("=" * 82)
    print("PHASE 2C.1 SUMMARY")
    print("=" * 82)
    print(
        f"Files seen              : "
        f"{len(rows)}"
    )
    print(
        f"Successful              : "
        f"{success_count}"
    )
    print(
        f"Skipped existing        : "
        f"{skipped_count}"
    )
    print(
        f"Errors                  : "
        f"{error_count}"
    )
    print(
        f"Validated outputs       : "
        f"{validated_count}/"
        f"{len(rows)}"
    )
    print(
        f"Exact 64-frame inputs   : "
        f"{exact_count}"
    )
    print(
        f"Uniform downsampled     : "
        f"{downsampled_count}"
    )
    print(
        f"Padded                  : "
        f"{padded_count}"
    )
    print()
    print(
        f"FINAL RESULT: "
        f"{final_status}"
    )
    print()
    print(
        f"Manifest CSV:\n"
        f"{manifest_path}"
    )
    print()
    print(
        f"Summary JSON:\n"
        f"{summary_path}"
    )
    print()
    print(
        "No raw videos or Phase 2B "
        "landmark files were modified."
    )


if __name__ == "__main__":
    main()
