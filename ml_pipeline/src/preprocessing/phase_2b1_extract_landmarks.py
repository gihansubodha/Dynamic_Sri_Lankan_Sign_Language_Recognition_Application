from pathlib import Path
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone

import cv2
import mediapipe as mp
import numpy as np



# Sinhala Sign Language App
# PHASE 2B.1 - LANDMARK EXTRACTION + ISOLATED SMOKE TEST

#
# Purpose
# -------
# 1. Extract MediaPipe Holistic landmarks from every video in TRAIN
#    (and later VALIDATION using --split validation).
# 2. Preserve the full decoded temporal sequence. No frame resampling yet.
# 3. Store pose + left-hand + right-hand landmarks and presence masks.
# 4. Produce a manifest/QC report for auditing before sequence preparation.
#
# Important safeguards
# --------------------
# - Raw Dataset v1 is READ ONLY.
# - TEST is intentionally unavailable in this development-stage script.
# - A fresh HolisticLandmarker is created for every video because VIDEO mode
#   requires monotonically increasing timestamps for the lifetime of a
#   landmarker instance.
# - Missing landmarks are stored as zeros PLUS explicit masks. They are not
#   silently interpolated here.
# - Face landmarks are not saved in this first model representation because
#   they add a very large feature block and are not yet justified for this
#   20-sign isolated-sign baseline.
#
# Expected project placement
# --------------------------
# Save this script beside the Phase 2A.5 pilot script.
# The path logic matches the existing project structure.


SCRIPT_PATH = Path(__file__).resolve()

ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]

DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

MODEL_PATH = (
    ML_PIPELINE_DIR
    / "models"
    / "mediapipe"
    / "holistic_landmarker.task"
)

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
}

EXPECTED_CLASSES = 20
EXPECTED_PER_CLASS = {
    "train": 30,
    "validation": 10,
}

# Screening thresholds only. These are NOT recognition-performance thresholds.
MIN_POSE_PERCENT = 90.0
MIN_ACTIVE_HAND_COVERAGE = 70.0
MIN_LONGEST_HAND_STREAK = 8

POSE_LANDMARKS = 33
HAND_LANDMARKS = 21

POSE_VALUES_PER_LANDMARK = 4   # x, y, z, visibility
HAND_VALUES_PER_LANDMARK = 3   # x, y, z

POSE_FEATURES = POSE_LANDMARKS * POSE_VALUES_PER_LANDMARK   # 132
LEFT_HAND_FEATURES = HAND_LANDMARKS * HAND_VALUES_PER_LANDMARK  # 63
RIGHT_HAND_FEATURES = HAND_LANDMARKS * HAND_VALUES_PER_LANDMARK # 63
TOTAL_FEATURES = POSE_FEATURES + LEFT_HAND_FEATURES + RIGHT_HAND_FEATURES  # 258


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


def percentage(count, total):
    if total <= 0:
        return 0.0
    return round(count / total * 100.0, 2)


def longest_true_streak(values):
    longest = 0
    current = 0

    for value in values:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


def list_videos(split_dir: Path):
    videos = []

    for sign_dir in sorted(
        path for path in split_dir.iterdir()
        if path.is_dir()
    ):
        for path in sorted(sign_dir.rglob("*")):
            if (
                path.is_file()
                and path.suffix.lower() in VIDEO_EXTENSIONS
            ):
                videos.append((sign_dir.name, path))

    return videos


def select_one_video_per_sign(videos):
    """
    Deterministic smoke-test selection:
    choose the first sorted video encountered for each sign.
    """
    selected = []
    seen = set()

    for sign, path in videos:
        if sign in seen:
            continue

        selected.append((sign, path))
        seen.add(sign)

    return selected


def validate_npz_output(output_path: Path):
    """
    Re-open a generated NPZ and verify the key arrays/metadata
    before considering the extraction successful.
    """
    required_keys = {
        "features",
        "masks",
        "timestamps_ms",
        "fps",
        "width",
        "height",
        "reported_frames",
        "decoded_frames",
        "feature_version",
        "feature_order",
    }

    with np.load(output_path, allow_pickle=False) as data:
        keys = set(data.files)

        missing = sorted(required_keys - keys)
        if missing:
            raise RuntimeError(
                "NPZ validation failed; missing keys: "
                + ", ".join(missing)
            )

        features = data["features"]
        masks = data["masks"]
        timestamps = data["timestamps_ms"]

        decoded_frames = int(data["decoded_frames"])

        if features.ndim != 2:
            raise RuntimeError(
                f"NPZ features must be 2D, got {features.shape}"
            )

        if features.shape[1] != TOTAL_FEATURES:
            raise RuntimeError(
                "NPZ feature width mismatch: "
                f"{features.shape[1]} != {TOTAL_FEATURES}"
            )

        if masks.ndim != 2 or masks.shape[1] != 3:
            raise RuntimeError(
                f"NPZ masks must have shape [frames, 3], got {masks.shape}"
            )

        if timestamps.ndim != 1:
            raise RuntimeError(
                f"NPZ timestamps must be 1D, got {timestamps.shape}"
            )

        frame_count = features.shape[0]

        if masks.shape[0] != frame_count:
            raise RuntimeError(
                "NPZ mask frame count does not match features"
            )

        if timestamps.shape[0] != frame_count:
            raise RuntimeError(
                "NPZ timestamp count does not match features"
            )

        if decoded_frames != frame_count:
            raise RuntimeError(
                "NPZ decoded_frames metadata does not match "
                f"feature rows ({decoded_frames} != {frame_count})"
            )

        if frame_count <= 0:
            raise RuntimeError(
                "NPZ contains zero frames"
            )

        if not np.isfinite(features).all():
            raise RuntimeError(
                "NPZ features contain NaN or infinite values"
            )

        if not np.isin(masks, [0, 1]).all():
            raise RuntimeError(
                "NPZ masks contain values other than 0/1"
            )

        if frame_count > 1 and np.any(np.diff(timestamps) <= 0):
            raise RuntimeError(
                "NPZ timestamps are not strictly increasing"
            )

        return {
            "npz_validated": True,
            "validated_feature_shape":
                f"{features.shape[0]}x{features.shape[1]}",
            "validated_mask_shape":
                f"{masks.shape[0]}x{masks.shape[1]}",
        }


def extract_pose(result):
    output = np.zeros(
        (POSE_LANDMARKS, POSE_VALUES_PER_LANDMARK),
        dtype=np.float32,
    )

    landmarks = result.pose_landmarks

    if not landmarks:
        return output, 0

    count = min(len(landmarks), POSE_LANDMARKS)

    for index in range(count):
        landmark = landmarks[index]

        output[index, 0] = float(landmark.x)
        output[index, 1] = float(landmark.y)
        output[index, 2] = float(landmark.z)
        output[index, 3] = float(
            getattr(landmark, "visibility", 0.0)
        )

    return output, 1


def extract_hand(landmarks):
    output = np.zeros(
        (HAND_LANDMARKS, HAND_VALUES_PER_LANDMARK),
        dtype=np.float32,
    )

    if not landmarks:
        return output, 0

    count = min(len(landmarks), HAND_LANDMARKS)

    for index in range(count):
        landmark = landmarks[index]

        output[index, 0] = float(landmark.x)
        output[index, 1] = float(landmark.y)
        output[index, 2] = float(landmark.z)

    return output, 1


def build_holistic_options():
    Vision = mp.tasks.vision

    return Vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=Vision.RunningMode.VIDEO,

        min_face_detection_confidence=0.5,
        min_face_landmarks_confidence=0.5,
        min_pose_detection_confidence=0.5,
        min_pose_landmarks_confidence=0.5,
        min_hand_landmarks_confidence=0.5,

        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )


def process_video(video_path: Path, output_path: Path, options):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {fps}")

    frame_features = []
    frame_masks = []
    timestamps_ms = []

    pose_sequence = []
    left_sequence = []
    right_sequence = []
    either_sequence = []

    Vision = mp.tasks.vision

    try:
        # Fresh landmarker for this independent clip.
        with Vision.HolisticLandmarker.create_from_options(
            options
        ) as landmarker:

            frame_index = 0

            while True:
                success, frame = cap.read()

                if not success:
                    break

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                timestamp_ms = int(
                    round(
                        frame_index * 1000.0 / fps
                    )
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                pose_values, pose_present = extract_pose(
                    result
                )

                left_values, left_present = extract_hand(
                    result.left_hand_landmarks
                )

                right_values, right_present = extract_hand(
                    result.right_hand_landmarks
                )

                features = np.concatenate(
                    [
                        pose_values.reshape(-1),
                        left_values.reshape(-1),
                        right_values.reshape(-1),
                    ],
                    axis=0,
                ).astype(np.float32, copy=False)

                if features.shape[0] != TOTAL_FEATURES:
                    raise RuntimeError(
                        "Unexpected feature width: "
                        f"{features.shape[0]} "
                        f"(expected {TOTAL_FEATURES})"
                    )

                masks = np.array(
                    [
                        pose_present,
                        left_present,
                        right_present,
                    ],
                    dtype=np.uint8,
                )

                frame_features.append(features)
                frame_masks.append(masks)
                timestamps_ms.append(timestamp_ms)

                pose_sequence.append(bool(pose_present))
                left_sequence.append(bool(left_present))
                right_sequence.append(bool(right_present))
                either_sequence.append(
                    bool(left_present or right_present)
                )

                frame_index += 1

    finally:
        cap.release()

    if not frame_features:
        raise RuntimeError("No frames decoded")

    features_array = np.stack(
        frame_features,
        axis=0,
    ).astype(np.float32, copy=False)

    masks_array = np.stack(
        frame_masks,
        axis=0,
    ).astype(np.uint8, copy=False)

    timestamps_array = np.asarray(
        timestamps_ms,
        dtype=np.int32,
    )

    decoded_frames = int(features_array.shape[0])

    pose_frames = int(sum(pose_sequence))
    left_frames = int(sum(left_sequence))
    right_frames = int(sum(right_sequence))
    either_frames = int(sum(either_sequence))
    both_frames = int(
        sum(
            left and right
            for left, right
            in zip(left_sequence, right_sequence)
        )
    )

    detected_indices = [
        index
        for index, detected
        in enumerate(either_sequence)
        if detected
    ]

    if detected_indices:
        first_hand_frame = int(detected_indices[0])
        last_hand_frame = int(detected_indices[-1])

        active_span_frames = (
            last_hand_frame
            - first_hand_frame
            + 1
        )

        active_hand_frames = int(
            sum(
                either_sequence[
                    first_hand_frame:
                    last_hand_frame + 1
                ]
            )
        )

        active_hand_coverage = percentage(
            active_hand_frames,
            active_span_frames,
        )

    else:
        first_hand_frame = None
        last_hand_frame = None
        active_span_frames = 0
        active_hand_frames = 0
        active_hand_coverage = 0.0

    longest_streak = longest_true_streak(
        either_sequence
    )

    pose_percent = percentage(
        pose_frames,
        decoded_frames,
    )
    left_percent = percentage(
        left_frames,
        decoded_frames,
    )
    right_percent = percentage(
        right_frames,
        decoded_frames,
    )
    either_percent = percentage(
        either_frames,
        decoded_frames,
    )
    both_percent = percentage(
        both_frames,
        decoded_frames,
    )

    flags = []

    if pose_percent < MIN_POSE_PERCENT:
        flags.append("LOW_POSE_COVERAGE")

    if either_frames == 0:
        flags.append("NO_HAND_DETECTION")
    elif active_hand_coverage < MIN_ACTIVE_HAND_COVERAGE:
        flags.append("LOW_ACTIVE_HAND_COVERAGE")

    if longest_streak < MIN_LONGEST_HAND_STREAK:
        flags.append("SHORT_HAND_TRACKING_STREAK")

    status = "REVIEW" if flags else "PASS"

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,

        # Full per-frame raw MediaPipe representation.
        features=features_array,

        # Columns: pose_present, left_hand_present, right_hand_present.
        masks=masks_array,

        # Original frame timing.
        timestamps_ms=timestamps_array,

        # Provenance / dimensional metadata.
        fps=np.float32(fps),
        width=np.int32(width),
        height=np.int32(height),
        reported_frames=np.int32(reported_frames),
        decoded_frames=np.int32(decoded_frames),

        feature_version=np.array(
            "ssl_v1_raw_holistic_pose33_hands21x2",
            dtype="<U64",
        ),

        feature_order=np.array(
            "pose(33x[x,y,z,visibility])|"
            "left_hand(21x[x,y,z])|"
            "right_hand(21x[x,y,z])",
            dtype="<U256",
        ),
    )

    return {
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "reported_frames": reported_frames,
        "decoded_frames": decoded_frames,

        "pose_frames": pose_frames,
        "pose_percent": pose_percent,

        "left_hand_frames": left_frames,
        "left_hand_percent": left_percent,

        "right_hand_frames": right_frames,
        "right_hand_percent": right_percent,

        "either_hand_frames": either_frames,
        "either_hand_percent": either_percent,

        "both_hands_frames": both_frames,
        "both_hands_percent": both_percent,

        "first_hand_frame": first_hand_frame,
        "last_hand_frame": last_hand_frame,

        "active_span_frames": active_span_frames,
        "active_hand_frames": active_hand_frames,
        "active_hand_coverage_percent":
            active_hand_coverage,

        "longest_continuous_hand_streak":
            longest_streak,

        "feature_frames": decoded_frames,
        "feature_width": TOTAL_FEATURES,

        "status": status,
        "flags": ";".join(flags),
    }


def write_manifest_csv(path: Path, rows):
    fieldnames = [
        "split",
        "sign",
        "video",
        "relative_video_path",
        "output_npz",
        "source_sha256",
        "output_sha256",
        "error",
        "npz_validated",
        "validated_feature_shape",
        "validated_mask_shape",

        "fps",
        "width",
        "height",
        "reported_frames",
        "decoded_frames",

        "pose_frames",
        "pose_percent",

        "left_hand_frames",
        "left_hand_percent",

        "right_hand_frames",
        "right_hand_percent",

        "either_hand_frames",
        "either_hand_percent",

        "both_hands_frames",
        "both_hands_percent",

        "first_hand_frame",
        "last_hand_frame",
        "active_span_frames",
        "active_hand_frames",
        "active_hand_coverage_percent",

        "longest_continuous_hand_streak",

        "feature_frames",
        "feature_width",

        "status",
        "flags",
    ]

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
                        row.get(field, "")
                    for field
                    in fieldnames
                }
            )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract full-frame MediaPipe Holistic "
            "pose+hand landmarks for Sinhala "
            "Sign Language Dataset v1."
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
            "Dataset split to process. "
            "TEST is intentionally locked "
            "during development."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Re-extract files that already exist. "
            "Default behaviour is to skip existing outputs."
        ),
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Process exactly one deterministic TRAIN/VALIDATION video "
            "per sign and write outputs to isolated smoke-test folders. "
            "Use this before any full-split extraction."
        ),
    )

    args = parser.parse_args()

    split = args.split

    raw_split_dir = (
        DATASET_DIR
        / "01_raw_videos"
        / split
    )

    if args.smoke_test:
        landmark_root = (
            DATASET_DIR
            / "03_landmarks"
            / "smoke_test"
            / split
        )

        report_dir = (
            DATASET_DIR
            / "02_processed"
            / "landmark_extraction"
            / "smoke_test"
            / split
        )
    else:
        landmark_root = (
            DATASET_DIR
            / "03_landmarks"
            / split
        )

        report_dir = (
            DATASET_DIR
            / "02_processed"
            / "landmark_extraction"
            / split
        )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    filename_prefix = (
        f"{split}_smoke"
        if args.smoke_test
        else f"{split}_landmark"
    )

    manifest_csv = (
        report_dir
        / f"{filename_prefix}_manifest_{stamp}.csv"
    )

    summary_json = (
        report_dir
        / f"{filename_prefix}_summary_{stamp}.json"
    )

    if not raw_split_dir.exists():
        raise SystemExit(
            "ERROR: raw split directory not found:\n"
            f"{raw_split_dir}"
        )

    if not MODEL_PATH.exists():
        raise SystemExit(
            "ERROR: MediaPipe model not found:\n"
            f"{MODEL_PATH}"
        )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    landmark_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_videos = list_videos(
        raw_split_dir
    )

    if not all_videos:
        raise SystemExit(
            "ERROR: no videos found under:\n"
            f"{raw_split_dir}"
        )

    class_counts = {}

    for sign, _ in all_videos:
        class_counts[sign] = (
            class_counts.get(sign, 0)
            + 1
        )

    if args.smoke_test:
        selected = select_one_video_per_sign(
            all_videos
        )
    else:
        selected = all_videos

    expected_per_class = (
        EXPECTED_PER_CLASS[split]
    )

    print("=" * 78)
    print("SINHALA SIGN LANGUAGE APP")
    print(
        "PHASE 2B.1 - "
        + (
            "SMOKE TEST"
            if args.smoke_test
            else "FULL LANDMARK EXTRACTION"
        )
    )
    print("=" * 78)
    print(f"Mode                  : {'SMOKE TEST' if args.smoke_test else 'FULL'}")
    print(f"Split                 : {split.upper()}")
    print(f"Raw videos available  : {len(all_videos)}")
    print(f"Videos selected       : {len(selected)}")
    print(f"Sign classes          : {len(class_counts)}")
    print(f"Expected per class    : {expected_per_class}")
    print(f"Feature width/frame   : {TOTAL_FEATURES}")
    print(f"Landmark output       : {landmark_root}")
    print(f"QC/report output      : {report_dir}")
    print()
    print("Raw Dataset v1 remains READ ONLY.")
    print("TEST is not available in this script.")
    print()

    if len(class_counts) != EXPECTED_CLASSES:
        print(
            "WARNING: expected "
            f"{EXPECTED_CLASSES} sign classes, "
            f"found {len(class_counts)}."
        )

    wrong_counts = {
        sign: count
        for sign, count
        in class_counts.items()
        if count != expected_per_class
    }

    if wrong_counts:
        print(
            "WARNING: unexpected per-class "
            "video counts:"
        )
        for sign, count in sorted(
            wrong_counts.items()
        ):
            print(
                f"  - {sign}: {count}"
            )
        print()

    if args.smoke_test:
        selected_signs = {
            sign
            for sign, _
            in selected
        }

        if len(class_counts) != EXPECTED_CLASSES:
            raise SystemExit(
                "SMOKE TEST ABORTED: expected "
                f"{EXPECTED_CLASSES} classes but found "
                f"{len(class_counts)}."
            )

        if len(selected) != EXPECTED_CLASSES:
            raise SystemExit(
                "SMOKE TEST ABORTED: expected exactly "
                f"{EXPECTED_CLASSES} selected videos but got "
                f"{len(selected)}."
            )

        if len(selected_signs) != EXPECTED_CLASSES:
            raise SystemExit(
                "SMOKE TEST ABORTED: selection is not "
                "one unique video per sign."
            )

        print(
            "Smoke-test preflight     : PASS "
            f"({len(selected)} videos; one per sign)"
        )
        print()

    options = build_holistic_options()

    rows = []

    extracted_count = 0
    skipped_count = 0
    error_count = 0

    for number, (
        sign,
        video_path,
    ) in enumerate(
        selected,
        start=1,
    ):

        relative_video = (
            video_path
            .relative_to(raw_split_dir)
        )

        output_path = (
            landmark_root
            / relative_video.parent
            / f"{video_path.stem}.npz"
        )

        print(
            f"[{number:03d}/{len(selected):03d}] "
            f"{sign:<20} "
            f"{video_path.name}",
            end=" ",
            flush=True,
        )

        source_hash = ""

        try:
            source_hash = sha256_file(
                video_path
            )

            if (
                output_path.exists()
                and not args.overwrite
            ):
                validation = validate_npz_output(
                    output_path
                )

                output_hash = sha256_file(
                    output_path
                )

                row = {
                    "split": split,
                    "sign": sign,
                    "video": video_path.name,
                    "relative_video_path":
                        relative_video.as_posix(),
                    "output_npz":
                        output_path
                        .relative_to(DATASET_DIR)
                        .as_posix(),
                    "source_sha256":
                        source_hash,
                    "output_sha256":
                        output_hash,
                    "error": "",
                    **validation,
                    "status": "SKIPPED_EXISTING",
                    "flags": "",
                }

                rows.append(row)
                skipped_count += 1

                print("SKIPPED (already exists)")
                continue

            result = process_video(
                video_path,
                output_path,
                options,
            )

            validation = validate_npz_output(
                output_path
            )

            output_hash = sha256_file(
                output_path
            )

            row = {
                "split": split,
                "sign": sign,
                "video": video_path.name,
                "relative_video_path":
                    relative_video.as_posix(),
                "output_npz":
                    output_path
                    .relative_to(DATASET_DIR)
                    .as_posix(),
                "source_sha256":
                    source_hash,
                "output_sha256":
                    output_hash,
                "error": "",
                **validation,
                **result,
            }

            rows.append(row)
            extracted_count += 1

            print(
                f"{result['status']} | "
                f"frames={result['decoded_frames']} | "
                f"pose={result['pose_percent']:.1f}% | "
                f"hand={result['either_hand_percent']:.1f}% | "
                f"active={result['active_hand_coverage_percent']:.1f}%"
            )

        except Exception as exc:
            error_count += 1

            row = {
                "split": split,
                "sign": sign,
                "video": video_path.name,
                "relative_video_path":
                    relative_video.as_posix(),
                "output_npz":
                    output_path
                    .relative_to(DATASET_DIR)
                    .as_posix(),
                "source_sha256":
                    source_hash,
                "output_sha256": "",
                "error":
                    f"{type(exc).__name__}: {exc}",
                "npz_validated": False,
                "validated_feature_shape": "",
                "validated_mask_shape": "",
                "status": "ERROR",
                "flags": "",
            }

            rows.append(row)

            print(
                "ERROR - "
                f"{type(exc).__name__}: {exc}"
            )

    write_manifest_csv(
        manifest_csv,
        rows,
    )

    completed_rows = [
        row
        for row in rows
        if row.get("status")
        not in {
            "ERROR",
            "SKIPPED_EXISTING",
        }
    ]

    pass_rows = [
        row
        for row in completed_rows
        if row.get("status") == "PASS"
    ]

    review_rows = [
        row
        for row in completed_rows
        if row.get("status") == "REVIEW"
    ]

    frame_counts = [
        int(row["decoded_frames"])
        for row in completed_rows
        if row.get("decoded_frames") not in {
            None,
            "",
        }
    ]

    if frame_counts:
        frame_stats = {
            "minimum":
                int(min(frame_counts)),
            "maximum":
                int(max(frame_counts)),
            "mean":
                round(
                    float(
                        sum(frame_counts)
                        / len(frame_counts)
                    ),
                    3,
                ),
            "median":
                float(
                    np.median(
                        np.asarray(
                            frame_counts,
                            dtype=np.float32,
                        )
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

    summary = {
        "phase":
            "Phase 2B.1 Full Landmark Extraction",

        "generated_utc":
            utc_now_iso(),

        "dataset_version":
            "Raw Dataset v1",

        "dataset_split":
            split,

        "run_mode":
            (
                "smoke_test"
                if args.smoke_test
                else "full_extraction"
            ),

        "raw_split_directory":
            str(raw_split_dir),

        "landmark_output_directory":
            str(landmark_root),

        "model_file":
            str(MODEL_PATH),

        "mediapipe_version":
            mp.__version__,

        "representation": {
            "face_landmarks_saved":
                False,

            "pose_landmarks":
                POSE_LANDMARKS,

            "pose_values_per_landmark":
                [
                    "x",
                    "y",
                    "z",
                    "visibility",
                ],

            "left_hand_landmarks":
                HAND_LANDMARKS,

            "right_hand_landmarks":
                HAND_LANDMARKS,

            "hand_values_per_landmark":
                [
                    "x",
                    "y",
                    "z",
                ],

            "feature_width_per_frame":
                TOTAL_FEATURES,

            "presence_mask_columns":
                [
                    "pose",
                    "left_hand",
                    "right_hand",
                ],

            "temporal_resampling":
                "NONE",

            "coordinate_normalization":
                (
                    "NONE beyond MediaPipe's "
                    "native normalized-image "
                    "landmark coordinates"
                ),

            "missing_landmark_handling":
                (
                    "zero-filled coordinates "
                    "plus explicit presence masks; "
                    "no interpolation in Phase 2B.1"
                ),
        },

        "mediapipe_confidence_thresholds": {
            "face_detection":
                0.5,
            "face_landmarks":
                0.5,
            "pose_detection":
                0.5,
            "pose_landmarks":
                0.5,
            "hand_landmarks":
                0.5,
        },

        "screening_thresholds": {
            "minimum_pose_percent":
                MIN_POSE_PERCENT,
            "minimum_active_hand_coverage_percent":
                MIN_ACTIVE_HAND_COVERAGE,
            "minimum_longest_hand_streak_frames":
                MIN_LONGEST_HAND_STREAK,
        },

        "expected_sign_classes":
            EXPECTED_CLASSES,

        "sign_classes_found":
            len(class_counts),

        "expected_videos_per_class":
            expected_per_class,

        "class_counts":
            dict(
                sorted(
                    class_counts.items()
                )
            ),

        "unexpected_class_counts":
            dict(
                sorted(
                    wrong_counts.items()
                )
            ),

        "videos_available":
            len(all_videos),

        "videos_selected":
            len(selected),

        "videos_seen":
            len(rows),

        "smoke_test_selected_files":
            (
                [
                    {
                        "sign": sign,
                        "video": path.name,
                    }
                    for sign, path
                    in selected
                ]
                if args.smoke_test
                else []
            ),

        "newly_extracted":
            extracted_count,

        "skipped_existing":
            skipped_count,

        "errors":
            error_count,

        "npz_validation_failures":
            sum(
                1
                for row in rows
                if row.get("status") == "ERROR"
                and "NPZ" in str(row.get("error", ""))
            ),

        "new_pass":
            len(pass_rows),

        "new_review":
            len(review_rows),

        "decoded_frame_statistics":
            frame_stats,

        "review_items": [
            {
                "sign":
                    row.get("sign"),
                "video":
                    row.get("video"),
                "flags":
                    row.get("flags"),
            }
            for row
            in review_rows
        ],

        "important_notes": [
            (
                "The raw video dataset was "
                "read only."
            ),
            (
                "TEST is intentionally excluded "
                "during development."
            ),
            (
                "The full decoded temporal "
                "sequence is preserved. "
                "Fixed-length resampling is a "
                "later audited step."
            ),
            (
                "Screening flags identify "
                "landmark-tracking samples for "
                "review; they are not classifier "
                "performance criteria."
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

    print()
    print("=" * 78)
    print(
        "PHASE 2B.1 "
        + (
            "SMOKE TEST SUMMARY"
            if args.smoke_test
            else "SUMMARY"
        )
    )
    print("=" * 78)
    print(f"Videos seen             : {len(rows)}")
    print(f"Newly extracted         : {extracted_count}")
    print(f"Skipped existing        : {skipped_count}")
    print(f"Errors                   : {error_count}")
    print(f"PASS (new)               : {len(pass_rows)}")
    print(f"REVIEW (new)             : {len(review_rows)}")
    print(
        "Decoded frame range      : "
        f"{frame_stats['minimum']} - "
        f"{frame_stats['maximum']}"
    )
    print(
        "Decoded frame median     : "
        f"{frame_stats['median']}"
    )
    print()
    print(f"Manifest CSV:\n{manifest_csv}")
    print()
    print(f"Summary JSON:\n{summary_json}")
    print()

    if args.smoke_test:
        smoke_structure_ok = (
            len(rows) == EXPECTED_CLASSES
            and len(
                {
                    row.get("sign")
                    for row in rows
                }
            ) == EXPECTED_CLASSES
        )

        smoke_npz_ok = all(
            row.get("npz_validated") is True
            for row in rows
        )

        if (
            error_count == 0
            and smoke_structure_ok
            and smoke_npz_ok
        ):
            if review_rows:
                print(
                    "FINAL SMOKE RESULT: TECHNICAL PASS "
                    "WITH QC REVIEW ITEMS"
                )
                print(
                    "The extraction pipeline and NPZ outputs "
                    "are valid, but review flagged landmark "
                    "coverage before the 600-video run."
                )
            else:
                print(
                    "FINAL SMOKE RESULT: PASS"
                )
                print(
                    "20/20 classes extracted and all NPZ "
                    "outputs passed structural validation."
                )
        else:
            print(
                "FINAL SMOKE RESULT: FAIL - "
                "DO NOT START THE 600-VIDEO RUN"
            )
    else:
        if error_count:
            print(
                "FINAL RESULT: EXTRACTION COMPLETED "
                "WITH ERRORS - REVIEW REQUIRED"
            )
        elif review_rows:
            print(
                "FINAL RESULT: EXTRACTION COMPLETED "
                "WITH QC REVIEW ITEMS"
            )
        else:
            print(
                "FINAL RESULT: EXTRACTION COMPLETED"
            )

    print("No raw videos were modified.")


if __name__ == "__main__":
    main()
