from pathlib import Path
import csv
import json
from datetime import datetime, timezone

import cv2
import mediapipe as mp


# Sinhala Sign Language App
# 20-Sign Holistic Landmark Pilot - corrected per-video VIDEO-mode reset
# Purpose:
#   Test one TRAIN video from each sign class
#   Confirm MediaPipe detection is reliable across vocabulary
#   Do NOT modify raw videos
#   Do NOT use validation or test data

SCRIPT_PATH = Path(__file__).resolve()

ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]

DATASET_DIR = CODES_DIR / "dataset_gathering" / "dataset"

TRAIN_DIR = DATASET_DIR / "01_raw_videos" / "train"

MODEL_PATH = (
    ML_PIPELINE_DIR
    / "models"
    / "mediapipe"
    / "holistic_landmarker.task"
)

OUTPUT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "pilot_20_signs"
)

SUMMARY_CSV = OUTPUT_DIR / "pilot_20_signs_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "pilot_20_signs_summary.json"

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
}


# Provisional QC thresholds
#
# These are screening thresholds only.
# They identify videos/classes for visual review.
# They are NOT model-performance thresholds.


MIN_POSE_PERCENT = 90.0
MIN_ACTIVE_HAND_COVERAGE = 70.0
MIN_LONGEST_HAND_STREAK = 8


def percentage(count, total):
    if total <= 0:
        return 0.0

    return round(
        count / total * 100.0,
        2,
    )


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


def find_first_video(sign_dir: Path):
    videos = sorted(
        path
        for path in sign_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not videos:
        return None

    return videos[0]


def analyse_video(video_path, landmarker):

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():
        return {
            "error": "Could not open video"
        }

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    reported_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if fps <= 0:
        cap.release()

        return {
            "error": f"Invalid FPS: {fps}"
        }

    total_frames = 0

    pose_frames = 0
    left_frames = 0
    right_frames = 0
    either_frames = 0
    both_frames = 0

    either_sequence = []

    frame_index = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        total_frames += 1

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
                frame_index
                * 1000.0
                / fps
            )
        )

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms,
        )

        pose_detected = bool(
            result.pose_landmarks
        )

        left_detected = bool(
            result.left_hand_landmarks
        )

        right_detected = bool(
            result.right_hand_landmarks
        )

        either_detected = (
            left_detected
            or right_detected
        )

        both_detected = (
            left_detected
            and right_detected
        )

        pose_frames += int(
            pose_detected
        )

        left_frames += int(
            left_detected
        )

        right_frames += int(
            right_detected
        )

        either_frames += int(
            either_detected
        )

        both_frames += int(
            both_detected
        )

        either_sequence.append(
            either_detected
        )

        frame_index += 1

    cap.release()

    if total_frames == 0:
        return {
            "error": "No frames decoded"
        }

    # Finding active hand-detection interval
    #
    # This helps distinguish:
    # idle preparation/recovery frames
    # from the actual signing motion.

    detected_indices = [
        index
        for index, detected
        in enumerate(either_sequence)
        if detected
    ]

    if detected_indices:

        first_hand_frame = detected_indices[0]
        last_hand_frame = detected_indices[-1]

        active_span_frames = (
            last_hand_frame
            - first_hand_frame
            + 1
        )

        active_sequence = (
            either_sequence[
                first_hand_frame:
                last_hand_frame + 1
            ]
        )

        active_hand_frames = sum(
            active_sequence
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
        total_frames,
    )

    left_percent = percentage(
        left_frames,
        total_frames,
    )

    right_percent = percentage(
        right_frames,
        total_frames,
    )

    either_percent = percentage(
        either_frames,
        total_frames,
    )

    both_percent = percentage(
        both_frames,
        total_frames,
    )

  
    # Screening / review flags

    flags = []

    if pose_percent < MIN_POSE_PERCENT:
        flags.append(
            "LOW_POSE_COVERAGE"
        )

    if either_frames == 0:
        flags.append(
            "NO_HAND_DETECTION"
        )

    elif (
        active_hand_coverage
        < MIN_ACTIVE_HAND_COVERAGE
    ):
        flags.append(
            "LOW_ACTIVE_HAND_COVERAGE"
        )

    if (
        longest_streak
        < MIN_LONGEST_HAND_STREAK
    ):
        flags.append(
            "SHORT_HAND_TRACKING_STREAK"
        )

    status = (
        "REVIEW"
        if flags
        else "PASS"
    )

    return {
        "error": "",
        "fps": round(fps, 3),
        "width": width,
        "height": height,
        "reported_frames": reported_frames,
        "decoded_frames": total_frames,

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

        "active_span_frames":
            active_span_frames,

        "active_hand_frames":
            active_hand_frames,

        "active_hand_coverage_percent":
            active_hand_coverage,

        "longest_continuous_hand_streak":
            longest_streak,

        "status": status,
        "flags": ";".join(flags),
    }


def main():

    print("=" * 75)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 2A.5 - 20-SIGN HOLISTIC PILOT")
    print("=" * 75)
    print()

    if not TRAIN_DIR.exists():
        raise SystemExit(
            f"ERROR: TRAIN directory not found:\n"
            f"{TRAIN_DIR}"
        )

    if not MODEL_PATH.exists():
        raise SystemExit(
            f"ERROR: MediaPipe model not found:\n"
            f"{MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sign_dirs = sorted(
        path
        for path in TRAIN_DIR.iterdir()
        if path.is_dir()
    )

    print(
        f"Sign classes found : "
        f"{len(sign_dirs)}"
    )

    if len(sign_dirs) != 20:
        print(
            "WARNING: Expected 20 sign classes."
        )

    print()
    print(
        "Selecting first TRAIN video "
        "from each class..."
    )
    print()

    selected = []

    for sign_dir in sign_dirs:

        video = find_first_video(
            sign_dir
        )

        if video is None:
            print(
                f"[MISSING] "
                f"{sign_dir.name}: no video"
            )
        else:
            selected.append(
                (
                    sign_dir.name,
                    video,
                )
            )

            print(
                f"[SELECTED] "
                f"{sign_dir.name:<20} "
                f"{video.name}"
            )

    print()
    print(
        f"Videos selected : "
        f"{len(selected)}"
    )
    print()

    Vision = mp.tasks.vision

    options = (
        Vision.HolisticLandmarkerOptions(
            base_options=
                mp.tasks.BaseOptions(
                    model_asset_path=
                        str(MODEL_PATH)
                ),

            running_mode=
                Vision.RunningMode.VIDEO,

            min_face_detection_confidence=
                0.5,

            min_face_landmarks_confidence=
                0.5,

            min_pose_detection_confidence=
                0.5,

            min_pose_landmarks_confidence=
                0.5,

            min_hand_landmarks_confidence=
                0.5,

            output_face_blendshapes=
                False,

            output_segmentation_mask=
                False,
        )
    )

    rows = []

    print("=" * 75)
    print("RUNNING PILOT")
    print("=" * 75)
    print()

    for number, (
        sign,
        video_path,
    ) in enumerate(
        selected,
        start=1,
    ):

        print(
            f"[{number:02d}/"
            f"{len(selected):02d}] "
            f"{sign:<20}",
            end=" ",
            flush=True,
        )

        # IMPORTANT:
        # VIDEO mode requires monotonically increasing timestamps for
        # the lifetime of a HolisticLandmarker instance.
        #
        # Each source video restarts its frame timestamps from 0 ms,
        # so create a fresh landmarker for every independent clip.
        # This also prevents temporal tracking state leaking from one
        # sign video into the next.
        try:
            with (
                Vision.HolisticLandmarker
                .create_from_options(options)
            ) as landmarker:

                result = analyse_video(
                    video_path,
                    landmarker,
                )

        except Exception as exc:
            result = {
                "error": (
                    f"{type(exc).__name__}: {exc}"
                )
            }

        row = {
            "sign": sign,
            "video":
                video_path.name,

            "relative_path":
                video_path
                .relative_to(
                    TRAIN_DIR
                )
                .as_posix(),

            **result,
        }

        rows.append(
            row
        )

        if result.get("error"):

            print(
                f"ERROR - "
                f"{result['error']}"
            )

        else:

            print(
                f"{result['status']} | "
                f"Pose "
                f"{result['pose_percent']:.1f}% | "
                f"Any-hand "
                f"{result['either_hand_percent']:.1f}% | "
                f"Active "
                f"{result['active_hand_coverage_percent']:.1f}%"
            )

  
    # Write CSV
    
    fieldnames = [
        "sign",
        "video",
        "relative_path",
        "error",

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

        "status",
        "flags",
    ]

    with SUMMARY_CSV.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            rows
        )


    # Overall results

    successful_rows = [
        row
        for row in rows
        if not row.get("error")
    ]

    pass_rows = [
        row
        for row in successful_rows
        if row["status"] == "PASS"
    ]

    review_rows = [
        row
        for row in successful_rows
        if row["status"] == "REVIEW"
    ]

    error_rows = [
        row
        for row in rows
        if row.get("error")
    ]

    if successful_rows:

        mean_pose = round(
            sum(
                row["pose_percent"]
                for row
                in successful_rows
            )
            / len(successful_rows),
            2,
        )

        mean_any_hand = round(
            sum(
                row["either_hand_percent"]
                for row
                in successful_rows
            )
            / len(successful_rows),
            2,
        )

        mean_active_coverage = round(
            sum(
                row[
                    "active_hand_coverage_percent"
                ]
                for row
                in successful_rows
            )
            / len(successful_rows),
            2,
        )

    else:

        mean_pose = 0.0
        mean_any_hand = 0.0
        mean_active_coverage = 0.0

    review_signs = [
        {
            "sign": row["sign"],
            "video": row["video"],
            "flags": row["flags"],
        }
        for row
        in review_rows
    ]

    summary = {
        "phase":
            "Phase 2A.5 20-Sign Holistic Pilot",

        "generated_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "dataset_split":
            "train",

        "selection":
            "first sorted training video per sign",

        "expected_sign_classes":
            20,

        "sign_classes_found":
            len(sign_dirs),

        "videos_tested":
            len(rows),

        "successful_videos":
            len(successful_rows),

        "pass_count":
            len(pass_rows),

        "review_count":
            len(review_rows),

        "error_count":
            len(error_rows),

        "mean_pose_detection_percent":
            mean_pose,

        "mean_either_hand_detection_percent":
            mean_any_hand,

        "mean_active_hand_coverage_percent":
            mean_active_coverage,

        "screening_thresholds": {
            "minimum_pose_percent":
                MIN_POSE_PERCENT,

            "minimum_active_hand_coverage_percent":
                MIN_ACTIVE_HAND_COVERAGE,

            "minimum_longest_hand_streak_frames":
                MIN_LONGEST_HAND_STREAK,
        },

        "mediapipe_version":
            mp.__version__,

        "model_file":
            str(MODEL_PATH),

        "mediapipe_confidence_thresholds": {
            "face_detection": 0.5,
            "face_landmarks": 0.5,
            "pose_detection": 0.5,
            "pose_landmarks": 0.5,
            "hand_landmarks": 0.5,
        },

        "review_signs":
            review_signs,

        "important_note": (
            "Screening flags identify samples "
            "for visual review only. "
            "They are not classifier "
            "performance criteria."
        ),
    }

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # Console summary
   
    print()
    print("=" * 75)
    print("20-SIGN PILOT SUMMARY")
    print("=" * 75)

    print(
        f"Videos tested             : "
        f"{len(rows)}"
    )

    print(
        f"PASS                      : "
        f"{len(pass_rows)}"
    )

    print(
        f"REVIEW                    : "
        f"{len(review_rows)}"
    )

    print(
        f"ERROR                     : "
        f"{len(error_rows)}"
    )

    print()

    print(
        f"Mean pose detection       : "
        f"{mean_pose:.2f}%"
    )

    print(
        f"Mean any-hand detection   : "
        f"{mean_any_hand:.2f}%"
    )

    print(
        f"Mean active-span coverage : "
        f"{mean_active_coverage:.2f}%"
    )

    if review_rows:

        print()
        print("Signs requiring review:")

        for row in review_rows:

            print(
                f"  - {row['sign']}: "
                f"{row['flags']}"
            )

    if error_rows:

        print()
        print("Errors:")

        for row in error_rows:

            print(
                f"  - {row['sign']}: "
                f"{row['error']}"
            )

    print()
    print(
        f"CSV summary:\n"
        f"{SUMMARY_CSV}"
    )

    print()
    print(
        f"JSON summary:\n"
        f"{SUMMARY_JSON}"
    )

    print()

    if error_rows:
        print(
            "FINAL RESULT: REVIEW REQUIRED"
        )
    else:
        print(
            "FINAL RESULT: PILOT COMPLETED"
        )

    print(
        "No raw videos were modified."
    )


if __name__ == "__main__":
    main()