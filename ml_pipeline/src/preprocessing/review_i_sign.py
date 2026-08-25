from pathlib import Path
import csv
import json
from datetime import datetime, timezone

import mediapipe as mp

from pilot_20_signs_holistic import (
    analyse_video,
    DATASET_DIR,
    TRAIN_DIR,
    MODEL_PATH,
    VIDEO_EXTENSIONS,
)


# Sinhala Sign Language App
# Targeted review - Sign "I"
#
# Tests first 5 TRAIN recordings using the SAME MediaPipe
# configuration as the approved 20-sign pilot.

TARGET_SIGN = "I"
NUMBER_OF_VIDEOS = 5

OUTPUT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "pilot_I_review"
)

SUMMARY_CSV = (
    OUTPUT_DIR
    / "I_5_video_review.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "I_5_video_review.json"
)


def main():

    print("=" * 72)
    print("SINHALA SIGN LANGUAGE APP")
    print('TARGETED LANDMARK REVIEW - SIGN "I"')
    print("=" * 72)
    print()

    sign_dir = (
        TRAIN_DIR
        / TARGET_SIGN
    )

    if not sign_dir.exists():
        raise SystemExit(
            f'ERROR: Sign folder "{TARGET_SIGN}" not found:\n'
            f"{sign_dir}"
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

    videos = sorted(
        path
        for path in sign_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower()
        in VIDEO_EXTENSIONS
    )

    selected = videos[
        :NUMBER_OF_VIDEOS
    ]

    print(
        f"Available TRAIN videos : "
        f"{len(videos)}"
    )

    print(
        f"Videos selected        : "
        f"{len(selected)}"
    )

    print()

    for video in selected:
        print(
            f"[SELECTED] {video.name}"
        )

    if len(selected) < NUMBER_OF_VIDEOS:
        raise SystemExit(
            f"ERROR: Expected at least "
            f"{NUMBER_OF_VIDEOS} videos."
        )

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

    print()
    print("=" * 72)
    print("RUNNING TARGETED REVIEW")
    print("=" * 72)
    print()

    for number, video_path in enumerate(
        selected,
        start=1,
    ):

        print(
            f"[{number:02d}/"
            f"{len(selected):02d}] "
            f"{video_path.name}",
            end=" ",
            flush=True,
        )

        try:

            # Fresh landmarker for every independent video.
            # VIDEO timestamps restart from 0 for each clip.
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
                "error":
                    f"{type(exc).__name__}: {exc}"
            }

        row = {
            "sign": TARGET_SIGN,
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

        rows.append(row)

        if result.get("error"):

            print(
                f"ERROR | "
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
                f"{result['active_hand_coverage_percent']:.1f}% | "
                f"Streak "
                f"{result['longest_continuous_hand_streak']}"
            )

    
    # CSV
    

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
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)

    
    # Summary
    

    valid_rows = [
        row
        for row in rows
        if not row.get("error")
    ]

    pass_rows = [
        row
        for row in valid_rows
        if row["status"] == "PASS"
    ]

    review_rows = [
        row
        for row in valid_rows
        if row["status"] == "REVIEW"
    ]

    error_rows = [
        row
        for row in rows
        if row.get("error")
    ]

    if valid_rows:

        mean_pose = round(
            sum(
                row["pose_percent"]
                for row in valid_rows
            )
            / len(valid_rows),
            2,
        )

        mean_hand = round(
            sum(
                row["either_hand_percent"]
                for row in valid_rows
            )
            / len(valid_rows),
            2,
        )

        mean_active = round(
            sum(
                row[
                    "active_hand_coverage_percent"
                ]
                for row in valid_rows
            )
            / len(valid_rows),
            2,
        )

    else:

        mean_pose = 0.0
        mean_hand = 0.0
        mean_active = 0.0

    # Pre-defined decision rule:
    #
    # Accept current MediaPipe configuration when:
    #   at least 4/5 recordings PASS
    #   no processing errors
    #   mean active-span coverage >= 70%
    #
    # This prevents changing thresholds because of one
    # unusually difficult sample.

    configuration_accepted = (
        len(pass_rows) >= 4
        and len(error_rows) == 0
        and mean_active >= 70.0
    )

    summary = {
        "phase":
            'Targeted review - Sign "I"',

        "generated_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "sign":
            TARGET_SIGN,

        "dataset_split":
            "train",

        "videos_tested":
            len(rows),

        "pass_count":
            len(pass_rows),

        "review_count":
            len(review_rows),

        "error_count":
            len(error_rows),

        "mean_pose_detection_percent":
            mean_pose,

        "mean_any_hand_detection_percent":
            mean_hand,

        "mean_active_span_coverage_percent":
            mean_active,

        "mediapipe_version":
            mp.__version__,

        "confidence_thresholds": {
            "face_detection": 0.5,
            "face_landmarks": 0.5,
            "pose_detection": 0.5,
            "pose_landmarks": 0.5,
            "hand_landmarks": 0.5,
        },

        "acceptance_rule": {
            "minimum_pass_videos":
                4,

            "maximum_errors":
                0,

            "minimum_mean_active_span_coverage_percent":
                70.0,
        },

        "configuration_accepted":
            configuration_accepted,

        "review_videos": [
            {
                "video":
                    row["video"],

                "flags":
                    row.get(
                        "flags",
                        ""
                    ),
            }
            for row in review_rows
        ],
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


    # Console result


    print()
    print("=" * 72)
    print('SIGN "I" TARGETED REVIEW SUMMARY')
    print("=" * 72)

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
        f"{mean_hand:.2f}%"
    )

    print(
        f"Mean active-span coverage : "
        f"{mean_active:.2f}%"
    )

    print()

    if configuration_accepted:

        print(
            "MEDIAPIPE CONFIGURATION: ACCEPTED"
        )

        print(
            "Current 0.5 confidence settings "
            "can be retained."
        )

    else:

        print(
            "MEDIAPIPE CONFIGURATION: "
            "FURTHER REVIEW REQUIRED"
        )

    print()
    print(
        f"CSV:\n{SUMMARY_CSV}"
    )

    print()
    print(
        f"JSON:\n{SUMMARY_JSON}"
    )

    print()
    print(
        "No raw videos were modified."
    )


if __name__ == "__main__":
    main()