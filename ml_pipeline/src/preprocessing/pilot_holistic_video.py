from pathlib import Path
import csv
import json

import cv2
import mediapipe as mp


# Sinhala Sign Language App
# Single Video Holistic Landmark Pilot

SCRIPT_PATH = Path(__file__).resolve()

ML_PIPELINE_DIR = SCRIPT_PATH.parents[2]
CODES_DIR = SCRIPT_PATH.parents[3]

DATASET_DIR = (
    CODES_DIR
    / "dataset_gathering"
    / "dataset"
)

INPUT_VIDEO = (
    DATASET_DIR
    / "01_raw_videos"
    / "train"
    / "Again"
    / "Again__S01__TRAIN__001.mp4"
)

MODEL_PATH = (
    ML_PIPELINE_DIR
    / "models"
    / "mediapipe"
    / "holistic_landmarker.task"
)

OUTPUT_DIR = (
    DATASET_DIR
    / "02_processed"
    / "pilot_landmark_test"
)

OUTPUT_VIDEO = (
    OUTPUT_DIR
    / "Again__S01__TRAIN__001_annotated.mp4"
)

FRAME_REPORT = (
    OUTPUT_DIR
    / "Again__S01__TRAIN__001_detection_report.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "Again__S01__TRAIN__001_summary.json"
)


# ------------------------------------------------------------
# MediaPipe landmark connections
# ------------------------------------------------------------

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),

    (9, 10),

    (11, 12),

    (11, 13), (13, 15),
    (12, 14), (14, 16),

    (15, 17), (15, 19), (15, 21),
    (17, 19),

    (16, 18), (16, 20), (16, 22),
    (18, 20),

    (11, 23),
    (12, 24),
    (23, 24),

    (23, 25), (25, 27),
    (24, 26), (26, 28),

    (27, 29), (29, 31),
    (28, 30), (30, 32),

    (27, 31),
    (28, 32),
]


def normalized_to_pixel(landmark, width, height):
    x = int(landmark.x * width)
    y = int(landmark.y * height)

    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))

    return x, y


def draw_landmark_set(
    frame,
    landmarks,
    connections,
    point_color,
    line_color,
    point_radius=3,
):
    if not landmarks:
        return

    height, width = frame.shape[:2]

    for start_idx, end_idx in connections:

        if (
            start_idx >= len(landmarks)
            or end_idx >= len(landmarks)
        ):
            continue

        p1 = normalized_to_pixel(
            landmarks[start_idx],
            width,
            height,
        )

        p2 = normalized_to_pixel(
            landmarks[end_idx],
            width,
            height,
        )

        cv2.line(
            frame,
            p1,
            p2,
            line_color,
            2,
            cv2.LINE_AA,
        )

    for landmark in landmarks:

        x, y = normalized_to_pixel(
            landmark,
            width,
            height,
        )

        cv2.circle(
            frame,
            (x, y),
            point_radius,
            point_color,
            -1,
            cv2.LINE_AA,
        )


def main():

    print("=" * 72)
    print("SINHALA SIGN LANGUAGE APP")
    print("PHASE 2A.4 - HOLISTIC LANDMARK PILOT")
    print("=" * 72)
    print()

    if not INPUT_VIDEO.exists():
        raise SystemExit(
            f"ERROR: Input video not found:\n{INPUT_VIDEO}"
        )

    if not MODEL_PATH.exists():
        raise SystemExit(
            f"ERROR: MediaPipe model not found:\n{MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Input video : {INPUT_VIDEO}")
    print(f"Model       : {MODEL_PATH}")
    print(f"Output dir  : {OUTPUT_DIR}")
    print()

    cap = cv2.VideoCapture(
        str(INPUT_VIDEO)
    )

    if not cap.isOpened():
        raise SystemExit(
            "ERROR: OpenCV could not open input video."
        )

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
        raise SystemExit(
            f"ERROR: Invalid FPS value: {fps}"
        )

    print(
        f"Video properties: "
        f"{width}x{height}, "
        f"{fps:.3f} FPS, "
        f"{reported_frames} reported frames"
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise SystemExit(
            "ERROR: Could not create output video."
        )

    Vision = mp.tasks.vision

    options = Vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(
                MODEL_PATH
            )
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

    frame_rows = []

    total_frames = 0

    pose_frames = 0
    left_hand_frames = 0
    right_hand_frames = 0
    both_hands_frames = 0
    either_hand_frames = 0

    print()
    print("Running MediaPipe Holistic...")
    print()

    with Vision.HolisticLandmarker.create_from_options(
        options
    ) as landmarker:

        frame_index = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            total_frames += 1

            # Convert OpenCV BGR -> RGB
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

            result = (
                landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )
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

            both_detected = (
                left_detected
                and right_detected
            )

            either_detected = (
                left_detected
                or right_detected
            )

            if pose_detected:
                pose_frames += 1

            if left_detected:
                left_hand_frames += 1

            if right_detected:
                right_hand_frames += 1

            if both_detected:
                both_hands_frames += 1

            if either_detected:
                either_hand_frames += 1

            frame_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "pose_detected": int(
                        pose_detected
                    ),
                    "left_hand_detected": int(
                        left_detected
                    ),
                    "right_hand_detected": int(
                        right_detected
                    ),
                    "either_hand_detected": int(
                        either_detected
                    ),
                    "both_hands_detected": int(
                        both_detected
                    ),
                    "pose_landmark_count":
                        len(
                            result.pose_landmarks
                        ),
                    "left_hand_landmark_count":
                        len(
                            result.left_hand_landmarks
                        ),
                    "right_hand_landmark_count":
                        len(
                            result.right_hand_landmarks
                        ),
                }
            )

            # ------------------------------------------------
            # Draw pose
            # ------------------------------------------------

            draw_landmark_set(
                frame,
                result.pose_landmarks,
                POSE_CONNECTIONS,
                point_color=(0, 255, 255),
                line_color=(0, 180, 255),
                point_radius=3,
            )

            # ------------------------------------------------
            # Draw left hand
            # ------------------------------------------------

            draw_landmark_set(
                frame,
                result.left_hand_landmarks,
                HAND_CONNECTIONS,
                point_color=(0, 255, 0),
                line_color=(0, 200, 0),
                point_radius=4,
            )

            # ------------------------------------------------
            # Draw right hand
            # ------------------------------------------------

            draw_landmark_set(
                frame,
                result.right_hand_landmarks,
                HAND_CONNECTIONS,
                point_color=(255, 100, 0),
                line_color=(255, 150, 0),
                point_radius=4,
            )

            status_text = (
                f"Frame {frame_index} | "
                f"Pose: {'YES' if pose_detected else 'NO'} | "
                f"L: {'YES' if left_detected else 'NO'} | "
                f"R: {'YES' if right_detected else 'NO'}"
            )

            cv2.putText(
                frame,
                status_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            writer.write(frame)

            frame_index += 1

            if frame_index % 10 == 0:

                print(
                    f"\rProcessed "
                    f"{frame_index}/{reported_frames} "
                    f"frames",
                    end="",
                    flush=True,
                )

    cap.release()
    writer.release()

    print()
    print()

    if total_frames == 0:
        raise SystemExit(
            "ERROR: No frames were decoded."
        )

    # --------------------------------------------------------
    # Save frame-by-frame report
    # --------------------------------------------------------

    with FRAME_REPORT.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:

        writer_csv = csv.DictWriter(
            csv_file,
            fieldnames=[
                "frame_index",
                "timestamp_ms",
                "pose_detected",
                "left_hand_detected",
                "right_hand_detected",
                "either_hand_detected",
                "both_hands_detected",
                "pose_landmark_count",
                "left_hand_landmark_count",
                "right_hand_landmark_count",
            ],
        )

        writer_csv.writeheader()
        writer_csv.writerows(
            frame_rows
        )

    # --------------------------------------------------------
    # Detection percentages
    # --------------------------------------------------------

    def pct(value):
        return round(
            value
            / total_frames
            * 100.0,
            2,
        )

    summary = {
        "phase":
            "Phase 2A.4 Holistic Pilot",

        "input_video":
            str(INPUT_VIDEO),

        "output_video":
            str(OUTPUT_VIDEO),

        "fps":
            fps,

        "width":
            width,

        "height":
            height,

        "reported_frame_count":
            reported_frames,

        "decoded_frame_count":
            total_frames,

        "pose_frames":
            pose_frames,

        "pose_detection_percent":
            pct(pose_frames),

        "left_hand_frames":
            left_hand_frames,

        "left_hand_detection_percent":
            pct(left_hand_frames),

        "right_hand_frames":
            right_hand_frames,

        "right_hand_detection_percent":
            pct(right_hand_frames),

        "either_hand_frames":
            either_hand_frames,

        "either_hand_detection_percent":
            pct(either_hand_frames),

        "both_hands_frames":
            both_hands_frames,

        "both_hands_detection_percent":
            pct(both_hands_frames),

        "mediapipe_version":
            mp.__version__,

        "model_file":
            str(MODEL_PATH),

        "thresholds": {
            "face_detection": 0.5,
            "face_landmarks": 0.5,
            "pose_detection": 0.5,
            "pose_landmarks": 0.5,
            "hand_landmarks": 0.5,
        },
    }

    with SUMMARY_JSON.open(
        "w",
        encoding="utf-8",
    ) as json_file:

        json.dump(
            summary,
            json_file,
            indent=2,
        )

    print("=" * 72)
    print("PILOT RESULT")
    print("=" * 72)

    print(
        f"Frames decoded        : "
        f"{total_frames}"
    )

    print(
        f"Pose detected         : "
        f"{pose_frames}/{total_frames} "
        f"({pct(pose_frames):.2f}%)"
    )

    print(
        f"Left hand detected    : "
        f"{left_hand_frames}/{total_frames} "
        f"({pct(left_hand_frames):.2f}%)"
    )

    print(
        f"Right hand detected   : "
        f"{right_hand_frames}/{total_frames} "
        f"({pct(right_hand_frames):.2f}%)"
    )

    print(
        f"Either hand detected  : "
        f"{either_hand_frames}/{total_frames} "
        f"({pct(either_hand_frames):.2f}%)"
    )

    print(
        f"Both hands detected   : "
        f"{both_hands_frames}/{total_frames} "
        f"({pct(both_hands_frames):.2f}%)"
    )

    print()
    print(
        f"Annotated video:\n"
        f"{OUTPUT_VIDEO}"
    )

    print()
    print(
        f"Frame report:\n"
        f"{FRAME_REPORT}"
    )

    print()
    print(
        f"Summary:\n"
        f"{SUMMARY_JSON}"
    )

    print()
    print("FINAL RESULT: PASS")
    print(
        "Original raw video was not modified."
    )


if __name__ == "__main__":
    main()